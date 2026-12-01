# Поднимает LLM (Ollama) на хосте + web-контейнер.
# При остановке используй .\stop.ps1 — погасит и контейнер, и LLM.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$Model = if ($env:LLM_MODEL) { $env:LLM_MODEL } else { "qwen3:4b-instruct" }

function Test-OllamaUp {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -UseBasicParsing -TimeoutSec 2
        return $r.StatusCode -eq 200
    } catch {
        return $false
    }
}

function Test-PortOpen([int]$Port) {
    try {
        $c = New-Object System.Net.Sockets.TcpClient
        $iar = $c.BeginConnect("127.0.0.1", $Port, $null, $null)
        $ok = $iar.AsyncWaitHandle.WaitOne(400)
        if ($ok) { try { $c.EndConnect($iar) } catch {} }
        $c.Close()
        return [bool]$ok
    } catch {
        return $false
    }
}

Write-Host "Starting Ollama (llama server) on host..."
if (-not (Test-OllamaUp)) {
    $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
    if (-not $ollamaCmd) {
        $candidates = @(
            "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe",
            "$env:ProgramFiles\Ollama\ollama.exe"
        )
        foreach ($c in $candidates) {
            if (Test-Path $c) { $ollamaCmd = $c; break }
        }
    } else {
        $ollamaCmd = $ollamaCmd.Source
    }
    if (-not $ollamaCmd) {
        throw "Ollama not found. Install from https://ollama.com"
    }
    Start-Process -FilePath $ollamaCmd -ArgumentList "serve" -WindowStyle Hidden
    $deadline = (Get-Date).AddSeconds(45)
    while (-not (Test-OllamaUp)) {
        if ((Get-Date) -gt $deadline) { throw "Ollama did not start on :11434" }
        Start-Sleep -Seconds 1
    }
}
Write-Host "Ollama is up."

Write-Host "Ensuring model $Model ..."
& ollama pull $Model | Out-Host
# Все запросы к Ollama идут с num_ctx=4096. Если модель уже загружена с другим окном, выгружаем её.
try { & ollama stop $Model 2>&1 | Out-Null } catch { }


New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.cache\mo3_ml_hw10_rag" | Out-Null
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.cache\mo3-hw11" | Out-Null

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $env:HW11_REPO_DIR) { $env:HW11_REPO_DIR = $RepoRoot }
$Bundle = if ($env:HW11_INDEX_BUNDLE) { $env:HW11_INDEX_BUNDLE } else { Join-Path $RepoRoot "data\ML-HW11\indices.zip" }
if (Test-Path $Bundle) {
    Write-Host "HW11 indices: $Bundle"
} else {
    Write-Host "WARNING: не найден $Bundle"
    Write-Host "Положите готовый архив в data\ML-HW11\indices.zip или задайте HW11_INDEX_BUNDLE."
    Write-Host "Без него в чате останется только базовая RAG 10-й лабы, LongRAG/LightRAG не запустятся."
}

# MCP Яндекс Телемоста (ML-HW13): Chrome и Playwright живут на хосте.
# Слушаем 0.0.0.0:8713, чтобы контейнер доставал мост через host.docker.internal.
# Скрипт запускаем по имени файла из WorkingDirectory — иначе Start-Process
# режет путь с пробелом («МО 3») и python сразу падает.
$McpPort = 8713
$McpDir = Join-Path $RepoRoot "labs\ML-HW13"
$McpScript = Join-Path $McpDir "telemost_mcp_server.py"
$McpPidFile = Join-Path $McpDir ".mcp_http.pid"
$McpLogDir = Join-Path $McpDir "debug"
$McpOutLog = Join-Path $McpLogDir "mcp_http.out.log"
$McpErrLog = Join-Path $McpLogDir "mcp_http.err.log"

function Stop-TelemostMcp {
    if (Test-Path -LiteralPath $McpPidFile) {
        $oldPid = (Get-Content -LiteralPath $McpPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($oldPid) {
            Stop-Process -Id ([int]$oldPid) -Force -ErrorAction SilentlyContinue
        }
        Remove-Item -LiteralPath $McpPidFile -Force -ErrorAction SilentlyContinue
    }
    Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -match "telemost_mcp_server" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
}

function Test-McpBoundOnAllInterfaces([int]$Port) {
    try {
        $conns = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
        if (-not $conns) { return $false }
        return [bool]($conns | Where-Object { $_.LocalAddress -in @('0.0.0.0', '::') })
    } catch {
        return $false
    }
}

if (Test-Path -LiteralPath $McpScript) {
    New-Item -ItemType Directory -Force -Path $McpLogDir | Out-Null
    $mcpReady = $false
    if (Test-McpBoundOnAllInterfaces $McpPort) {
        Write-Host "Telemost MCP already listening on 0.0.0.0:$McpPort"
        $mcpReady = $true
    } else {
        if (Test-PortOpen $McpPort) {
            Write-Host "Telemost MCP on :$McpPort bound only to loopback; restarting on 0.0.0.0 ..."
            Stop-TelemostMcp
            Start-Sleep -Milliseconds 400
        }
        Write-Host "Starting Telemost MCP HTTP on 0.0.0.0:$McpPort ..."
        $py = (Get-Command python -ErrorAction SilentlyContinue).Source
        if (-not $py) { $py = "python" }
        foreach ($logFile in @($McpOutLog, $McpErrLog)) {
            if (Test-Path -LiteralPath $logFile) { Remove-Item -LiteralPath $logFile -Force -ErrorAction SilentlyContinue }
        }
        $proc = Start-Process -FilePath $py `
            -ArgumentList @("-u", "telemost_mcp_server.py", "--transport", "http", "--host", "0.0.0.0", "--port", "$McpPort") `
            -WorkingDirectory $McpDir `
            -WindowStyle Hidden `
            -RedirectStandardOutput $McpOutLog `
            -RedirectStandardError $McpErrLog `
            -PassThru
        Set-Content -LiteralPath $McpPidFile -Value $proc.Id -Encoding ascii
        $deadline = (Get-Date).AddSeconds(20)
        while (-not (Test-PortOpen $McpPort)) {
            if ($proc.HasExited) { break }
            if ((Get-Date) -gt $deadline) { break }
            Start-Sleep -Milliseconds 400
        }
        if (Test-PortOpen $McpPort) {
            Write-Host "Telemost MCP is up (pid $($proc.Id), 0.0.0.0:$McpPort)."
            $mcpReady = $true
        } else {
            Write-Host "ERROR: Telemost MCP на :$McpPort не поднялся; режим HW13 может быть недоступен из контейнера."
            if ($proc.HasExited) { Write-Host "python exit code: $($proc.ExitCode)" }
            if (Test-Path -LiteralPath $McpErrLog) {
                Write-Host "--- mcp_http.err.log ---"
                Get-Content -LiteralPath $McpErrLog -Encoding UTF8 -ErrorAction SilentlyContinue | Select-Object -Last 40 | ForEach-Object { Write-Host $_ }
            }
        }
    }
    if ($mcpReady) {
        Write-Host "MCP bridge: http://127.0.0.1:$McpPort/mcp (Docker: host.docker.internal:$McpPort)"
    }
}

Write-Host "Starting web container..."
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "OK: http://127.0.0.1:8000"
Write-Host "AI-HR: http://127.0.0.1:8000/aihr"
Write-Host "MCP Телемост: подход «MCP Телемост (ML-HW13)», HTTP MCP http://127.0.0.1:8713/mcp"
Write-Host "Stop all (web + llama + MCP): .\stop.ps1"
