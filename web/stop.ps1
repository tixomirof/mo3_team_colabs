# Останавливает web-контейнер и LLM (Ollama / llama-server) на хосте.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

$Model = if ($env:LLM_MODEL) { $env:LLM_MODEL } else { "qwen3:4b-instruct" }
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

Write-Host "Stopping web container..."
docker compose down --remove-orphans

Write-Host "Stopping Telemost MCP (ML-HW13)..."
$McpPidFile = Join-Path $RepoRoot "labs\ML-HW13\.mcp_http.pid"
if (Test-Path -LiteralPath $McpPidFile) {
    $mcpPid = (Get-Content -LiteralPath $McpPidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
    if ($mcpPid) {
        Stop-Process -Id ([int]$mcpPid) -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $McpPidFile -Force -ErrorAction SilentlyContinue
}
Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match "telemost_mcp_server" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }

Write-Host "Stopping LLM..."
ollama stop $Model 2>$null
Get-Process -Name "llama-server","ollama","ollama app" -ErrorAction SilentlyContinue |
    Stop-Process -Force -ErrorAction SilentlyContinue

Write-Host "Done."
