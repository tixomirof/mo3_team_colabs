# ML-HW13 — MCP-сервер Яндекс Телемоста

Локальный MCP-сервер на официальном Python SDK (`mcp` 2.x, `MCPServer` — наследник FastMCP).
Браузер: уже установленный Google Chrome (`channel="chrome"`) и постоянный профиль `.chrome_profile/`.
Записи Телемоста «на компьютер» сохраняются в `recordings/` (`.webm`).

## Запуск сервера

```powershell
# stdio — так подключаются ноутбук и web-бэкенд через mcp.client.stdio
python telemost_mcp_server.py

# HTTP (streamable-http) — для Docker-чата, порт 8713
python telemost_mcp_server.py --transport http --port 8713
```

Модель для tool-calling: `qwen3:4b-instruct`, всегда `num_ctx=4096`.

## Демо в веб-чате

1. Откройте http://127.0.0.1:8000 (или uvicorn на хосте), выберите подход «MCP Телемост (ML-HW13)».
2. Нажмите «Войти в Яндекс» и один раз авторизуйтесь в открывшемся Chrome.
3. Напишите: «создай встречу и начни запись». После короткого фрагмента речи напишите: «останови запись».
4. В пузыре чата появится плеер и ссылка `/api/hw13/recordings/...webm`.

На странице AI-HR (`/aihr`) есть кнопка «Создать встречу в Телемосте (MCP)».
