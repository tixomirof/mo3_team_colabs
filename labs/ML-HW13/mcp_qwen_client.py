"""Клиент MCP (stdio / streamable-http) + цикл tool-calling для Qwen (Ollama).

Протокол: mcp.client.stdio.stdio_client + ClientSession.list_tools / call_tool.
Модель: qwen3:4b-instruct, options.num_ctx=4096 (без 65536).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, get_default_environment, stdio_client

SERVER_PY = Path(__file__).resolve().parent / "telemost_mcp_server.py"
DEFAULT_MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct"))
DEFAULT_OLLAMA = os.getenv("OLLAMA_BASE_URL", os.getenv("LLM_BASE_URL", "http://localhost:11434")).rstrip("/")
NUM_CTX = 4096

SYSTEM_PROMPT = (
    "Ты ассистент лаборатории ML-HW13 (MCP Яндекс Телемост). "
    "У тебя есть инструменты MCP: проверка входа в Яндекс, создание видеовстречи, "
    "запуск и остановка локальной записи («Записать на компьютер»), "
    "список записей, последняя запись, выход из встречи.\n"
    "Правила:\n"
    "— Всегда вызывай инструменты, не выдумывай ссылки, файлы и длительности.\n"
    "— Если спрашивают, какие инструменты доступны или какие записи уже есть, "
    "вызови list_recordings (и при необходимости get_latest_recording) и кратко опиши возможности. "
    "Не открывай окно входа и не создавай встречу без просьбы.\n"
    "— Если просят создать встречу: вызови create_meeting. Запись самого звонка "
    "начинается автоматически (меню «Ещё» → «Записать на компьютер»; "
    "микрофон и камера выключены; демонстрацию экрана не включать). "
    "Отдельный start_recording для новой встречи не нужен, если recording_started=true. "
    "В ответе обязательно верни join_url без изменений и строку "
    "«Внимание: встреча записывается.» "
    "Если recording_started=false — явно сообщи, что автоматическая запись не началась.\n"
    "— Остановка записи: по команде пользователя вызови stop_recording. "
    "В ответе укажи путь к файлу и ссылку вида /api/hw13/recordings/<файл>.webm.\n"
    "— Если start_recording, stop_recording или leave_meeting вернули, что активного "
    "звонка нет или что запись не включена / уже идёт, передай это сообщение "
    "пользователю как есть, без советов нажимать кнопки в интерфейсе и без "
    "выдуманных инструкций.\n"
    "— Если просят покинуть встречу или завершить звонок: вызови leave_meeting. "
    "Отдельный stop_recording перед выходом не нужен: если запись ещё идёт, "
    "инструмент сам остановит её, дождётся файла .webm и вернёт ссылку "
    "вида /api/hw13/recordings/<файл>.webm — укажи её в ответе без изменений.\n"
    "— «Покажи записи» / «список записей» → list_recordings; «последняя запись» → get_latest_recording. "
    "Ссылки /api/hw13/recordings/<файл>.webm возвращай без изменений.\n"
    "— Если create_meeting сообщил, что встреча уже идёт, передай это как есть и не создавай новую.\n"
    "— Отвечай кратко, официально и по-русски."
)

RECORDING_WARNING = "Внимание: встреча записывается."



def _merged_env() -> dict[str, str]:
    env = get_default_environment()
    for key, value in os.environ.items():
        if value is not None:
            env[str(key)] = str(value)
    return env


def stdio_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-u", str(SERVER_PY)],
        cwd=str(SERVER_PY.parent),
        env=_merged_env(),
    )


@asynccontextmanager
async def open_mcp_session(url: str | None = None) -> AsyncIterator[ClientSession]:
    """Открывает сессию MCP: TELEMOST_MCP_URL / url → HTTP, иначе subprocess stdio."""
    target = (url or os.getenv("TELEMOST_MCP_URL") or "").strip()
    if target:
        from mcp.client.streamable_http import streamable_http_client

        async with streamable_http_client(target) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
        return
    log_path = SERVER_PY.parent / 'debug' / 'mcp_stdio_stderr.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    errlog = open(log_path, 'a', encoding='utf-8')
    try:
        async with stdio_client(stdio_params(), errlog=errlog) as streams:
            read, write = streams[0], streams[1]
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
    finally:
        errlog.close()


def tool_input_schema(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "inputSchema", None)
    if schema is None:
        schema = getattr(tool, "input_schema", None)
    if hasattr(schema, "model_dump"):
        schema = schema.model_dump(by_alias=True)
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}
    schema.setdefault("type", "object")
    schema.setdefault("properties", {})
    return schema


def mcp_tools_to_ollama(tools: list[Any]) -> list[dict[str, Any]]:
    payload = []
    for tool in tools:
        payload.append(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or tool.name,
                    "parameters": tool_input_schema(tool),
                },
            }
        )
    return payload


def tool_result_to_text(result: Any) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", None) or []:
        text = getattr(item, "text", None)
        if text:
            parts.append(text)
            continue
        if isinstance(item, dict) and item.get("text"):
            parts.append(str(item["text"]))
    if parts:
        return "\n".join(parts)
    sc = getattr(result, "structured_content", None)
    if isinstance(sc, dict) and list(sc.keys()) == ["result"] and isinstance(sc.get("result"), str):
        return sc["result"]
    if sc is not None:
        return json.dumps(sc, ensure_ascii=False)
    if getattr(result, "is_error", False):
        return json.dumps({"status": "error", "message": "MCP tool returned an error"}, ensure_ascii=False)
    return json.dumps({"status": "ok"}, ensure_ascii=False)

def _parse_tool_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    text = str(raw).strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {"message": text}
    except json.JSONDecodeError:
        return {"message": text}


def format_tool_trace_answer(trace: list[dict[str, Any]]) -> str:
    """Всегда строит понятный русский ответ из результатов MCP-инструментов."""
    if not trace:
        return (
            "Модель не вызвала инструменты MCP и не вернула текст ответа. "
            "Повторите запрос в режиме «MCP Телемост (ML-HW13)»."
        )
    parts: list[str] = []
    for step in trace:
        name = step.get("name") or "tool"
        data = _parse_tool_payload(step.get("result"))
        status = data.get("status")
        message = (data.get("message") or "").strip()
        join = data.get("join_url")
        download = data.get("download_url")
        if data.get("code") in PRECHECK_CODES and message:
            parts.append(message)
            continue
        if join:
            body = message or f"Инструмент {name} выполнен."
            if join not in body:
                body = f"{body}\nСсылка для подключения: {join}".strip()
            if data.get("recording_started"):
                warning = (data.get("recording_warning") or RECORDING_WARNING).strip()
                if RECORDING_WARNING not in body and warning not in body:
                    body = f"{body}\n{warning}".strip()
            elif name == "create_meeting":
                fail = (data.get("recording_warning") or data.get("recording_error") or "").strip()
                note = "Автоматическая запись встречи не началась."
                if fail and fail not in body:
                    note = f"{note} {fail}".strip()
                if "не началась" not in body.lower():
                    body = f"{body}\n{note}".strip()
            parts.append(body)
            continue
        if download:
            body = message or f"Запись доступна: {download}"
            if download not in body:
                body = f"{body}\nФайл: {download}".strip()
            parts.append(body)
            continue
        if data.get("code") in PRECHECK_CODES or any(hint in message for hint in PRECHECK_HINTS):
            parts.append(message)
            continue
        if status == "error" or step.get("error"):
            parts.append(f"Ошибка {name}: {message or step.get('error') or step.get('result') or 'неизвестно'}")
            continue
        parts.append(message or f"{name}: выполнено.")
    text = "\n\n".join(p for p in parts if p).strip()
    return text or "Инструменты MCP выполнены, но текстовый результат пуст."



PRECHECK_CODES = {
    "no_active_call",
    "recording_not_active",
    "already_recording",
    "call_ended_no_file",
    "meeting_already_active",
}
PRECHECK_HINTS = (
    "Активного звонка сейчас нет",
    "запись сейчас не включена",
    "запись уже идёт",
)


def prefer_precheck_messages(answer: str, trace: list[dict[str, Any]]) -> str:
    """Relay start/stop pre-check messages as-is, without extra Qwen advice."""
    for step in trace or []:
        data = _parse_tool_payload(step.get("result"))
        message = (data.get("message") or "").strip()
        code = data.get("code")
        if code in PRECHECK_CODES and message:
            return message
        if step.get("name") not in {"start_recording", "stop_recording", "leave_meeting"}:
            continue
        if any(hint in message for hint in PRECHECK_HINTS):
            return message
    return answer or ""


def apply_recording_notice(answer: str, trace: list[dict[str, Any]]) -> str:
    """Гарантирует предупреждение о записи после create_meeting, даже если модель его опустила."""
    answer = (answer or "").strip()
    created = False
    started = False
    rec_error = ""
    warning = ""
    for step in trace or []:
        if step.get("name") != "create_meeting":
            continue
        data = _parse_tool_payload(step.get("result"))
        if data.get("code") in PRECHECK_CODES or (data.get("status") == "error" and not data.get("join_url")):
            continue
        created = True
        if data.get("recording_started"):
            started = True
            warning = (data.get("recording_warning") or RECORDING_WARNING).strip()
        else:
            rec_error = (data.get("recording_error") or data.get("recording_warning") or "").strip()
    if not created:
        return answer
    if started:
        line = warning or RECORDING_WARNING
        if RECORDING_WARNING not in answer and line not in answer:
            answer = f"{answer}\n\n{line}".strip()
        return answer
    fail = "Автоматическая запись встречи не началась."
    if rec_error and rec_error not in fail:
        fail = f"{fail} {rec_error}".strip()
    if fail not in answer and "не началась" not in answer.lower():
        answer = f"{answer}\n\n{fail}".strip()
    return answer


def infer_fallback_tool(user_message: str, trace: list[dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """Если модель не вызвала нужный инструмент, выполняем очевидную команду сами."""
    used = {step.get("name") for step in trace}
    text = (user_message or "").lower()
    if any(k in text for k in ("создай встреч", "создать встреч", "новую встреч", "создай видеовстреч", "создать видеовстреч")):
        if "create_meeting" not in used:
            return "create_meeting", {"title": "AI-HR интервью"}
    if any(k in text for k in (
        "останови запись", "остановить запись", "стоп запись", "stop recording",
        "закончи запись", "закончить запись", "выключи запись", "выключить запись",
    )):
        if "stop_recording" not in used:
            return "stop_recording", {}
    if any(k in text for k in ("начни запись", "начать запись", "запусти запись", "start recording")):
        if "start_recording" not in used:
            return "start_recording", {}
    if any(k in text for k in (
        "покинь встреч", "выйти из встреч", "заверши встреч", "завершить встреч",
        "заверши звонок", "завершить звонок", "закончи звонок", "закончить звонок",
        "покинь звонок", "выйти из звонка", "leave meeting",
    )):
        if "leave_meeting" not in used:
            return "leave_meeting", {}
    if any(k in text for k in ("список запис", "какие запис", "последн", "покажи запис", "мои запис", "все запис")) and "list_recordings" not in used and "get_latest_recording" not in used:
        return "list_recordings", {}
    return None


def summarize_tools(tools: list[Any]) -> list[dict[str, Any]]:
    rows = []
    for tool in tools:
        rows.append(
            {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool_input_schema(tool),
            }
        )
    return rows


async def list_tools(session: ClientSession) -> list[Any]:
    result = await session.list_tools()
    return list(result.tools or [])


async def call_tool(session: ClientSession, name: str, arguments: dict[str, Any] | None = None, timeout: float = 180.0) -> str:
    result = await session.call_tool(name, arguments or {}, read_timeout_seconds=timeout)
    text = tool_result_to_text(result)
    if getattr(result, "is_error", False) and "status" not in text:
        return json.dumps({"status": "error", "message": text}, ensure_ascii=False)
    return text


def _parse_args(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


MODEL_TOOL_TEXT_LIMIT = 1800
_MODEL_DROP_KEYS = {"path", "pages", "pages_before_close", "join_tabs", "visible_after_first", "buttons", "body_snippets"}


def compact_tool_text_for_model(text: str) -> str:
    """Shrink a tool result before it goes back to Qwen (num_ctx stays 4096).

    The full result is still kept in tool_trace for the backend/UI.
    """
    if len(text or "") <= MODEL_TOOL_TEXT_LIMIT:
        return text
    try:
        data = json.loads(text)
    except Exception:  # noqa: BLE001
        return text[:MODEL_TOOL_TEXT_LIMIT] + "…"
    if not isinstance(data, dict):
        return text[:MODEL_TOOL_TEXT_LIMIT] + "…"
    slim: dict[str, Any] = {}
    for key, value in data.items():
        if key in _MODEL_DROP_KEYS:
            continue
        if isinstance(value, list):
            value = value[:5]
        if isinstance(value, dict):
            value = {k: v for k, v in value.items() if k not in _MODEL_DROP_KEYS}
        slim[key] = value
    out = json.dumps(slim, ensure_ascii=False)
    if len(out) > MODEL_TOOL_TEXT_LIMIT:
        out = json.dumps(
            {k: data.get(k) for k in ("status", "code", "message", "join_url", "download_url") if data.get(k) is not None},
            ensure_ascii=False,
        )
    return out[: MODEL_TOOL_TEXT_LIMIT * 2]


async def qwen_chat(
    session: ClientSession,
    user_message: str,
    *,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA,
    temperature: float = 0.2,
    max_rounds: int = 6,
) -> dict[str, Any]:
    """Цикл tool-calling: Ollama /api/chat + MCP call_tool. num_ctx всегда 4096."""
    tools = await list_tools(session)
    ollama_tools = mcp_tools_to_ollama(tools)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    trace: list[dict[str, Any]] = []
    answer = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=10.0)) as client:
        for _ in range(max_rounds):
            payload = {
                "model": model,
                "messages": messages,
                "tools": ollama_tools,
                "stream": False,
                "think": False,
                "options": {
                    "num_ctx": NUM_CTX,
                    "temperature": temperature,
                    "top_p": 0.9,
                    "top_k": 40,
                    "num_predict": 512,
                },
            }
            response = await client.post(f"{ollama_url}/api/chat", json=payload)
            if response.status_code != 200:
                if trace:
                    # Tools already ran: answer from their own messages instead of failing the turn.
                    answer = ""
                    break
                raise RuntimeError(f"Ollama HTTP {response.status_code}: {response.text[:800]}")
            data = response.json()
            message = data.get("message") or {}
            messages.append(message)
            tool_calls = message.get("tool_calls") or []
            if not tool_calls:
                answer = (message.get("content") or "").strip()
                break
            for call in tool_calls:
                fn = call.get("function") or call
                name = fn.get("name") or ""
                args = _parse_args(fn.get("arguments"))
                try:
                    text = await call_tool(session, name, args)
                except Exception as exc:  # noqa: BLE001
                    text = json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False)
                trace.append({"name": name, "arguments": args, "result": text})
                messages.append({"role": "tool", "content": compact_tool_text_for_model(text), "name": name})
        else:
            answer = answer or "Модель превысила лимит вызовов инструментов."
        fallback = infer_fallback_tool(user_message, trace)
        if fallback is not None:
            name, args = fallback
            try:
                text = await call_tool(session, name, args)
            except Exception as exc:  # noqa: BLE001
                text = json.dumps({"status": "error", "message": str(exc)}, ensure_ascii=False)
            trace.append({"name": name, "arguments": args, "result": text})
        if not (answer or "").strip():
            answer = format_tool_trace_answer(trace)
        else:
            # Даже если модель что-то сказала, не теряем join_url / ошибки.
            extra = format_tool_trace_answer(trace) if trace else ""
            for step in trace:
                data = _parse_tool_payload(step.get("result"))
                join = data.get("join_url")
                if join and join not in answer:
                    answer = (answer + f"\n\nСсылка для подключения: {join}").strip()
                download = data.get("download_url")
                if download and download not in answer:
                    answer = (answer + f"\n\nФайл записи: {download}").strip()
                if data.get("status") == "error" and (data.get("message") or "") and data["message"] not in answer:
                    answer = (answer + f"\n\nОшибка {step.get('name')}: {data['message']}").strip()
            if not answer.strip() and extra:
                answer = extra
        answer = (answer or "").strip() or format_tool_trace_answer(trace)
        # Listing tools already produce an exact, complete message with links;
        # the model's paraphrase can be cut by num_predict mid-URL.
        if trace and all(step.get("name") in {"list_recordings", "get_latest_recording"} for step in trace):
            exact = [
                (_parse_tool_payload(step.get("result")).get("message") or "").strip() for step in trace
            ]
            exact = [m for m in exact if m]
            if exact:
                answer = "\n\n".join(dict.fromkeys(exact))
        answer = apply_recording_notice(answer, trace)
        answer = prefer_precheck_messages(answer, trace)
    return {
        "answer": answer,
        "tool_trace": trace,
        "model": model,
        "num_ctx": NUM_CTX,
        "tools": [t.name for t in tools],
    }


async def qwen_chat_standalone(user_message: str, **kwargs: Any) -> dict[str, Any]:
    async with open_mcp_session(kwargs.pop("url", None)) as session:
        return await qwen_chat(session, user_message, **kwargs)


def run_sync(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        raise RuntimeError("Use the async API inside a running event loop")
    return asyncio.run(coro)


async def discover_tools(url: str | None = None) -> list[dict[str, Any]]:
    async with open_mcp_session(url) as session:
        return summarize_tools(await list_tools(session))
