"""FastAPI-роутер ML-HW13: MCP Яндекс Телемост + Qwen tool-calling."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

ROOT_CANDIDATES = [
    Path(os.getenv("HW13_DIR") or ""),
    Path(os.getenv("REPO_ROOT") or os.getenv("HW11_REPO_DIR") or "") / "labs" / "ML-HW13",
    Path(__file__).resolve().parents[1] / "labs" / "ML-HW13",
]
HW13_DIR = next((p for p in ROOT_CANDIDATES if p and (p / "telemost_mcp_server.py").is_file()), None)
if HW13_DIR is None:
    HW13_DIR = Path(__file__).resolve().parents[1] / "labs" / "ML-HW13"
if str(HW13_DIR) not in sys.path:
    sys.path.insert(0, str(HW13_DIR))

from mcp_qwen_client import (  # noqa: E402
    DEFAULT_MODEL,
    NUM_CTX,
    apply_recording_notice,
    call_tool,
    format_tool_trace_answer,
    list_tools,
    open_mcp_session,
    prefer_precheck_messages,
    qwen_chat,
    summarize_tools,
    tool_result_to_text,
)

RECORDINGS_DIR = Path(os.getenv("HW13_RECORDINGS_DIR") or (HW13_DIR / "recordings"))
SAFE_NAME = re.compile(r"^[\w.\- ()а-яА-ЯёЁ]+$", re.UNICODE)

router = APIRouter(prefix="/api/hw13", tags=["hw13"])

_lock = asyncio.Lock()
_session_cm = None
_session = None
_start_error: str | None = None


class ChatIn(BaseModel):
    message: str
    temperature: float = Field(default=0.2)


class CreateIn(BaseModel):
    title: str = Field(default="AI-HR интервью")


class AuthIn(BaseModel):
    open_if_needed: bool = Field(default=True)



RECORDING_TOOLS = {"stop_recording", "leave_meeting", "get_latest_recording"}


def _recordings_from_trace(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract saved .webm metadata so the web chat can show a player and download link."""
    items: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(row: dict[str, Any]) -> None:
        url = str(row.get("download_url") or row.get("url") or "").strip()
        filename = str(row.get("filename") or "").strip()
        if not url and filename:
            url = f"/api/hw13/recordings/{filename}"
        if not url or "/recordings/" not in url:
            return
        key = url
        if key in seen:
            return
        seen.add(key)
        if not filename:
            filename = Path(url.split("?", 1)[0]).name
        item = {
            "download_url": url,
            "filename": filename,
        }
        for field in ("path", "size_bytes", "duration_sec"):
            if row.get(field) is not None:
                item[field] = row[field]
        items.append(item)

    for step in trace or []:
        name = step.get("name") or ""
        raw = step.get("result")
        data = raw if isinstance(raw, dict) else _parse_tool_json(str(raw or ""))
        if name in RECORDING_TOOLS or data.get("download_url") or data.get("recording_saved"):
            add(data)
            rec = data.get("recording")
            if isinstance(rec, dict):
                add(rec)
        # Recording of the previous meeting saved while creating a new one.
        for row in data.get("saved_recordings") or []:
            if isinstance(row, dict):
                add(row)
        # «Покажи записи»: players for the most recent files only.
        if name == "list_recordings":
            for row in (data.get("recordings") or [])[:5]:
                if isinstance(row, dict):
                    add(row)
    return items


def _parse_tool_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {"result": data}
    except json.JSONDecodeError:
        return {"message": text}


async def ensure_session():
    global _session_cm, _session, _start_error
    async with _lock:
        if _session is not None:
            return _session
        try:
            cm = open_mcp_session()
            session = await cm.__aenter__()
            _session_cm = cm
            _session = session
            _start_error = None
            return _session
        except Exception as exc:  # noqa: BLE001
            _start_error = str(exc)
            raise


async def close_session() -> None:
    global _session_cm, _session
    async with _lock:
        cm, _session_cm, _session = _session_cm, None, None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass


async def health_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "ready": False,
        "model": DEFAULT_MODEL,
        "num_ctx": NUM_CTX,
        "recordings_dir": str(RECORDINGS_DIR),
        "mcp_url": os.getenv("TELEMOST_MCP_URL") or "stdio",
        "detail": _start_error,
        "tools": [],
    }
    try:
        session = await ensure_session()
        tools = await list_tools(session)
        info["tools"] = [t.name for t in tools]
        info["ready"] = True
        info["detail"] = None
    except Exception as exc:  # noqa: BLE001
        info["detail"] = str(exc)
        info["ready"] = False
    return info


@router.get("/tools")
async def api_tools():
    try:
        session = await ensure_session()
        tools = summarize_tools(await list_tools(session))
        return {"ok": True, "tools": tools, "model": DEFAULT_MODEL, "num_ctx": NUM_CTX}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/recordings")
async def api_recordings():
    try:
        session = await ensure_session()
        text = await call_tool(session, "list_recordings", {})
        data = _parse_tool_json(text)
        return {"ok": True, **data}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/recordings/{filename}")
async def api_recording_file(filename: str):
    name = Path(filename).name
    if not SAFE_NAME.match(name) or not name.lower().endswith(".webm"):
        raise HTTPException(status_code=400, detail="Недопустимое имя файла")
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = (RECORDINGS_DIR / name).resolve()
    if path.parent.resolve() != RECORDINGS_DIR.resolve() or not path.is_file():
        # fallback: Downloads
        alt = (Path.home() / "Downloads" / name).resolve()
        if alt.is_file() and alt.suffix.lower() == ".webm":
            path = alt
        else:
            raise HTTPException(status_code=404, detail="Файл записи не найден")
    return FileResponse(path, media_type="video/webm", filename=name)


@router.post("/auth")
async def api_auth(body: AuthIn | None = None):
    open_if_needed = True if body is None else body.open_if_needed
    try:
        session = await ensure_session()
        text = await call_tool(session, "telemost_auth_status", {"open_if_needed": open_if_needed})
        return {"ok": True, **_parse_tool_json(text)}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/create-meeting")
async def api_create_meeting(body: CreateIn | None = None):
    title = (body.title if body else "AI-HR интервью") or "AI-HR интервью"
    try:
        session = await ensure_session()
        text = await call_tool(session, "create_meeting", {"title": title})
        data = _parse_tool_json(text)
        return {"ok": data.get("status", "ok") != "error", **data}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/chat")
async def api_chat(body: ChatIn):
    if not (body.message or "").strip():
        raise HTTPException(status_code=400, detail="Пустое сообщение")
    try:
        session = await ensure_session()
        result = await qwen_chat(session, body.message.strip(), temperature=body.temperature)
        return {"ok": True, **result}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=str(exc)) from exc


async def stream_chat(message: str):
    """SSE-поток в формате основного /api/chat."""
    try:
        # Сразу отдаём статус, чтобы пузырь чата не оставался пустым на время MCP/LLM.
        yield (
            "data: "
            + json.dumps(
                {
                    "content": "Выполняю запрос в MCP Яндекс Телемост…",
                    "pending": True,
                },
                ensure_ascii=False,
            )
            + "\n\n"
        )
        try:
            session = await ensure_session()
            result = await qwen_chat(session, message)
        except Exception as exc:  # noqa: BLE001
            if "connection closed" not in str(exc).lower() and "expired session" not in str(exc).lower():
                raise
            await close_session()
            session = await ensure_session()
            result = await qwen_chat(session, message)
        answer = (result.get("answer") or "").strip()
        if not answer:
            answer = format_tool_trace_answer(result.get("tool_trace") or [])
        used = [step["name"] for step in result.get("tool_trace") or [] if step.get("name")]
        if used and "Инструменты MCP:" not in answer:
            answer = (answer + f"\n\nИнструменты MCP: {', '.join(used)}").strip()
        answer = prefer_precheck_messages(answer, result.get("tool_trace") or [])
        answer = apply_recording_notice(answer, result.get("tool_trace") or [])
        if not answer:
            answer = "Не удалось получить текстовый ответ от модели или инструментов MCP. Повторите запрос."
        recordings = _recordings_from_trace(result.get("tool_trace") or [])
        if recordings:
            # Guarantee the URL is in the bubble text so the player can also parse it.
            for rec in recordings:
                url = rec.get("download_url") or ""
                if url and url not in answer:
                    answer = f"{answer}\nСсылка: {url}".strip()
        payload = {
            "content": answer,
            "replace": True,
            "pending": False,
            "recordings": recordings,
            "meta": {
                "label": "MCP Телемост (ML-HW13)",
                "model": result.get("model") or DEFAULT_MODEL,
                "num_ctx": NUM_CTX,
                "tools": used,
            },
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    except Exception as exc:  # noqa: BLE001
        payload = {
            "error": str(exc),
            "content": f"Не удалось выполнить запрос к MCP Телемосту: {exc}",
            "replace": True,
            "pending": False,
        }
        yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
