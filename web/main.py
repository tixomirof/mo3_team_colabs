import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from hw11_backend import DEFAULT_MODE, MODES, create_engine
from hw13_backend import (
    close_session as hw13_close,
    health_info as hw13_health,
    router as hw13_router,
    stream_chat as stream_hw13,
)
from hw15_backend import health_info as aihr_health, router as aihr_router

LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama").strip().lower()
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL",
    os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
).rstrip("/")
MODEL = os.getenv("LLM_MODEL", os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct"))
SYSTEM_PROMPT = os.getenv(
    "LLM_SYSTEM_PROMPT",
    "Ты локальный ассистент. Отвечай кратко и только по фактам. "
    "Если данных недостаточно — так и скажи, не выдумывай.",
)
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.5"))
TOP_P = float(os.getenv("LLM_TOP_P", "0.9"))
TOP_K = int(os.getenv("LLM_TOP_K", "40"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "256"))

RAG_ENABLED = os.getenv("RAG_ENABLED", "1").strip() not in {"0", "false", "False"}
RAG_BASE = os.getenv("RAG_BASE", "resumes_no_tags")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
RAG_DISTANCE = float(os.getenv("RAG_DISTANCE", "55"))
# auto: HW11, если поднялся; иначе прежний RAG из 10-й лабы.
RAG_ENGINE = os.getenv("RAG_ENGINE", "auto").strip().lower()

_rag_pack = None
_hw11 = None


def _provider_label() -> str:
    if _hw11 is not None and _hw11.ready:
        return "ML-HW11 RAG"
    if RAG_ENABLED:
        return f"RAG/{RAG_BASE}"
    return "Ollama" if LLM_BACKEND == "ollama" else "llama-server"


def _repo_root() -> Path:
    env = os.getenv("HW11_REPO_DIR") or os.getenv("REPO_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[1]


def _load_rag():
    global _rag_pack
    if _rag_pack is not None:
        return _rag_pack
    root = _repo_root()
    hw = root / "labs" / "ML-HW10"
    if not hw.is_dir():
        hw = root / "ML-HW10"
    if str(hw) not in sys.path:
        sys.path.insert(0, str(hw))
    from rag_system import GenParams, ensure_resume_indices, rag_answer

    packs = ensure_resume_indices(force=False)
    if RAG_BASE not in packs:
        raise KeyError(f"Unknown RAG_BASE={RAG_BASE}, available={list(packs)}")
    _rag_pack = {
        "pack": packs[RAG_BASE],
        "rag_answer": rag_answer,
        "GenParams": GenParams,
    }
    return _rag_pack


def _use_hw11() -> bool:
    if _hw11 is None or not _hw11.ready:
        return False
    if RAG_ENGINE in {"legacy", "hw10"}:
        return False
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _hw11
    if RAG_ENGINE not in {"legacy", "hw10"} and RAG_ENABLED:
        engine = create_engine()
        try:
            await engine.start()
            _hw11 = engine
        except Exception as error:
            _hw11 = engine
            engine.status = "error"
            engine.detail = str(error)
            engine.ready = False
    try:
        yield
    finally:
        try:   # AI-HR: выполняющиеся шаги помечаются «прерван» и продолжаются после запуска; планировщик не теряет задания
            import aihr_app as _aihr_app
            _aihr_app.engine.shutdown()
        except Exception:  # noqa: BLE001
            pass
        if _hw11 is not None:
            await _hw11.close()
            _hw11 = None
        await hw13_close()


app = FastAPI(lifespan=lifespan)
app.include_router(aihr_router)
app.include_router(hw13_router)

# Основное веб-приложение AI-HR по ТЗ (роли, голосовое собеседование) — только через графы LangGraph из Lab10 (HW15)
from aihr_app import router as aihr_app_router, agent_available, _health_payload  # noqa: E402
app.include_router(aihr_app_router)


class ChatRequest(BaseModel):
    message: str
    approach: str = Field(default="baseline")
    mode: str = Field(default=DEFAULT_MODE)
    tags: bool = Field(default=False)
    retriever: str = Field(default="hybrid")
    passes: str = Field(default="single")


@app.get("/aihr", response_class=HTMLResponse)
async def aihr_page():
    html_path = Path("static") / "aihr.html"
    html = html_path.read_text(encoding="utf-8")
    html = html.replace("{{MODEL_LABEL}}", MODEL)
    return html


@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html", "r", encoding="utf-8") as f:
        html = f.read()
    html = html.replace("{{MODEL_LABEL}}", MODEL)
    html = html.replace("{{PROVIDER_LABEL}}", _provider_label())
    return html


async def _stream_ollama(message: str):
    payload = {
        "model": MODEL,
        "stream": True,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": message},
        ],
        "options": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": TOP_K,
            "num_predict": MAX_TOKENS,
            "num_ctx": 4096,  # модель целиком на GPU, без лагов ПК
        },
    }
    async with httpx.AsyncClient(timeout=None) as client:
        async with client.stream(
            "POST",
            f"{LLM_BASE_URL}/api/chat",
            json=payload,
        ) as response:
            if response.status_code != 200:
                error = await response.aread()
                yield f"data: {json.dumps({'error': error.decode()}, ensure_ascii=False)}\n\n"
                return
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                content = (data.get("message") or {}).get("content") or data.get("response")
                if content:
                    yield f"data: {json.dumps({'content': content}, ensure_ascii=False)}\n\n"
                if data.get("done"):
                    break


async def _stream_rag(message: str):
    import anyio

    rag = _load_rag()
    params = rag["GenParams"](
        temperature=TEMPERATURE,
        top_k=TOP_K,
        top_p=TOP_P,
        max_new_tokens=MAX_TOKENS,
    )

    def _run():
        return rag["rag_answer"](
            message,
            rag["pack"]["index"],
            rag["pack"]["documents"],
            top_k=RAG_TOP_K,
            distance_threshold=RAG_DISTANCE,
            params=params,
            lang="ru",
            model=MODEL,
        )

    out = await anyio.to_thread.run_sync(_run)
    answer = out.get("answer") or ""
    sources = []
    for doc in out.get("relevant") or []:
        sources.append({"id": "", "text": doc, "kind": "resume"})
    payload = {"content": answer}
    if sources:
        payload["sources"] = {
            "approach": "baseline",
            "label": "Базовая RAG (ML-HW10)",
            "mode": None,
            "resumes": sources,
            "groups": [],
            "relations": [],
            "chunks": [],
        }
    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_hw11(message: str, approach: str, mode: str, tags: bool = False):
    result = await _hw11.answer(message, approach, mode, tags=tags)
    yield f"data: {json.dumps({'content': result['answer'], 'sources': result['sources'], 'meta': result.get('meta')}, ensure_ascii=False)}\n\n"


async def _stream_hw12(message: str, retriever: str, passes: str):
    from hw12_backend import answer_chat

    result = await answer_chat(message, retriever, passes)
    yield f"data: {json.dumps({'content': result['answer'], 'sources': result['sources'], 'meta': result.get('meta')}, ensure_ascii=False)}\n\n"


@app.post("/api/chat")
async def chat(request: ChatRequest):
    async def generate():
        try:
            approach = (request.approach or "baseline").strip().lower()
            mode = (request.mode or DEFAULT_MODE).strip().lower()
            if approach == "hw13":
                async for chunk in stream_hw13(request.message):
                    yield chunk
                return
            if approach == "hw12":
                async for chunk in _stream_hw12(request.message, request.retriever, request.passes):
                    yield chunk
                return
            if mode not in MODES:
                mode = DEFAULT_MODE
            if _use_hw11():
                async for chunk in _stream_hw11(request.message, approach, mode, bool(request.tags) and approach == "baseline"):
                    yield chunk
            elif RAG_ENABLED:
                if approach in {"long", "light"}:
                    yield f"data: {json.dumps({'error': 'LongRAG и LightRAG недоступны: не загружен индекс ML-HW11. ' + ((_hw11.detail if _hw11 else '') or 'Проверьте data/ML-HW11/.')}, ensure_ascii=False)}\n\n"
                    return
                async for chunk in _stream_rag(request.message):
                    yield chunk
            else:
                async for chunk in _stream_ollama(request.message):
                    yield chunk
        except httpx.ConnectError:
            yield f"data: {json.dumps({'error': 'Ollama недоступен. Запустите ollama serve.'}, ensure_ascii=False)}\n\n"
        except Exception as error:
            yield f"data: {json.dumps({'error': str(error)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/health")
async def health():
    # ТЗ 4.1 / FR-026: 200 ok — готов; 200 warming — прогрев ASR/TTS (плашка «недоступен» не нужна); 503 — реально недоступен
    import anyio
    code, payload = await anyio.to_thread.run_sync(_health_payload)
    if code == 503 or payload.get("status") == "unavailable":
        return JSONResponse({"status": "unavailable", "detail": payload.get("detail", "")}, status_code=503)
    if payload.get("status") == "warming":
        return {"status": "warming", "detail": payload.get("detail", ""), "provider": _provider_label(), "local": True}
    info = {
        "status": "ok",
        "provider": _provider_label(),
        "backend": LLM_BACKEND,
        "base_url": LLM_BASE_URL,
        "model": MODEL,
        "rag_enabled": RAG_ENABLED,
        "rag_base": RAG_BASE if RAG_ENABLED else None,
        "rag_engine": "hw11" if _use_hw11() else ("legacy" if RAG_ENABLED else None),
        "hw11": None,
        "hw13": None,
        "local": True,
        "aihr": None,
    }
    try:
        info["aihr"] = aihr_health()
    except Exception as exc:
        info["aihr"] = {"ready": False, "detail": str(exc)}
    try:
        info["hw13"] = await hw13_health()
    except Exception as exc:
        info["hw13"] = {"ready": False, "detail": str(exc)}
    if _hw11 is not None:
        info["hw11"] = {
            "status": _hw11.status,
            "ready": _hw11.ready,
            "light_ready": _hw11.light_ready,
            "detail": _hw11.detail,
        }
    if RAG_ENABLED and not _use_hw11():
        try:
            pack = _load_rag()["pack"]
            info["rag_docs"] = pack["index"].ntotal
        except Exception as exc:
            info["rag_error"] = str(exc)
    return info
