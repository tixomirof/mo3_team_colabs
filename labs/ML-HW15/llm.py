"""Нативный клиент Ollama /api/chat с num_ctx=4096 (модель целиком на GPU)."""

from __future__ import annotations

import json
import os
import urllib.request

import requests
from pydantic import BaseModel

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", os.environ.get("LLM_BASE_URL", os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))).rstrip("/")
MODEL_NAME = os.environ.get("LLM_MODEL", os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct"))
NUM_CTX = 4096
KEEP_ALIVE = "15m"


def ollama_chat(
    messages: list,
    temperature: float = 0.2,
    num_predict: int = 1024,
    seed: int | None = 7,
    fmt: str | None = None,
    timeout: float = 600.0,
) -> str:
    options = {
        "num_ctx": NUM_CTX,
        "temperature": temperature,
        "num_predict": num_predict,
    }
    if seed is not None:
        options["seed"] = seed
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "stream": False,
        "options": options,
        "keep_alive": KEEP_ALIVE,
    }
    if fmt:
        payload["format"] = fmt
    resp = requests.post(f"{OLLAMA_HOST}/api/chat", json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return ((data.get("message") or {}).get("content") or "").strip()


def chat_text(
    messages: list,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    seed: int = 7,
    fmt: str | None = None,
) -> str:
    return ollama_chat(messages, temperature=temperature, num_predict=max_tokens, seed=seed, fmt=fmt)


def chat_json(
    schema: type[BaseModel],
    system: str,
    user: str,
    temperature: float = 0.2,
    seed: int = 7,
) -> BaseModel:
    import json_repair

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_error = None
    raw = ""
    for attempt in range(2):
        raw = chat_text(messages, temperature=temperature, max_tokens=1024, seed=seed + attempt, fmt="json")
        try:
            data = json_repair.loads(raw)
            if isinstance(data, str):
                data = json_repair.loads(data)
            return schema.model_validate(data)
        except Exception as exc:
            last_error = exc
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"Ответ нельзя разобрать ({exc}). "
                    "Верни только один валидный JSON-объект по схеме, без markdown и без пояснений."
                ),
            })
    raise RuntimeError(f"Не удалось получить валидный JSON.\nСырой ответ:\n{raw}\nОшибка: {last_error}")


def warmup() -> str:
    text = ollama_chat(
        messages=[{"role": "user", "content": "Ответь одним словом: готово"}],
        temperature=0,
        num_predict=8,
        seed=1,
    )
    return text


def print_loaded_model() -> None:
    try:
        with urllib.request.urlopen(f"{OLLAMA_HOST}/api/ps", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        print(f"Не удалось прочитать /api/ps: {exc}")
        return
    models = data.get("models") or []
    if not models:
        print("ollama ps: модель не загружена")
        return
    for m in models:
        name = m.get("name") or m.get("model") or "?"
        size = m.get("size") or 0
        vram = m.get("size_vram") or 0
        ctx = m.get("context_length") or (m.get("details") or {}).get("context_length")
        gpu_pct = (100.0 * vram / size) if size else 0.0
        print(
            f"Загружена модель: {name}; context_length={ctx}; "
            f"size={size / (1024 ** 3):.2f} ГиБ; size_vram={vram / (1024 ** 3):.2f} ГиБ "
            f"({gpu_pct:.0f}% GPU)"
        )
