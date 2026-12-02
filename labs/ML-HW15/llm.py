"""Нативный клиент Ollama /api/chat с num_ctx=4096 (модель целиком на GPU)."""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.request

import requests
from pydantic import BaseModel

log = logging.getLogger("ml_hw15.llm")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", os.environ.get("LLM_BASE_URL", os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))).rstrip("/")
MODEL_NAME = os.environ.get("LLM_MODEL", os.environ.get("OLLAMA_MODEL", "qwen3:4b-instruct"))
NUM_CTX = 4096
KEEP_ALIVE = "15m"

# --- Бюджет контекста (num_ctx=4096 НЕ увеличиваем: иначе модель не помещается на GPU и лагает ПК) ---
# Ollama 0.40+ отвечает 400 «request (N tokens) exceeds the available context size (4096 tokens)»,
# если ПРОМПТ длиннее окна. Русский текст и JSON токенизируются плотно (≈2–3 символа на токен),
# поэтому оцениваем консервативно и режем середину длинных сообщений ещё до отправки.
CHARS_PER_TOKEN = float(os.environ.get("HW15_CHARS_PER_TOKEN", "2.0"))
TEMPLATE_OVERHEAD = 24      # служебные токены чат-шаблона на сообщение
PROMPT_MARGIN = 160         # запас на ошибку оценки токенов
GEN_RESERVE_CAP = 768       # сколько токенов оставляем под ответ модели (num_predict режется окном)
MIN_KEEP_CHARS = 400        # меньше этого сообщение не ужимаем
TRIM_MARKER = "\n[…часть текста сокращена, чтобы уместиться в контекст модели…]\n"

STATS = {"requests": 0, "pre_trimmed": 0, "retried_after_400": 0, "http_errors": 0}


class OllamaHTTPError(requests.exceptions.HTTPError):
    """HTTP-ошибка Ollama вместе с телом ответа (раньше оно терялось: «400 Bad Request» без причины)."""

    def __init__(self, status: int, body: str, url: str, response=None):
        super().__init__(f"Ollama {status} для {url}: {body[:600]}", response=response)
        self.status = status
        self.body = body


def estimate_tokens(text: str, cpt: float | None = None) -> int:
    return int(len(text or "") / (cpt or CHARS_PER_TOKEN)) + 1


def messages_tokens(messages: list, cpt: float | None = None) -> int:
    return sum(estimate_tokens(str(m.get("content") or ""), cpt) + TEMPLATE_OVERHEAD for m in messages)


def trim_middle(text: str, max_chars: int, marker: str = TRIM_MARKER) -> str:
    """Оставляет начало (60%) и конец (40%) текста, вырезая середину."""
    text = text or ""
    if len(text) <= max_chars:
        return text
    keep = max(max_chars - len(marker), 80)
    head = int(keep * 0.6)
    tail = keep - head
    return text[:head].rstrip() + marker + text[-tail:].lstrip()


def prompt_budget(num_predict: int) -> int:
    """Сколько токенов можно отдать промпту, чтобы осталось место под ответ."""
    return NUM_CTX - min(int(num_predict or 0), GEN_RESERVE_CAP) - PROMPT_MARGIN


def fit_messages(messages: list, max_prompt_tokens: int, cpt: float | None = None) -> list:
    """Сжимает самые длинные сообщения (сначала user/assistant, system — в последнюю очередь)."""
    msgs = [dict(m) for m in messages]
    cpt = cpt or CHARS_PER_TOKEN
    for _ in range(8):
        total = messages_tokens(msgs, cpt)
        if total <= max_prompt_tokens:
            break
        excess_chars = int((total - max_prompt_tokens) * cpt) + len(TRIM_MARKER) + 40
        order = sorted(
            range(len(msgs)),
            key=lambda i: (msgs[i].get("role") == "system", -len(str(msgs[i].get("content") or ""))),
        )
        target = next((i for i in order if len(str(msgs[i].get("content") or "")) - excess_chars >= MIN_KEEP_CHARS), None)
        if target is None:
            target = max(range(len(msgs)), key=lambda i: len(str(msgs[i].get("content") or "")))
        content = str(msgs[target].get("content") or "")
        new_len = max(len(content) - excess_chars, MIN_KEEP_CHARS)
        if new_len >= len(content):
            break
        msgs[target]["content"] = trim_middle(content, new_len)
    return msgs


_CTX_RE = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")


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
    url = f"{OLLAMA_HOST}/api/chat"
    STATS["requests"] += 1

    # 1) упреждающее сжатие: промпт + место под ответ должны помещаться в num_ctx
    budget = prompt_budget(num_predict)
    if messages_tokens(messages) > budget:
        before = sum(len(str(m.get("content") or "")) for m in messages)
        messages = fit_messages(messages, budget)
        after = sum(len(str(m.get("content") or "")) for m in messages)
        STATS["pre_trimmed"] += 1
        log.warning("Промпт сокращён под num_ctx=%s: %s → %s символов", NUM_CTX, before, after)
        payload["messages"] = messages

    last_exc: OllamaHTTPError | None = None
    for attempt in range(3):
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code < 400:
            data = resp.json()
            return ((data.get("message") or {}).get("content") or "").strip()
        body = (resp.text or "")[:1500]
        STATS["http_errors"] += 1
        log.error("Ollama HTTP %s (попытка %s): %s", resp.status_code, attempt + 1, body)
        last_exc = OllamaHTTPError(resp.status_code, body, url, response=resp)
        match = _CTX_RE.search(body)
        if resp.status_code == 400 and match and attempt < 2:
            # 2) Ollama сам сообщил реальное число токенов — пересчитываем плотность и ужимаем точно
            actual, limit = int(match.group(1)), int(match.group(2))
            chars = sum(len(str(m.get("content") or "")) for m in payload["messages"])
            real_cpt = max(chars / max(actual, 1), 0.8)
            target = limit - min(int(num_predict or 0), GEN_RESERVE_CAP) - PROMPT_MARGIN - 200 * (attempt + 1)
            payload["messages"] = fit_messages(payload["messages"], target, cpt=real_cpt * 0.92)
            STATS["retried_after_400"] += 1
            log.warning("Повтор после 400: запрос %s токенов > %s; ужато до %s символов (≈%.2f симв/токен)",
                        actual, limit, sum(len(str(m.get("content") or "")) for m in payload["messages"]), real_cpt)
            continue
        break
    assert last_exc is not None
    raise last_exc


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
    max_tokens: int = 1024,
) -> BaseModel:
    import json_repair

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_error = None
    raw = ""
    for attempt in range(2):
        raw = chat_text(messages, temperature=temperature, max_tokens=max_tokens, seed=seed + attempt, fmt="json")
        try:
            data = json_repair.loads(raw)
            if isinstance(data, str):
                data = json_repair.loads(data)
            return schema.model_validate(data)
        except Exception as exc:
            last_error = exc
            messages.append({"role": "assistant", "content": raw[:700]})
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
