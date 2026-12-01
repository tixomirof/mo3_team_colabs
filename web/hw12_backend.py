"""Ответ новой ветки чата: BM25, dense или RRF, один поиск или повторный."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.getenv("HW12_REPO_DIR") or os.getenv("HW11_REPO_DIR") or os.getenv("REPO_ROOT") or Path(__file__).resolve().parents[1]).resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.ml_hw12.config import MAX_SEARCH_CALLS, REFUSAL
from labs.ml_hw12.questions import Question

METHOD_LABELS = {
    "bm25": "BM25",
    "dense": "dense MiniLM + FAISS",
    "hybrid": "гибридный RRF",
}
PASS_LABELS = {"single": "однократный", "iterative": "повторный"}
_STATE = {}


def _mock(message, method, passes):
    searches = 2 if passes == "iterative" else 1
    lowered = (message or "").casefold()
    refusal = any(word in lowered for word in ("kubernetes", "sap", "беспилот"))
    if refusal:
        answer = REFUSAL
        items = []
    else:
        answer = "Химическая завивка и окраска волос указаны в резюме [R1]."
        items = [{
            "id": "R1",
            "snippet": "Химическая завивка и окраска волос.",
            "full_text": "Кандидат №1. Химическая завивка и окраска волос.",
        }]
    return _payload(answer, items, method, passes, searches, "qwen3:4b-instruct")


def _payload(answer, items, method, passes, searches, model):
    label = (
        f"Поиск ML-HW12 · {METHOD_LABELS.get(method, method)} · "
        f"{PASS_LABELS.get(passes, passes)}"
    )
    return {
        "answer": answer,
        "sources": {
            "approach": "hw12",
            "label": label,
            "model": model,
            "mode": passes,
            "used": bool(items),
            "items": items,
            "searches": searches,
        },
        "meta": {"label": label, "model": model, "approach": "hw12", "searches": searches},
    }


def _engine():
    if "retriever" not in _STATE:
        from labs.ml_hw12.chunks import load_store
        from labs.ml_hw12.generate import open_generator
        from labs.ml_hw12.retrieve import Retriever

        store = load_store()
        retriever = Retriever(store)
        retriever.retrieve("прогрев", "dense", 1)
        _STATE["store"] = store
        _STATE["retriever"] = retriever
        _STATE["generator"] = open_generator()
    return _STATE["store"], _STATE["retriever"], _STATE["generator"]


def _documents(store):
    texts = {}
    for chunk in store.chunks:
        texts.setdefault(chunk.doc_id, []).append(chunk.shown)
    return {doc_id: "\n\n".join(parts) for doc_id, parts in texts.items()}


def _answer_sync(message, method, passes):
    from hw11_backend import cited_ids, polish_answer

    from labs.ml_hw12.loop import answer_iterative, answer_once

    store, retriever, generator = _engine()
    question = Question("chat", "чат", "chat", message, "")
    if passes == "iterative":
        run = answer_iterative(
            question, retriever, generator, method, max_calls=MAX_SEARCH_CALLS, variant="chat",
        )
    else:
        run = answer_once(question, retriever, generator, method, variant="chat")
    answer = polish_answer(run.answer)
    documents = _documents(store)
    items = []
    seen = set()
    for doc_id in cited_ids(answer):
        if doc_id in seen or doc_id not in documents:
            continue
        seen.add(doc_id)
        text = documents[doc_id]
        snippet = " ".join(text.split())
        items.append({
            "id": doc_id,
            "snippet": snippet[:149] + ("…" if len(snippet) > 150 else ""),
            "full_text": text,
        })
    return _payload(answer, items, method, passes, run.searches, generator.name)


async def answer_chat(message, method="hybrid", passes="single"):
    import anyio

    method = method if method in METHOD_LABELS else "hybrid"
    passes = passes if passes in PASS_LABELS else "single"
    if os.getenv("HW11_MOCK_LLM", "").strip() in {"1", "true", "True", "yes"}:
        return _mock(message, method, passes)
    return await anyio.to_thread.run_sync(lambda: _answer_sync(message, method, passes))


def repo_hint():
    return Path(__file__).resolve().parents[1]
