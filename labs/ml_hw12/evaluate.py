"""Оценка ответа по шкале ML-HW11 и покрытие обязательных фактов."""

from __future__ import annotations

import re

from .labels import fact_supported
from .loop import _looks_like_refusal

_NAMED = re.compile(
    r"(?<!\w)[RrРр]\s?(\d{1,3})(?!\d)"
    r"|(?:кандидат\w*|резюме)\s*(?:№|N|n)?\s*(\d{1,3})(?!\d)",
    flags=re.IGNORECASE,
)


def fact_coverage(question, chunks):
    """Сколько обязательных фактов подтверждены текстом, который реально попал в контекст."""
    if not question.facts:
        return None
    found = sum(
        1 for fact in question.facts
        if any(fact_supported(fact, chunk.text) for chunk in chunks)
    )
    return found, len(question.facts)


def named_docs(answer):
    """Резюме, названные в ответе: [R123], R123, «кандидат №123», «резюме 123»."""
    found = []
    for match in _NAMED.finditer(answer or ""):
        number = match.group(1) or match.group(2)
        doc = f"R{int(number)}"
        if doc not in found:
            found.append(doc)
    return found


def _years_invented(answer):
    text = (answer or "").casefold().replace("ё", "е")
    return re.search(r"\d+\s*(год|года|лет)\b", text) is not None


def answer_score(question, answer, chunks):
    """0 — неверно или выдумано, 1 — часть фактов, 2 — полный подтверждённый ответ.

    Факт засчитан, если слова факта есть в ответе и названо резюме, чей фрагмент в контексте
    этот факт содержит. Верные слова при неверном или не названном кандидате не засчитываются.
    Для вопроса без ответа 2 получает корректный отказ. Отказ при имеющемся ответе — 0.
    """
    if not question.answerable:
        if question.id == "N1" and _years_invented(answer):
            return 0
        return 2 if _looks_like_refusal(answer) else 0

    folded = (answer or "").casefold().replace("ё", "е")
    named = set(named_docs(answer))
    confirmed = 0
    for fact in question.facts:
        cues_ok = all(cue.casefold().replace("ё", "е") in folded for cue in fact.cues)
        support = {chunk.doc_id for chunk in chunks if fact_supported(fact, chunk.text)}
        if cues_ok and named & support:
            confirmed += 1
    if confirmed == len(question.facts):
        return 2
    return 1 if confirmed else 0


def chunks_by_ids(store, chunk_ids):
    index = store.by_id()
    return [index[chunk_id] for chunk_id in chunk_ids if chunk_id in index]
