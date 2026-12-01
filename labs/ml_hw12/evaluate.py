"""Оценка ответа по шкале ML-HW11 и покрытие обязательных фактов."""

from __future__ import annotations

import re

from .labels import fact_supported
from .loop import _looks_like_refusal, cited_docs


def fact_coverage(question, chunks):
    """Сколько обязательных фактов подтверждены текстом, который реально попал в контекст."""
    if not question.facts:
        return None
    found = sum(
        1 for fact in question.facts
        if any(fact_supported(fact, chunk.text) for chunk in chunks)
    )
    return found, len(question.facts)


def _years_invented(answer):
    text = (answer or "").casefold().replace("ё", "е")
    return re.search(r"\d+\s*(год|года|лет)\b", text) is not None


def answer_score(question, answer, chunks):
    """0 — неверно или выдумано, 1 — часть фактов, 2 — полный подтверждённый ответ.

    Для вопроса без ответа 2 получает корректный отказ. Отказ при имеющемся ответе — 0.
    Факт засчитан как подтверждённый, если слова факта есть в ответе и ссылка ведёт
    на резюме, чей фрагмент в контексте этот факт содержит.
    """
    if not question.answerable:
        if question.id == "N1" and _years_invented(answer):
            return 0
        if _looks_like_refusal(answer):
            return 2
        folded = (answer or "").casefold().replace("ё", "е")
        if any(claim.casefold().replace("ё", "е") in folded for claim in question.positive_claims):
            return 0
        return 0

    folded = (answer or "").casefold().replace("ё", "е")
    cited = set(cited_docs(answer))
    confirmed = 0
    mentioned = 0
    for fact in question.facts:
        cues_ok = all(cue.casefold().replace("ё", "е") in folded for cue in fact.cues)
        support = {chunk.doc_id for chunk in chunks if fact_supported(fact, chunk.text)}
        if cues_ok:
            mentioned += 1
        if cues_ok and cited & support:
            confirmed += 1
    if confirmed == len(question.facts):
        return 2
    if mentioned:
        return 1
    return 0


def chunks_by_ids(store, chunk_ids):
    index = store.by_id()
    return [index[chunk_id] for chunk_id in chunk_ids if chunk_id in index]
