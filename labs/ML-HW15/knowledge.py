"""Разрешённая база знаний компании: эмбеддинги + косинусный FAISS, с версией документа."""

from __future__ import annotations

import faiss
import numpy as np

from corpus import _embed, _l2_normalize

COMPANY_DOCS = [
    {
        "title": "Политика удалённой работы",
        "version": "v2.1",
        "text": (
            "Сотрудники операционных и продуктовых команд работают в гибридном графике: "
            "3 дня в офисе в Екатеринбурге и 2 дня удалённо. "
            "Полностью удалённый формат возможен после окончания испытательного срока "
            "по согласованию с руководителем команды. "
            "Для полностью удалённых сотрудников компания один раз в квартал "
            "оплачивает поездку в офис на командную сессию. "
            "Ядро рабочего дня по Екатеринбургу (UTC+5) — с 11:00 до 17:00, "
            "остальное время гибкое."
        ),
    },
    {
        "title": "Оформление, ДМС и бонусы",
        "version": "v1.4",
        "text": (
            "Трудоустройство — по трудовому договору, белая зарплата. "
            "Для специалиста по учёту и документообороту (1С) вилка оклада на руки: "
            "от 70 000 до 110 000 ₽, конкретное предложение зависит от результатов "
            "первичного и профессионального этапов. "
            "ДМС подключается после трёх месяцев работы. "
            "После испытательного срока действует квартальный бонус до 15% оклада "
            "по результатам команды. Релокационный пакет для иногородних не предусмотрен, "
            "офис находится в Екатеринбурге."
        ),
    },
    {
        "title": "Этапы найма и испытательный срок",
        "version": "v3.0",
        "text": (
            "Воронка найма: (1) первичное интервью с AI-HR, "
            "(2) проверка HR-отчёта человеком, "
            "(3) профессиональное интервью с командой, "
            "(4) оффер. "
            "Решение о переходе на следующий этап принимает нанимающий менеджер, "
            "в системе его фиксирует HR-специалист; AI-агент решение о найме не принимает "
            "и кандидату его не сообщает. "
            "Испытательный срок — 3 месяца. "
            "Обратная связь по итогам первичного интервью направляется кандидату только HR."
        ),
    },
    {
        "title": "Корпоративные критерии оценки первичного интервью",
        "version": "v1.1",
        "text": (
            "Оценки ставятся только по транскрипции, без анализа голоса, лица и пауз. "
            "Шкала 0–100. Технические навыки: точность и полнота ответов про опыт и инструменты. "
            "Коммуникация: ясность формулировок и следование диалогу. "
            "Соответствие вакансии: близость опыта требованиям роли. "
            "Итоговый балл — целостная оценка по этим трём осям. "
            "Если данных недостаточно, балл не ставится, указывается «нет данных»."
        ),
    },
]

_INDEX = None
_TEXTS: list[str] = []


def _doc_text(doc: dict) -> str:
    return f"{doc['title']} {doc['version']} {doc['text']}"


def _index():
    global _INDEX, _TEXTS
    if _INDEX is not None:
        return _INDEX
    _TEXTS = [_doc_text(d) for d in COMPANY_DOCS]
    vectors = _l2_normalize(_embed(_TEXTS))
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    _INDEX = index
    return _INDEX


def _lexical_kb(query: str, k: int) -> list[dict]:
    """Запасной лексический поиск (основы слов), если эмбеддинги недоступны."""
    from corpus import stems

    q = set(stems(query))
    scored = []
    for doc in COMPANY_DOCS:
        d = stems(_doc_text(doc))
        overlap = sum(1 for s in d if s in q)
        scored.append((overlap / (len(d) ** 0.5 or 1.0), doc))
    scored.sort(key=lambda x: -x[0])
    hits = [dict(doc, score=round(float(sc), 4), retriever="lexical") for sc, doc in scored[: max(int(k), 1)]]
    return _filter_kb(query, hits) or hits[:1]


def retrieve_kb(query: str, k: int = 2) -> list[dict]:
    """Семантический поиск по разрешённым документам компании (фолбэк — лексический)."""
    try:
        index = _index()
        q = _l2_normalize(_embed([query or ""]))
    except Exception:
        return _lexical_kb(query, k)
    scores, indices = index.search(q, max(int(k), 1))
    out = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        doc = dict(COMPANY_DOCS[int(idx)])
        doc["score"] = float(score)
        out.append(doc)
    return _filter_kb(query, out) or [dict(COMPANY_DOCS[0], score=0.0)]


_INTERNAL_TITLES = {"Корпоративные критерии оценки первичного интервью"}
_INTERNAL_CUES = ("критер", "оценк интерв", "балл интерв", "шкал", "hitl", "транскрипц")


def _filter_kb(query: str, docs: list[dict]) -> list[dict]:
    """Внутренние критерии оценки не подмешиваем в ответы про условия работы или смысл вопроса."""
    q = (query or "").lower().replace("ё", "е")
    if any(c in q for c in _INTERNAL_CUES):
        return docs
    return [d for d in docs if d.get("title") not in _INTERNAL_TITLES]
