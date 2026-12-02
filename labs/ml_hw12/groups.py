"""Контрольный LongRAG на тех же фрагментах, что BM25 и dense.

Группы собираются внутри категории, пока оценка длины не превысит GROUP_TOKENS токенов (600: в ML-HW11 было 2000, уменьшено под окно 4096).
Длина фрагмента оценена по самому длинному куску архива: он нарезан в 256 токенов,
поэтому оценка самого длинного куска равна 256. В группу попадает минимум квадрата L2
её фрагментов. В ответ идут 5 ближайших групп. Это настройки выбранного в ML-HW11
варианта, заново собранные на размеченном подкорпусе.
"""

from __future__ import annotations

from collections import defaultdict

from .config import GROUP_TOKENS, TOP_GROUPS


def build_groups(chunks, limit=GROUP_TOKENS):
    by_category = defaultdict(list)
    for chunk in chunks:
        by_category[chunk.category].append(chunk)
    groups = []
    for category in sorted(by_category):
        current = []
        size = 0
        for chunk in sorted(by_category[category], key=lambda item: (item.doc_id, item.chunk_id)):
            if current and size + chunk.tokens > limit:
                groups.append(tuple(current))
                current, size = [], 0
            current.append(chunk)
            size += chunk.tokens
        if current:
            groups.append(tuple(current))
    return tuple(groups)


def group_hits(retriever, query, top_groups=TOP_GROUPS):
    """Один поисковый вызов: dense по фрагментам, затем свёртка в группы."""
    order, scores = retriever.dense_candidates(query, len(retriever.chunks))
    groups = build_groups(retriever.chunks)
    owner = {}
    best = {}
    for number, group in enumerate(groups, start=1):
        group_id = f"G{number:04d}"
        best[group_id] = {"distance": float("inf"), "chunks": group}
        for chunk in group:
            owner[chunk.chunk_id] = group_id
    for position in order:
        chunk = retriever.chunks[int(position)]
        group_id = owner[chunk.chunk_id]
        distance = float(scores[int(position)])
        if distance < best[group_id]["distance"]:
            best[group_id]["distance"] = distance
    ranked = sorted(best, key=lambda group_id: (best[group_id]["distance"], group_id))
    ranked = [group_id for group_id in ranked if best[group_id]["distance"] < float("inf")][:top_groups]
    return [(group_id, best[group_id]["chunks"], best[group_id]["distance"]) for group_id in ranked]


def render_group(group_id, chunks):
    lines = [f"Группа {group_id}"]
    lines.extend(f"[{chunk.doc_id}] {chunk.shown}" for chunk in chunks)
    return "\n".join(lines)
