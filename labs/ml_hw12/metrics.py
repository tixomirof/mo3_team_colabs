"""Recall@k, MRR@k и nDCG@k.

Для Recall и MRR релевантен фрагмент с rel > 0.
nDCG использует сами оценки 0, 1 и 2.
Позиция i в формуле начинается с 1: DCG = Σ rel_i / log2(i + 1).
Идеальный порядок строится по всей разметке вопроса, а не только по найденным фрагментам.
"""

from __future__ import annotations

import math


def recall_at_k(ranking, labels, k):
    relevant = [chunk_id for chunk_id, rel in labels.items() if rel > 0]
    if not relevant:
        return None
    found = {hit.chunk_id for hit in ranking[:k] if labels[hit.chunk_id] > 0}
    return len(found) / len(relevant)


def mrr_at_k(ranking, labels, k):
    if not any(rel > 0 for rel in labels.values()):
        return None
    for rank, hit in enumerate(ranking[:k], start=1):
        if labels[hit.chunk_id] > 0:
            return 1 / rank
    return 0.0


def dcg(grades):
    total = 0.0
    for index, grade in enumerate(grades, start=1):
        total += grade / math.log2(index + 1)
    return total


def ndcg_at_k(ranking, labels, k):
    if not any(rel > 0 for rel in labels.values()):
        return None
    gains = [labels[hit.chunk_id] for hit in ranking[:k]]
    if len(gains) < k:
        gains = [*gains, *([0] * (k - len(gains)))]
    ideal = sorted(labels.values(), reverse=True)[:k]
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0:
        return None
    return dcg(gains) / ideal_dcg


def metric_row(ranking, labels, k):
    return {
        "recall": recall_at_k(ranking, labels, k),
        "mrr": mrr_at_k(ranking, labels, k),
        "ndcg": ndcg_at_k(ranking, labels, k),
    }


def mean_metrics(rows):
    """Среднее по вопросам, у которых метрика посчитана. Вопросы без ответа дают None."""
    summary = {}
    for key in ("recall", "mrr", "ndcg"):
        values = [row[key] for row in rows if row[key] is not None]
        summary[key] = sum(values) / len(values) if values else None
        summary[key + "_n"] = len(values)
    return summary
