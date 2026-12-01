"""Три поисковика по одним и тем же фрагментам: BM25, dense и RRF.

Dense — это прежние векторы MiniLM и FAISS IndexFlatL2.
Меньший квадрат L2 означает более близкий фрагмент. Это не DPR:
отдельной обученной пары «вопрос — документ» здесь нет.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .chunks import normalize
from .config import BM25_B, BM25_K1, EMBEDDINGS, N_CANDIDATES, RRF_C

TOKEN = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)
STOPWORDS = frozenset(normalize(word) for word in (
    "и", "в", "во", "на", "по", "с", "со", "к", "ко", "о", "об", "от", "для", "из", "у",
    "за", "до", "при", "или", "а", "но", "не", "ни", "что", "как", "кто", "кого", "какой",
    "какая", "какое", "какие", "какого", "если", "это", "его", "ее", "её", "их", "бы",
    "ли", "же", "уже", "есть", "нет", "согласно", "между", "приведи", "пример",
    "каждой", "каждого", "двух", "разных", "кандидата", "кандидатов", "кандидат",
    "резюме", "который", "которая", "которые",
))


def tokenize(text):
    """Одинаковые правила для фрагмента и запроса: нижний регистр, ё → е, без стоп-слов."""
    tokens = []
    for raw in TOKEN.findall(text or ""):
        token = normalize(raw)
        if len(token) < 2 or token in STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def rrf_scores(rankings, c=RRF_C):
    """Сумма 1 / (c + rank). Позиция начинается с 1. Нет фрагмента в списке — вклад 0."""
    scores = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (c + rank)
    return scores


class BM25:
    def __init__(self, documents, k1=BM25_K1, b=BM25_B):
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(text) for text in documents]
        self.n = len(self.docs)
        self.avgdl = (sum(len(doc) for doc in self.docs) / self.n) if self.n else 0.0
        df = {}
        for doc in self.docs:
            for term in set(doc):
                df[term] = df.get(term, 0) + 1
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.tf = [dict.fromkeys(doc, 0) for doc in self.docs]
        for row, doc in zip(self.tf, self.docs, strict=True):
            for term in doc:
                row[term] += 1

    def scores(self, query):
        terms = tokenize(query)
        result = np.zeros(self.n, dtype=np.float64)
        if not terms or self.avgdl == 0:
            return result
        for index, freqs in enumerate(self.tf):
            length = len(self.docs[index])
            for term in terms:
                freq = freqs.get(term, 0)
                if not freq:
                    continue
                denom = freq + self.k1 * (1 - self.b + self.b * length / self.avgdl)
                result[index] += self.idf.get(term, 0.0) * freq * (self.k1 + 1) / denom
        return result


def _embed_query(text):
    import os

    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = getattr(_embed_query, "tokenizer", None)
    model = getattr(_embed_query, "model", None)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(EMBEDDINGS)
        model = AutoModel.from_pretrained(EMBEDDINGS)
        model.eval()
        _embed_query.tokenizer = tokenizer
        _embed_query.model = model
    inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        vector = model(**inputs).last_hidden_state.mean(dim=1)
    return vector.cpu().numpy().astype("float32")


def search_text(query):
    """Как в ML-HW10: из фразы для эмбеддера убирается вопросительная оболочка."""
    prefix = re.compile(
        r"^(?:сколько|какие|какой|какая|какое|каких|кто|кого|что|где|когда|как|"
        r"есть\s+ли|у\s+каких|у\s+кого|перечисли|назови|найди|подбери|приведи)\b[\s,.:;−–—-]*",
        re.IGNORECASE,
    )
    text = (query or "").strip()
    for _ in range(3):
        nxt = prefix.sub("", text).strip()
        if nxt == text:
            break
        text = nxt
    return text.strip(" ?!.…") or (query or "").strip()


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    rank: int
    score: float
    category: str


class Retriever:
    def __init__(self, store):
        self.store = store
        self.chunks = store.chunks
        self.bm25 = BM25(chunk.shown for chunk in self.chunks)
        self.embeddings = np.ascontiguousarray(store.embeddings.astype("float32"))
        self._faiss = None

    def _index(self):
        if self._faiss is None:
            import faiss

            index = faiss.IndexFlatL2(self.embeddings.shape[1])
            index.add(self.embeddings)
            self._faiss = index
        return self._faiss

    def _hits(self, order, scores):
        hits = []
        for rank, position in enumerate(order, start=1):
            chunk = self.chunks[int(position)]
            hits.append(Hit(
                chunk.chunk_id, chunk.doc_id, chunk.shown, rank,
                float(scores[int(position)]), chunk.category,
            ))
        return hits

    def _top(self, scores, k, descending):
        if k <= 0 or not self.chunks:
            return []
        k = min(k, len(self.chunks))
        if descending:
            order = np.argsort(-scores, kind="mergesort")[:k]
        else:
            order = np.argsort(scores, kind="mergesort")[:k]
        return self._hits(order, scores)

    def dense_candidates(self, query, n):
        vector = _embed_query(search_text(query))
        distances, positions = self._index().search(vector, min(n, len(self.chunks)))
        scores = np.full(len(self.chunks), np.inf, dtype=np.float64)
        order = []
        for distance, position in zip(distances[0], positions[0], strict=True):
            if position < 0:
                continue
            scores[int(position)] = float(distance)
            order.append(int(position))
        return order, scores

    def bm25_candidates(self, query, n):
        scores = self.bm25.scores(query)
        order = [int(i) for i in np.argsort(-scores, kind="mergesort") if scores[i] > 0][:n]
        return order, scores

    def retrieve(self, query, method, k, n=N_CANDIDATES):
        """Единая выдача: id фрагмента, текст, позиция с 1 и оценка метода."""
        method = method.lower()
        if method == "bm25":
            order, scores = self.bm25_candidates(query, max(k, n))
            return self._hits(order[:k], scores)
        if method == "dense":
            order, scores = self.dense_candidates(query, max(k, n))
            return self._hits(order[:k], scores)
        if method != "hybrid":
            raise ValueError(f"Неизвестный метод поиска: {method}")
        lexical, _ = self.bm25_candidates(query, n)
        dense, _ = self.dense_candidates(query, n)
        fused = rrf_scores((
            [self.chunks[i].chunk_id for i in lexical],
            [self.chunks[i].chunk_id for i in dense],
        ))
        ranked = sorted(fused, key=lambda chunk_id: (-fused[chunk_id], chunk_id))[:k]
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        return [
            Hit(chunk_id, by_id[chunk_id].doc_id, by_id[chunk_id].shown, rank, fused[chunk_id], by_id[chunk_id].category)
            for rank, chunk_id in enumerate(ranked, start=1)
        ]


def timed_retrieve(retriever, query, method, k):
    start = perf_counter()
    hits = retriever.retrieve(query, method, k)
    return hits, perf_counter() - start
