"""Полный корпус резюме ML-HW11 (400 документов) и точный поиск кандидатов.

Почему переписан поиск
----------------------
Раньше `/aihr` искал только по 18 резюме 10-й лабы и чисто семантически
(MiniLM + FAISS), причём к запросу пользователя приклеивался текст вакансии
про 1С. Из-за этого:

* запрос «Python» или «аналитик» тонул в тексте вакансии и всегда возвращал
  одних и тех же «бухгалтеров» — косинусное сходство есть у любого текста;
* в корпусе 10-й лабы просто нет большинства профессий;
* поиск зависел от модулей ML-HW10 и скачивания модели с HuggingFace внутри
  Docker, и при сбое загрузки роутер падал с HTTP 500.

Теперь корпус — это весь набор ML-HW11 (`data/ML-HW11/resumes.csv`,
400 резюме, ID R1–R400, первые 18 совпадают с ML-HW10), а ранжирование —
BM25 по основам слов (лёгкий русский стеммер + префиксное совпадение
основ), с бонусом за точную фразу и за покрытие всех слов запроса.
Возвращаются только документы, где реально встретилось хотя бы одно слово
запроса; для каждого результата видно, какие слова совпали. Если совпадений
нет (например, «Python» — в корпусе нет IT-резюме), API честно возвращает
пустой список, а не «похожих» случайных кандидатов.

Эмбеддинги (`_embed`) оставлены только для базы знаний компании
(`knowledge.py`) и загружаются лениво.
"""

from __future__ import annotations

import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

MIN_RESUME_CHARS = 50
BM25_K1 = 1.5
BM25_B = 0.75

_STATE: dict = {}


# ---------------------------------------------------------------------------
# Пути
# ---------------------------------------------------------------------------

def repo_root() -> Path:
    env = os.getenv("HW15_REPO_DIR") or os.getenv("REPO_ROOT") or os.getenv("HW11_REPO_DIR")
    if env and (Path(env) / "labs").is_dir():
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "data" / "ML-HW11" / "resumes.csv").is_file():
            return p
    return here.parents[2]


def corpus_path() -> Path:
    env = os.getenv("HW15_RESUMES_CSV")
    if env:
        return Path(env)
    data_dir = os.getenv("HW11_DATA_DIR")
    if data_dir and (Path(data_dir) / "resumes.csv").is_file():
        return Path(data_dir) / "resumes.csv"
    return repo_root() / "data" / "ML-HW11" / "resumes.csv"


# ---------------------------------------------------------------------------
# Токенизация и стемминг
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"\.net\b|[a-zа-я0-9]+(?:\+\+|#)?", re.IGNORECASE)

_RU_ENDINGS = sorted(
    {
        # прилагательные / причастия
        "ими", "ыми", "его", "ого", "ему", "ому", "ее", "ие", "ые", "ое", "ей", "ий", "ый", "ой",
        "ем", "им", "ым", "ом", "их", "ых", "ую", "юю", "ая", "яя", "ою", "ею",
        "ующий", "ующая", "ующее", "ующие", "ующих", "ующим", "ующего", "ующей",
        "ившей", "ывшей", "вшись", "ивший", "ывший", "енный", "енная", "енное", "енные",
        "ащий", "ящий", "ющий",
        # глаголы
        "ла", "на", "ете", "йте", "ли", "ло", "но", "ет", "ют", "ны", "ть", "ешь", "нно",
        "ила", "ыла", "ена", "ейте", "уйте", "ите", "или", "ыли", "ил", "ыл", "ен",
        "ило", "ыло", "ено", "ят", "ует", "уют", "ит", "ыт", "ены", "ить", "ыть", "ишь",
        "ать", "ять", "ал", "ял", "ала", "яла", "али", "яли", "ает", "яет", "ают", "яют",
        # существительные
        "а", "ев", "ов", "ье", "е", "иями", "ями", "ами", "еи", "ии", "и", "ией",
        "иям", "ям", "ием", "ам", "о", "у", "ах", "иях", "ях", "ы", "ь", "ию", "ью", "ю",
        "ия", "ья", "я", "ей", "ой", "ий", "й",
        "ость", "ости", "остью", "остей", "ов", "ование", "ования", "ованием",
        "ение", "ения", "ением", "ений", "ениям", "ениях",
    },
    key=len,
    reverse=True,
)
_REFLEXIVE = ("ся", "сь")
_EN_ENDINGS = ("ings", "ing", "ers", "er", "ies", "es", "ed", "s")


def normalize_text(text: str) -> str:
    t = (text or "").lower().replace("ё", "е")
    # 1C/1С, C#/С#, C++/С++ — латиница и кириллица в резюме перемешаны
    t = re.sub(r"\b1\s*[cс]\b", " 1с ", t)
    t = re.sub(r"(?<![a-zа-я0-9])[сc]\s*#", " c# ", t)
    t = re.sub(r"(?<![a-zа-я0-9])[сc]\s*\+\+", " c++ ", t)
    t = re.sub(r"(?<![a-zа-я0-9])(?:asp\s*)?\.\s*net\b|\bdotnet\b", " .net ", t)
    return t


def stem(token: str) -> str:
    tok = token.lower().replace("ё", "е")
    if not tok or any(ch.isdigit() for ch in tok) or tok in {"c#", "c++", ".net"}:
        return tok
    if re.fullmatch(r"[a-z]+", tok):
        for end in _EN_ENDINGS:
            if tok.endswith(end) and len(tok) - len(end) >= 3:
                return tok[: -len(end)]
        return tok
    for refl in _REFLEXIVE:
        if tok.endswith(refl) and len(tok) - 2 >= 4:
            tok = tok[:-2]
            break
    for end in _RU_ENDINGS:
        if tok.endswith(end) and len(tok) - len(end) >= 3:
            tok = tok[: -len(end)]
            break
    if tok.endswith("ь") and len(tok) > 4:
        tok = tok[:-1]
    return tok


_STOP = {
    "и", "в", "во", "на", "с", "со", "по", "за", "из", "к", "ко", "от", "до", "для", "при", "о", "об",
    "а", "но", "не", "или", "что", "как", "the", "and", "of", "to", "in", "a", "an",
}


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(normalize_text(text)) if t not in _STOP]


def stems(text: str) -> list[str]:
    return [stem(t) for t in tokens(text)]


# ---------------------------------------------------------------------------
# Загрузка корпуса и индекс BM25
# ---------------------------------------------------------------------------

def load_corpus(force: bool = False) -> dict:
    """Загружает все 400 резюме ML-HW11 и строит индекс BM25 по основам слов."""
    if _STATE.get("ready") and not force:
        return _STATE

    import pandas as pd

    path = corpus_path()
    if not path.is_file():
        raise FileNotFoundError(f"Не найден корпус резюме ML-HW11: {path}")
    frame = pd.read_csv(path)
    candidates = []
    doc_tf: list[Counter] = []
    doc_len: list[int] = []
    df: Counter = Counter()
    cat_stems: list[set] = []
    for _, row in frame.iterrows():
        cid = int(row["candidate_id"])
        text = str(row["text"]).replace("\r\n", "\n").replace("\r", "\n").strip()
        text = re.sub(r"\n{3,}", "\n\n", text)
        category = str(row["class"])
        item = {
            "candidate_id": cid,
            "rid": f"R{cid}",
            "source_index": int(row["index"]) if "index" in row else None,
            "category": category,
            "text": text,
            "chars": len(text),
            "document": f"Кандидат №{cid} (R{cid})\nКатегория: {category}\n{text}",
            "valid": len(text) >= MIN_RESUME_CHARS,
        }
        candidates.append(item)
        tf = Counter(stems(text))
        doc_tf.append(tf)
        doc_len.append(sum(tf.values()) or 1)
        df.update(tf.keys())
        cat_stems.append(set(stems(category)))

    vocab = sorted(set(df) | set().union(*cat_stems))
    _STATE.update(
        ready=True,
        path=str(path),
        candidates=candidates,
        by_id={c["candidate_id"]: c for c in candidates},
        doc_tf=doc_tf,
        doc_len=doc_len,
        avgdl=float(np.mean(doc_len)) if doc_len else 1.0,
        df=df,
        vocab=vocab,
        cat_stems=cat_stems,
        norm_texts=[normalize_text(c["text"]) for c in candidates],
        categories=sorted({c["category"] for c in candidates}),
    )
    return _STATE


def corpus_stats() -> dict:
    pack = load_corpus()
    counts = Counter(c["category"] for c in pack["candidates"])
    return {
        "source": "ML-HW11 data/ML-HW11/resumes.csv",
        "path": pack["path"],
        "total": len(pack["candidates"]),
        "valid": sum(1 for c in pack["candidates"] if c["valid"]),
        "categories": dict(sorted(counts.items())),
        "vocabulary": len(pack["vocab"]),
    }


def get_candidate(candidate_id: int) -> dict:
    pack = load_corpus()
    item = pack["by_id"].get(int(candidate_id))
    if item is None:
        raise KeyError(f"Кандидат №{candidate_id} не найден в корпусе ML-HW11 ({len(pack['candidates'])} резюме)")
    return dict(item)


def _expand(q_stem: str, pack: dict) -> list[tuple[str, float]]:
    """Основа запроса -> основы словаря: точное совпадение (вес 1.0) и префикс (0.6)."""
    df = pack["df"]
    out: list[tuple[str, float]] = []
    if q_stem in df:
        out.append((q_stem, 1.0))
    special = any(ch in q_stem for ch in "#+.") or any(ch.isdigit() for ch in q_stem)
    if special or len(q_stem) < 5:
        return out
    if len(q_stem) < 7:
        # короткие основы: допускаем не больше 2 лишних букв («логист» → «логистик»),
        # иначе «прораб» ловил бы «проработку»
        for term in pack["vocab"]:
            if term != q_stem and term.startswith(q_stem) and len(term) - len(q_stem) <= 2:
                out.append((term, 0.6))
        return out
    prefix = q_stem[: max(6, len(q_stem) - 2)]
    for term in pack["vocab"]:
        if term != q_stem and term.startswith(prefix):
            out.append((term, 0.6))
    return out


def _snippet(text: str, terms: list[str], limit: int = 260) -> str:
    flat = " ".join(text.split())
    low = normalize_text(flat)
    pos = -1
    for t in terms:
        pos = low.find(t)
        if pos >= 0:
            break
    if pos < 0 or len(flat) <= limit:
        return flat if len(flat) <= limit else flat[: limit - 1] + "…"
    start = max(0, pos - limit // 3)
    piece = flat[start : start + limit]
    return ("…" if start > 0 else "") + piece + ("…" if start + limit < len(flat) else "")


def vacancy_query(vacancy: dict | None) -> str:
    if not vacancy:
        return ""
    parts = [vacancy.get("title") or "", " ".join(vacancy.get("keywords") or [])]
    if not vacancy.get("keywords"):
        parts.append(" ".join(vacancy.get("requirements") or []))
    return " ".join(p for p in parts if p)


def search(query: str, top_k: int = 10, category: str | None = None, vacancy: dict | None = None) -> dict:
    """BM25 по основам слов. Возвращает {"results", "total_corpus", "total_matches", ...}.

    Если запрос пуст, ищем по ключевым словам вакансии (подбор под вакансию).
    Текст вакансии к непустому запросу НЕ подмешивается — это и было причиной
    нерелевантной выдачи в старой версии.
    """
    pack = load_corpus()
    raw_query = (query or "").strip()
    used_query = raw_query or vacancy_query(vacancy)
    q_tokens = list(dict.fromkeys(tokens(used_query)))
    q_stems = list(dict.fromkeys(stem(t) for t in q_tokens))
    n_docs = len(pack["candidates"])
    base = {
        "query": raw_query,
        "used_query": used_query,
        "query_stems": q_stems,
        "total_corpus": n_docs,
        "category": category or None,
    }
    if not q_stems:
        pool = [c for c in pack["candidates"] if not category or c["category"] == category]
        res = []
        for c in pool[: max(int(top_k), 1)]:
            item = dict(c)
            item.update(score=0.0, matched_terms=[], coverage=0.0, snippet=_snippet(c["text"], []))
            res.append(item)
        return {**base, "total_matches": len(pool), "results": res, "note": "Пустой запрос: показаны первые резюме корпуса."}

    expansions = {q: _expand(q, pack) for q in q_stems}
    idfs = {}
    for q, exp in expansions.items():
        docs_with = sum(1 for tfd in pack["doc_tf"] if any(t in tfd for t, _ in exp)) or 1
        idfs[q] = math.log(1 + (n_docs - docs_with + 0.5) / (docs_with + 0.5))
    avgdl = pack["avgdl"]
    phrase = normalize_text(raw_query) if len(q_tokens) > 1 else ""
    scored = []
    for i, cand in enumerate(pack["candidates"]):
        if category and cand["category"] != category:
            continue
        tf_doc = pack["doc_tf"][i]
        dl = pack["doc_len"][i]
        score = 0.0
        matched: list[str] = []
        covered = 0
        for q in q_stems:
            exp = expansions[q]
            tf = sum(w * tf_doc.get(t, 0) for t, w in exp)
            in_cat = q in pack["cat_stems"][i] or any(t in pack["cat_stems"][i] for t, _ in exp)
            if tf <= 0 and not in_cat:
                continue
            covered += 1
            idf = idfs[q]
            if tf > 0:
                score += idf * (tf * (BM25_K1 + 1)) / (tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avgdl))
                hit_words = sorted({t for t, _ in exp if tf_doc.get(t, 0)})
                matched.extend(hit_words)
            if in_cat:
                score += 0.35 * idf
                matched.append(f"категория:{cand['category']}")
        if covered == 0:
            continue
        coverage = covered / len(q_stems)
        if any(tf_doc.get(q, 0) for q in q_stems):
            score *= 1.3  # точное совпадение основы важнее префиксного
        if phrase and phrase in pack["norm_texts"][i]:
            score *= 1.5
        score *= 0.5 + 0.5 * coverage
        scored.append((coverage, score, cand, matched))

    scored.sort(key=lambda x: (-x[0], -x[1], x[2]["candidate_id"]))
    results = []
    for coverage, score, cand, matched in scored[: max(int(top_k), 1)]:
        item = dict(cand)
        words = list(dict.fromkeys(m for m in matched))
        item.update(
            score=round(float(score), 4),
            coverage=round(float(coverage), 3),
            matched_terms=words,
            snippet=_snippet(cand["text"], [w for w in q_tokens] + [w for w in words if not w.startswith("категория:")]),
        )
        results.append(item)
    note = ""
    if not scored:
        note = (
            f"В корпусе ML-HW11 ({n_docs} резюме) нет резюме со словами запроса «{raw_query or used_query}». "
            "Корпус содержит 6 сфер: медицина, образование, строительство, торговля, транспорт, финансы."
        )
    return {**base, "total_matches": len(scored), "results": results, "note": note}


def search_candidates(query: str, top_k: int = 5, vacancy: dict | None = None, category: str | None = None) -> list[dict]:
    """Совместимый интерфейс для ноутбука и графа: список кандидатов."""
    return search(query, top_k=top_k, category=category, vacancy=vacancy)["results"]


def preview(item: dict, limit: int = 280) -> str:
    text = " ".join((item.get("text") or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Эмбеддинги — только для базы знаний компании (knowledge.py)
# ---------------------------------------------------------------------------

def _ensure_hw10_path() -> Path:
    hw10 = repo_root() / "labs" / "ML-HW10"
    if str(hw10) not in sys.path:
        sys.path.insert(0, str(hw10))
    return hw10


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return (vectors / norms).astype("float32")


def _embed(texts: list[str]) -> np.ndarray:
    _ensure_hw10_path()
    from rag_system import embed_texts

    return embed_texts(texts, batch_size=16)
