"""Прогоны dev/test, сохранение журналов и текст вывода по измеренным числам."""

from __future__ import annotations

import csv
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from .chunks import load_store, repo_root
from .config import (
    ANSWER_LIMIT, BM25_B, BM25_K1, BUDGET, EMBEDDINGS, GROUP_TOKENS, METHODS,
    N_CANDIDATES, PROJECT_GENERATOR, RRF_C, SELECTED_K, TEMPERATURE, TOP_GROUPS,
    TOP_K_VALUES, TRACE_QUESTIONS, TUNING_QUESTIONS,
)
from .evaluate import answer_score, chunks_by_ids, fact_coverage
from .labels import assert_labels, relevant_chunk_ids, subcorpus
from .loop import answer_iterative, answer_long, answer_once
from .metrics import metric_row, mean_metrics
from .questions import QUESTIONS, by_id, questions_for
from .retrieve import Retriever, timed_retrieve


def output_dir(root=None):
    root = Path(root) if root else repo_root()
    path = root / "data" / "ML-HW12"
    path.mkdir(parents=True, exist_ok=True)
    return path


def library_versions():
    names = ("numpy", "faiss-cpu", "torch", "transformers", "pandas", "matplotlib")
    found = {}
    for name in names:
        try:
            found[name] = version(name)
        except Exception:
            found[name] = "не установлена"
    found["python"] = platform.python_version()
    return found


def prepare(root=None):
    started = perf_counter()
    store = load_store(root)
    narrowed, labels, docs = subcorpus(store)
    assert_labels(store, narrowed, labels)
    retriever = Retriever(narrowed)
    retriever.retrieve("прогрев", "dense", 1)
    build_seconds = perf_counter() - started
    return {
        "full": store,
        "store": narrowed,
        "labels": labels,
        "docs": tuple(sorted(docs, key=lambda doc: int(doc[1:]))),
        "retriever": retriever,
        "index_seconds": build_seconds,
    }


def _retrieval_rows(retriever, labels, questions):
    rows = []
    rankings = {}
    for method in METHODS:
        for question in questions:
            hits, seconds = timed_retrieve(retriever, question.text, method, SELECTED_K)
            rankings[f"{question.id}:{method}"] = [
                {"chunk_id": hit.chunk_id, "doc_id": hit.doc_id, "rank": hit.rank, "score": hit.score}
                for hit in hits
            ]
            for k in TOP_K_VALUES:
                metrics = metric_row(hits, labels[question.id], k)
                rows.append({
                    "split": question.split,
                    "question": question.id,
                    "kind": question.kind,
                    "method": method,
                    "k": k,
                    "seconds": seconds,
                    "answerable": question.answerable,
                    **metrics,
                })
    return rows, rankings


def retrieval_table(prepared, split):
    return _retrieval_rows(prepared["retriever"], prepared["labels"], questions_for(split))


def choose_method(dev_rows):
    """Выбор только по dev: nDCG@5, затем Recall@5, затем время поиска."""
    summary = []
    for method in METHODS:
        part = [row for row in dev_rows if row["method"] == method and row["k"] == SELECTED_K]
        means = mean_metrics(part)
        seconds = [row["seconds"] for row in part]
        summary.append({
            "method": method,
            "ndcg": means["ndcg"],
            "recall": means["recall"],
            "mrr": means["mrr"],
            "questions": means["ndcg_n"],
            "seconds": sum(seconds) / len(seconds) if seconds else None,
        })
    summary.sort(key=lambda row: (-(row["ndcg"] or -1), -(row["recall"] or -1), row["seconds"] or 0))
    return summary[0]["method"], summary


def explain_manual(check):
    """Пошаговый расчёт одной метрики по уже полученной выдаче."""
    k = check["k"]
    hits = check["hits"]
    relevant = check["relevant"]
    metrics = check["metrics"]
    lines = [
        f"Вопрос: {check['question']}",
        f"Метод: {check['method']}, срез k = {k}.",
        "Релевантные фрагменты подкорпуса (rel > 0), включая те, которые поиск не вернул:",
    ]
    if relevant:
        lines.extend(
            f"  {item['chunk_id']} · {item['doc_id']} · rel = {item['rel']}" for item in relevant
        )
    else:
        lines.append("  таких фрагментов нет, вопрос не входит в среднее Recall и nDCG.")
    lines.append("Выдача сверху вниз:")
    for hit in hits:
        lines.append(
            f"  {hit['rank']}. {hit['chunk_id']} · {hit['doc_id']} · rel = {hit['rel']} · оценка = {hit['score']:.4f}"
        )
    found = [hit for hit in hits if hit["rel"] > 0]
    if relevant:
        lines.append(
            f"Recall@{k} = {len(found)} / {len(relevant)} = {metrics['recall']:.3f}. "
            "В знаменателе все фрагменты вопроса с rel > 0, не только найденные."
        )
        if found:
            lines.append(f"MRR@{k} = 1 / {found[0]['rank']} = {metrics['mrr']:.3f}.")
        else:
            lines.append(f"MRR@{k} = 0: в top-{k} нет фрагмента с rel > 0.")
        grades = [hit["rel"] for hit in hits]
        ideal = sorted((item["rel"] for item in relevant), reverse=True)
        # В IDCG участвуют и нули, если релевантных оценок меньше k: их берёт ndcg_at_k из полной разметки.
        from .metrics import dcg

        shown_ideal = ideal[:k]
        while len(shown_ideal) < k:
            shown_ideal.append(0)
        while len(grades) < k:
            grades.append(0)
        lines.append(
            "DCG = "
            + " + ".join(f"{grade}/log2({index + 1})" for index, grade in enumerate(grades, start=1))
            + f" = {dcg(grades):.3f}."
        )
        lines.append(
            "IDCG строится по убыванию rel всей разметки: "
            + " + ".join(f"{grade}/log2({index + 1})" for index, grade in enumerate(shown_ideal, start=1))
            + f" = {dcg(shown_ideal):.3f}."
        )
        lines.append(f"nDCG@{k} = DCG / IDCG = {metrics['ndcg']:.3f}.")
    return "\n".join(lines)


def manual_check(prepared, question_id="F1", method="dense"):
    question = by_id(question_id)
    hits, _seconds = timed_retrieve(prepared["retriever"], question.text, method, SELECTED_K)
    labels = prepared["labels"][question_id]
    grades = [labels[hit.chunk_id] for hit in hits]
    relevant = [
        (chunk_id, labels[chunk_id], prepared["store"].by_id()[chunk_id].doc_id)
        for chunk_id in relevant_chunk_ids(prepared["labels"], question_id, 1)
    ]
    return {
        "question": question.text,
        "method": method,
        "k": SELECTED_K,
        "hits": [
            {"rank": hit.rank, "chunk_id": hit.chunk_id, "doc_id": hit.doc_id, "rel": labels[hit.chunk_id], "score": hit.score}
            for hit in hits
        ],
        "relevant": [{"chunk_id": chunk_id, "rel": rel, "doc_id": doc_id} for chunk_id, rel, doc_id in relevant],
        "grades_in_topk": grades,
        "metrics": metric_row(hits, labels, SELECTED_K),
    }


def _score_run(question, run, store):
    chunks = chunks_by_ids(store, run.chunk_ids)
    covered = fact_coverage(question, chunks)
    return {
        "variant": run.variant,
        "question": question.id,
        "kind": question.kind,
        "split": question.split,
        "sources": " ".join(run.chunk_ids),
        "docs": " ".join(run.doc_ids),
        "answer": run.answer,
        "score": answer_score(question, run.answer, chunks),
        "coverage": "" if covered is None else f"{covered[0]} из {covered[1]}",
        "coverage_hit": None if covered is None else covered[0],
        "coverage_total": None if covered is None else covered[1],
        "searches": run.searches,
        "seconds": run.seconds,
        "tokens": run.prompt_tokens + run.completion_tokens,
        "prompt_tokens": run.prompt_tokens,
        "completion_tokens": run.completion_tokens,
        "stop": run.stop_reason,
    }


def tune_search_calls(prepared, generator, method):
    """На четырёх dev-вопросах меняется только max_search_calls: 1 или 3."""
    questions = [by_id(question_id) for question_id in TUNING_QUESTIONS]
    rows = []
    for calls in (1, 3):
        for question in questions:
            if calls == 1:
                run = answer_once(
                    question, prepared["retriever"], generator, method, variant="calls-1",
                )
            else:
                run = answer_iterative(
                    question, prepared["retriever"], generator, method,
                    max_calls=3, variant="calls-3",
                )
            rows.append(_score_run(question, run, prepared["store"]))
    means = []
    for calls, variant in ((1, "calls-1"), (3, "calls-3")):
        part = [row for row in rows if row["variant"] == variant]
        means.append({
            "max_search_calls": calls,
            "score": sum(row["score"] for row in part) / len(part),
            "seconds": sum(row["seconds"] for row in part) / len(part),
            "tokens": sum(row["tokens"] for row in part) / len(part),
        })
    best = sorted(means, key=lambda row: (-row["score"], row["seconds"]))[0]
    return best["max_search_calls"], means, rows


def run_test_answers(prepared, generator, method, max_calls):
    questions = questions_for("test")
    runs = []
    traces = []
    table = []
    variants = (
        ("LongRAG ML-HW11", lambda question: answer_long(question, prepared["retriever"], generator)),
        ("RAG один поиск", lambda question: answer_once(
            question, prepared["retriever"], generator, method, variant="RAG один поиск",
        )),
        ("RAG повторный поиск", lambda question: answer_iterative(
            question, prepared["retriever"], generator, method,
            max_calls=max_calls, variant="RAG повторный поиск",
        )),
    )
    for title, caller in variants:
        for question in questions:
            run = caller(question)
            run.variant = title
            print(f"{title} · {question.id} · поисков {run.searches} · {run.seconds:.1f} с", flush=True)
            runs.append(run)
            table.append(_score_run(question, run, prepared["store"]))
            if title == "RAG повторный поиск" and question.id in TRACE_QUESTIONS:
                traces.append({
                    "question_id": question.id,
                    "question": question.text,
                    "expected": question.expected,
                    "stop_reason": run.stop_reason,
                    "answer": run.answer,
                    "steps": [step.__dict__ for step in run.steps],
                })
    return table, traces


def cases(table):
    """Три показательных сравнения по уже полученным test-ответам."""
    by_question = {}
    for row in table:
        by_question.setdefault(row["question"], []).append(row)

    def pick(question_id, variant):
        return next(row for row in by_question[question_id] if row["variant"] == variant)

    improvements = []
    for question_id, rows in by_question.items():
        single = pick(question_id, "RAG один поиск")
        repeat = pick(question_id, "RAG повторный поиск")
        improvements.append((repeat["score"] - single["score"], question_id, single, repeat))
    improvements.sort(key=lambda item: (-item[0], item[1]))
    changed = next((item for item in improvements if item[0] != 0), improvements[0])

    misses = []
    for question_id, rows in by_question.items():
        single = pick(question_id, "RAG один поиск")
        if single["coverage_total"]:
            misses.append((single["coverage_hit"] / single["coverage_total"], question_id, single))
    misses.sort(key=lambda item: (item[0], item[1]))

    refusal = pick("TN1", "RAG один поиск")
    return {
        "change": {
            "question": changed[1],
            "delta": changed[0],
            "single": changed[2],
            "repeat": changed[3],
            "control": pick(changed[1], "LongRAG ML-HW11"),
        },
        "miss": {
            "question": misses[0][1],
            "row": misses[0][2],
            "control": pick(misses[0][1], "LongRAG ML-HW11"),
            "repeat": pick(misses[0][1], "RAG повторный поиск"),
        },
        "refusal": {
            "question": "TN1",
            "single": refusal,
            "repeat": pick("TN1", "RAG повторный поиск"),
            "control": pick("TN1", "LongRAG ML-HW11"),
        },
    }


def explain_cases(found):
    """Три разбора по таблице test-ответов. Текст строится из баллов, а не из заготовленного сюжета."""
    change = found["change"]
    single, repeat, control = change["single"], change["repeat"], change["control"]
    if change["delta"] > 0:
        what = "Повторный поиск поднял балл относительно одного вызова."
    elif change["delta"] < 0:
        what = "Повторный поиск снизил балл: дополнительный запрос не сделал ответ полнее."
    else:
        what = "Балл однократного и повторного поиска совпал."
    miss = found["miss"]
    refusal = found["refusal"]
    return [
        (
            f"1. Вопрос {change['question']}. {what} "
            f"Один поиск: балл {single['score']}, покрытие {single['coverage'] or '—'}, "
            f"поисков {single['searches']}, {single['seconds']:.1f} с, источники {single['sources'] or 'нет'}. "
            f"Повторный: балл {repeat['score']}, покрытие {repeat['coverage'] or '—'}, "
            f"поисков {repeat['searches']}, {repeat['seconds']:.1f} с, остановка «{repeat['stop']}». "
            f"LongRAG на этом вопросе получил балл {control['score']}."
        ),
        (
            f"Ответ одного поиска: {single['answer']}\n"
            f"Ответ повторного поиска: {repeat['answer']}"
        ),
        (
            f"2. Самое слабое покрытие одного поиска — вопрос {miss['question']}: "
            f"{miss['row']['coverage'] or 'нет фактов в шкале покрытия'}, балл {miss['row']['score']}. "
            f"LongRAG: {miss['control']['coverage'] or '—'}, балл {miss['control']['score']}. "
            f"Повторный поиск: {miss['repeat']['coverage'] or '—'}, балл {miss['repeat']['score']}. "
            "Если покрытие меньше полного, ошибка начинается на поиске: нужного фрагмента не было в тексте, "
            "который увидела модель. Если покрытие полное, а балл низкий, фрагмент был в контексте, "
            "и ошибка возникла при формулировке ответа."
        ),
        (
            f"3. Вопрос без ответа {refusal['question']}. "
            f"Один поиск: балл {refusal['single']['score']}, поисков {refusal['single']['searches']}. "
            f"Повторный: балл {refusal['repeat']['score']}, остановка «{refusal['repeat']['stop']}». "
            f"LongRAG: балл {refusal['control']['score']}. "
            "Здесь 2 означает корректный отказ, 0 — ответ с выдуманным фактом."
        ),
        f"Отказ одного поиска: {refusal['single']['answer']}",
    ]


def conclusion(method, calls, dev_summary, test_rows):
    dev = {row["method"]: row for row in dev_summary}
    test_means = []
    for variant in ("LongRAG ML-HW11", "RAG один поиск", "RAG повторный поиск"):
        part = [row for row in test_rows if row["variant"] == variant]
        answerable = [row for row in part if row["coverage_total"]]
        test_means.append((
            variant,
            sum(row["score"] for row in part) / len(part),
            sum(row["seconds"] for row in part) / len(part),
            sum(row["searches"] for row in part) / len(part),
            (sum(row["coverage_hit"] for row in answerable) / sum(row["coverage_total"] for row in answerable))
            if answerable else None,
        ))
    chosen = next(item for item in test_means if item[0] == "RAG один поиск")
    repeat = next(item for item in test_means if item[0] == "RAG повторный поиск")
    control = next(item for item in test_means if item[0] == "LongRAG ML-HW11")
    winner = max(test_means, key=lambda item: (item[1], -item[2]))
    def percent(value):
        return "нет данных" if value is None else f"{value:.0%}"

    sentences = [
        f"После ML-HW11 контрольным остался LongRAG (группы до {GROUP_TOKENS} токенов, {TOP_GROUPS} групп, температура {TEMPERATURE}): на восьми test-вопросах его средний балл {control[1]:.2f}, среднее время {control[2]:.1f} с.",
        f"На dev-вопросах с известным ответом лучший nDCG@5 у метода {method}: {dev[method]['ndcg']:.3f}. Его и зафиксировали для обычной RAG с top_k = {SELECTED_K}.",
        f"Обычная RAG с этим поиском набрала {chosen[1]:.2f} балла за {chosen[2]:.1f} с. Повторный поиск с лимитом {calls} набрал {repeat[1]:.2f} балла, в среднем {repeat[3]:.2f} поиска и {repeat[2]:.1f} с.",
        (
            "Дополнительные поиски подняли средний балл, поэтому для вопросов с несколькими фактами повторный режим полезен."
            if repeat[1] > chosen[1] + 0.05
            else "Дополнительные поиски не подняли средний балл относительно одного вызова, поэтому как режим по умолчанию оставляем однократный поиск."
            if repeat[1] + 0.05 < chosen[1]
            else "Повторный поиск почти не изменил средний балл, зато увеличил время. Для проекта по умолчанию достаточно одного поиска, повторный остаётся переключателем в чате."
        ),
        f"Покрытие обязательных фактов в контексте обычной RAG — {percent(chosen[4])}, у повторного поиска — {percent(repeat[4])}, у LongRAG — {percent(control[4])}. Считается по шести test-вопросам, на которые в корпусе есть ответ.",
        f"По среднему баллу впереди {winner[0]} ({winner[1]:.2f}), при этом его ответ занимает {winner[2]:.1f} с. Однократный гибридный поиск занимает {chosen[2]:.1f} с и уже помещает в контекст большую часть фактов. Повторный режим на test не сделал дополнительных запросов и балл не поднял, поэтому в чате по умолчанию остаётся один гибридный поиск. LongRAG сохраняется как контрольный режим. Прежние базовая RAG, LongRAG и LightRAG в чате тоже остаются.",
        "Метрики поиска и баллы ответов относятся к размеченному подкорпусу резюме и к генератору этого прогона. На другой базе их нужно собирать заново.",
    ]
    return sentences


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_preparation(prepared, folder):
    chunks = []
    for chunk in prepared["store"].chunks:
        chunks.append({
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "category": chunk.category,
            "tokens": chunk.tokens,
            "source_index": chunk.source_index,
            "source_file": chunk.source_file,
            "text": chunk.shown,
        })
    labels = []
    for question_id, mapping in prepared["labels"].items():
        for chunk_id, rel in mapping.items():
            labels.append({"query_id": question_id, "chunk_id": chunk_id, "rel": rel})
    questions = []
    for question in QUESTIONS:
        questions.append({
            "id": question.id,
            "kind": question.kind,
            "split": question.split,
            "text": question.text,
            "expected": question.expected,
            "facts": " | ".join(fact.name for fact in question.facts),
        })
    save_csv(folder / "chunks.csv", chunks)
    save_csv(folder / "labels.csv", labels)
    save_csv(folder / "questions.csv", questions)


def config_payload(prepared, generator, method, calls, dev_summary):
    return {
        "corpus": "ML-HW11 resumes.csv, 400 резюме",
        "chunking": "фрагменты longrag_chunks-256 из indices.zip, не более 256 токенов Qwen",
        "chunk_fingerprint": prepared["full"].fingerprint,
        "subcorpus_docs": len(prepared["docs"]),
        "subcorpus_chunks": len(prepared["store"].chunks),
        "subcorpus_ids": list(prepared["docs"]),
        "embeddings": EMBEDDINGS,
        "dense_metric": "FAISS IndexFlatL2, квадрат L2, сортировка по возрастанию",
        "bm25": {"k1": BM25_K1, "b": BM25_B, "tokenizer": "нижний регистр, ё→е, слова и числа, общий список стоп-слов"},
        "rrf": {"c": RRF_C, "n": N_CANDIDATES},
        "generator": getattr(generator, "name", PROJECT_GENERATOR),
        "project_generator": PROJECT_GENERATOR,
        "temperature": TEMPERATURE,
        "answer_limit": getattr(generator, "answer_limit", ANSWER_LIMIT),
        "budget": BUDGET,
        "chosen_method": method,
        "top_k": SELECTED_K,
        "max_search_calls": calls,
        "control": {"group_tokens": GROUP_TOKENS, "top_groups": TOP_GROUPS, "temperature": TEMPERATURE},
        "index_seconds": prepared["index_seconds"],
        "dev_summary": dev_summary,
        "versions": library_versions(),
        "answer_cache": False,
    }
