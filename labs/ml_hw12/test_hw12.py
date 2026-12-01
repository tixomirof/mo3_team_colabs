"""Проверки поиска, метрик, разметки и цикла без обращения к генератору."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from labs.ml_hw12.chunks import load_store
from labs.ml_hw12.config import RRF_C
from labs.ml_hw12.evaluate import answer_score
from labs.ml_hw12.experiment import choose_method, manual_check, prepare
from labs.ml_hw12.generate import Generation
from labs.ml_hw12.labels import assert_labels, subcorpus
from labs.ml_hw12.loop import answer_iterative, parse_decision
from labs.ml_hw12.metrics import dcg, mean_metrics, ndcg_at_k, recall_at_k
from labs.ml_hw12.questions import by_id
from labs.ml_hw12.retrieve import Hit, rrf_scores
from labs.ml_hw12.rl import exercise


class ToyHit:
    def __init__(self, chunk_id):
        self.chunk_id = chunk_id


def test_rrf_hand():
    scores = rrf_scores((["A", "B", "C"], ["B", "D", "A"]), c=60)
    assert math.isclose(scores["A"], 1 / 61 + 1 / 63)
    assert math.isclose(scores["B"], 1 / 62 + 1 / 61)
    assert math.isclose(scores["C"], 1 / 63)
    assert math.isclose(scores["D"], 1 / 62)
    assert "E" not in scores
    assert RRF_C == 60


def test_metrics_hand():
    labels = {"A": 2, "B": 1, "C": 2, "D": 0}
    ranking = [ToyHit("D"), ToyHit("A"), ToyHit("B")]
    assert math.isclose(recall_at_k(ranking, labels, 3), 2 / 3)
    gains = [0, 2, 1]
    ideal = [2, 2, 1]
    assert math.isclose(ndcg_at_k(ranking, labels, 3), dcg(gains) / dcg(ideal))
    empty = mean_metrics([{"recall": None, "mrr": None, "ndcg": None}, {"recall": 1, "mrr": 1, "ndcg": 1}])
    assert empty["recall_n"] == 1
    assert empty["recall"] == 1


def test_rl():
    result = exercise()
    mixed = result["grpo_mixed"]
    assert math.isclose(mixed["mean"], 0.5)
    assert mixed["sigma"] > 0
    assert mixed["advantages"][0] > 0 > mixed["advantages"][2]
    zeros = result["grpo_zeros"]
    assert zeros["sigma"] == 0
    assert all(abs(value) < 1e-6 for value in zeros["advantages"])
    assert math.isclose(result["ppo_success"]["advantage"], 0.7)
    assert math.isclose(result["ppo_failure"]["advantage"], -0.3)


def test_labels_cover_archive():
    store = load_store(ROOT)
    narrowed, labels, _docs = subcorpus(store)
    assert_labels(store, narrowed, labels)
    assert len(narrowed.chunks) < len(store.chunks)
    assert labels["N2"] and all(rel == 0 for rel in labels["N2"].values())
    assert any(rel == 2 for rel in labels["F1"].values())
    assert any(rel == 2 for rel in labels["TS1"].values())


def test_score_rules():
    question = by_id("F1")
    store = load_store(ROOT)
    chunk = next(chunk for chunk in store.chunks if chunk.doc_id == "R1")
    good = "Кандидат делает химическую завивку и окраску волос [R1]."
    assert answer_score(question, good, [chunk]) == 2
    partial = "В базе есть окраска волос, завивка не названа."
    assert answer_score(question, partial, [chunk]) == 1
    assert answer_score(question, "В резюме нет достаточных сведений для ответа.", [chunk]) == 0
    missing = by_id("TN2")
    assert answer_score(missing, "В резюме нет достаточных сведений для ответа.", []) == 2
    assert answer_score(missing, "Кандидат внедрял SAP S/4HANA [R12].", []) == 0


def test_decision_and_loop():
    parsed = parse_decision("ДЕЙСТВИЕ: искать\nНЕ_ХВАТАЕТ: роль\nЗАПРОС: роль в проекте\nОТВЕТ: -")
    assert parsed.action == "искать" and parsed.followup == "роль в проекте" and parsed.answer == ""
    assert parse_decision("Просто ответ [R1].").action == "ответить"

    class Scripted:
        name = "script"
        answer_limit = 32

        def __init__(self):
            self.left = [
                "ДЕЙСТВИЕ: искать\nНЕ_ХВАТАЕТ: сварку\nЗАПРОС: аргонно-дуговая сварка\nОТВЕТ: -",
                "ДЕЙСТВИЕ: ответить\nНЕ_ХВАТАЕТ: -\nЗАПРОС: -\nОТВЕТ: Декларации подаёт [R290], сварку делает [R169].",
            ]

        def complete(self, messages, *, temperature, limit=None, seed=42):
            return Generation(self.left.pop(0), 12, 8)

        def count(self, text):
            return max(1, len(text) // 20)

    class TinyRetriever:
        def __init__(self):
            self.calls = []

        def retrieve(self, query, method, k):
            self.calls.append(query)
            if len(self.calls) == 1:
                return [Hit("K0485", "R290", "таможенные декларации в программе Альта", 1, 1.0, "")]
            return [Hit("K0285", "R169", "дуговой сварки и аргонно-дуговой сварки", 1, 1.0, "")]

    retriever = TinyRetriever()
    run = answer_iterative(by_id("TM1"), retriever, Scripted(), "hybrid", max_calls=3)
    assert run.searches == 2
    assert run.stop_reason == "данных достаточно"
    assert run.chunk_ids == ["K0485", "K0285"]
    assert "R290" in run.answer and "R169" in run.answer


def test_dev_retrieval_chooses_without_test():
    prepared = prepare(ROOT)
    from labs.ml_hw12.experiment import retrieval_table

    dev_rows, _rankings = retrieval_table(prepared, "dev")
    method, summary = choose_method(dev_rows)
    assert method in {"bm25", "dense", "hybrid"}
    assert all(row["questions"] == 9 for row in summary)
    checked = manual_check(prepared, "F1", method)
    assert checked["metrics"]["recall"] is not None
    print("chosen", method)
    for row in summary:
        print(row["method"], round(row["ndcg"], 3), round(row["recall"], 3), round(row["seconds"], 4))


if __name__ == "__main__":
    test_rrf_hand()
    test_metrics_hand()
    test_rl()
    test_labels_cover_archive()
    test_score_rules()
    test_decision_and_loop()
    test_dev_retrieval_chooses_without_test()
    print("hw12 tests passed")
