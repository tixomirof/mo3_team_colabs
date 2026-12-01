"""Полная разметка подкорпуса: каждый фрагмент получает rel 0, 1 или 2.

rel = 2, если фрагмент прямо подтверждает обязательный факт.
rel = 1, если есть только частичная фраза и прямого факта нет.
rel = 0, если нужных сведений нет.
Вопросы без ответа остаются с пустым набором rel > 0.
Эталоны живут только здесь и не попадают в текст запроса к модели.
"""

from __future__ import annotations

from .chunks import normalize, subset
from .config import DISTRACTORS
from .questions import QUESTIONS


def fact_supported(fact, text):
    folded = normalize(text)
    return any(all(normalize(part) in folded for part in option) for option in fact.options)


def relevance(question, text):
    if any(fact_supported(fact, text) for fact in question.facts):
        return 2
    folded = normalize(text)
    if any(normalize(phrase) in folded for phrase in question.partial_phrases):
        return 1
    return 0


def label_matrix(store, questions=QUESTIONS):
    """query_id → chunk_id → rel по каждому фрагменту переданного набора."""
    matrix = {}
    for question in questions:
        matrix[question.id] = {
            chunk.chunk_id: relevance(question, chunk.text) for chunk in store.chunks
        }
    return matrix


def relevant_chunk_ids(matrix, question_id, minimum=1):
    return tuple(
        chunk_id for chunk_id, rel in matrix[question_id].items() if rel >= minimum
    )


def subcorpus(store, questions=QUESTIONS):
    """Подкорпус = все резюме с rel > 0 хотя бы у одного вопроса и фиксированные отвлекающие.

    Разметка строится по полному архиву фрагментов, поэтому резюме с прямым
    или частичным свидетельством не выпадает из оценки.
    """
    full = label_matrix(store, questions)
    docs = set(DISTRACTORS)
    for question in questions:
        for chunk in store.chunks:
            if full[question.id][chunk.chunk_id] > 0:
                docs.add(chunk.doc_id)
    narrowed = subset(store, docs)
    labels = label_matrix(narrowed, questions)
    return narrowed, labels, docs


def assert_labels(store, narrowed, labels, questions=QUESTIONS):
    """Проверка, что фразы фактов не остались за пределами подкорпуса и rel согласован."""
    full = label_matrix(store, questions)
    known = {chunk.chunk_id for chunk in narrowed.chunks}
    for question in questions:
        for chunk in store.chunks:
            rel = full[question.id][chunk.chunk_id]
            if rel > 0 and chunk.chunk_id not in known:
                raise AssertionError(f"{question.id}: {chunk.chunk_id} {chunk.doc_id} rel={rel} вне подкорпуса")
            if chunk.chunk_id in known and labels[question.id][chunk.chunk_id] != rel:
                raise AssertionError(f"{question.id}: {chunk.chunk_id} разметка разошлась")
        positives = [rel for rel in labels[question.id].values() if rel > 0]
        if question.answerable and 2 not in positives:
            raise AssertionError(f"{question.id}: нет фрагмента с прямым подтверждением")
        if not question.answerable and positives:
            raise AssertionError(f"{question.id}: у вопроса без ответа появились релевантные фрагменты")
    missing = [doc for doc in DISTRACTORS if doc not in {chunk.doc_id for chunk in narrowed.chunks}]
    if missing:
        raise AssertionError(f"В архиве нет отвлекающих резюме: {', '.join(missing)}")
