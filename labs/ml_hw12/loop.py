"""Однократный ответ, повторный поиск и сборка контекста в бюджет окна 4096."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from time import perf_counter

from .config import (
    BUDGET, DECISION_INSTRUCTION, INSTRUCTION, MAX_SEARCH_CALLS, REFUSAL,
    SELECTED_K, TEMPERATURE,
)
from .groups import group_hits, render_group

_ACTION = {
    "ответить": "ответить",
    "ответ": "ответить",
    "answer": "ответить",
    "искать": "искать",
    "поиск": "искать",
    "search": "искать",
    "недостаточно": "недостаточно",
    "нехватка": "недостаточно",
    "insufficient": "недостаточно",
}
_FIELDS = {"действие", "не_хватает", "запрос", "ответ"}


@dataclass
class StepLog:
    query_id: str
    step: int
    query: str
    chunk_ids: list[str]
    new_chunk_ids: list[str]
    decision: str
    missing: str
    followup: str
    stop_reason: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    format_ok: bool = True


@dataclass
class AnswerRun:
    question_id: str
    variant: str
    answer: str
    chunk_ids: list[str]
    doc_ids: list[str]
    context: str
    searches: int
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    steps: list[StepLog] = field(default_factory=list)
    stop_reason: str = ""
    truncated: bool = False


@dataclass
class Decision:
    action: str
    missing: str
    followup: str
    answer: str
    parsed: bool = True


def _field_key(head):
    key = head.strip().strip("*#_ -").casefold().replace("ё", "е")
    return re.sub(r"\s+", "_", key).strip("*_")


def _clean(value):
    value = value.strip().strip("*").strip()
    return "" if value in {"-", "—", "–"} else value


def parse_decision(text):
    """Читает четыре строки решения. Допускает markdown-жирный шрифт и ответ на несколько строк."""
    fields = {}
    current = None
    for line in (text or "").splitlines():
        head, separator, tail = line.partition(":")
        key = _field_key(head) if separator else ""
        if key in _FIELDS:
            current = key
            fields[key] = tail.strip()
        elif current == "ответ" and line.strip():
            fields["ответ"] = f"{fields['ответ']}\n{line.strip()}".strip()
    raw_action = _clean(fields.get("действие", "")).casefold().replace("ё", "е")
    first_word = re.sub(r"[^\w]", "", raw_action.split()[0]) if raw_action.split() else ""
    action = _ACTION.get(first_word, "")
    if not action:
        return Decision("ответить", "", "", (text or "").strip(), parsed=False)
    missing = _clean(fields.get("не_хватает", ""))
    followup = _clean(fields.get("запрос", ""))
    if action == "искать" and not followup:
        followup = missing
    return Decision(action, missing, followup, _clean(fields.get("ответ", "")))


def render_chunks(chunks):
    if not chunks:
        return "Нет найденных материалов."
    return "\n\n".join(f"[{chunk.doc_id}] {chunk.text}" for chunk in chunks)


def messages(question, context, instruction):
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": f"Материалы:\n{context}\n\nВопрос: {question}"},
    ]


def pack_texts(question, blocks, budget, instruction, count_tokens):
    """В бюджет входит префикс найденных блоков. Хвост, который не помещается, отбрасывается.

    Модель получает только тот текст, который прошёл эту проверку. Бюджет меньше окна Ollama
    на длину ответа, поэтому Ollama сама ничего не обрезает.
    """
    accepted = []
    for block in blocks:
        draft = messages(question, "\n\n".join([*accepted, block]), instruction)
        prompt = "\n".join(item["content"] for item in draft)
        if count_tokens(prompt) + 32 <= budget:
            accepted.append(block)
        else:
            break
    return accepted


def _chunk_blocks(chunks):
    return [f"[{chunk.doc_id}] {chunk.text}" for chunk in chunks]


def _finish(question_id, variant, answer, chunks, context, searches, seconds, prompt, completion, steps, stop,
            truncated=False):
    return AnswerRun(
        question_id=question_id,
        variant=variant,
        answer=answer or REFUSAL,
        chunk_ids=[chunk.chunk_id for chunk in chunks],
        doc_ids=list(dict.fromkeys(chunk.doc_id for chunk in chunks)),
        context=context,
        searches=searches,
        seconds=seconds,
        prompt_tokens=prompt,
        completion_tokens=completion,
        steps=steps,
        stop_reason=stop,
        truncated=truncated,
    )


def answer_once(question, retriever, generator, method, *, k=SELECTED_K, budget=BUDGET, variant="rag"):
    start = perf_counter()
    hits = retriever.retrieve(question.text, method, k)
    blocks = pack_texts(question.text, _chunk_blocks(hits), budget, INSTRUCTION, generator.count)
    kept = hits[:len(blocks)]
    context = "\n\n".join(blocks) or "Нет найденных материалов."
    if not blocks:
        return _finish(question.id, variant, REFUSAL, [], context, 1, perf_counter() - start, 0, 0, [], "пустой поиск")
    generated = generator.complete(
        messages(question.text, context, INSTRUCTION), temperature=TEMPERATURE, seed=42,
    )
    return _finish(
        question.id, variant, generated.text, kept, context, 1,
        perf_counter() - start, generated.prompt_tokens, generated.completion_tokens, [], "один поиск",
        getattr(generated, "truncated", False),
    )


def answer_long(question, retriever, generator, *, budget=BUDGET, variant="longrag"):
    start = perf_counter()
    groups = group_hits(retriever, question.text)
    rendered = [render_group(group_id, chunks) for group_id, chunks, _distance in groups]
    blocks = pack_texts(question.text, rendered, budget, INSTRUCTION, generator.count)
    kept_chunks = []
    for block, (_group_id, chunks, _distance) in zip(blocks, groups, strict=False):
        kept_chunks.extend(chunks)
    context = "\n\n".join(blocks) or "Нет найденных материалов."
    if not blocks:
        return _finish(question.id, variant, REFUSAL, [], context, 1, perf_counter() - start, 0, 0, [], "пустой поиск")
    generated = generator.complete(
        messages(question.text, context, INSTRUCTION), temperature=TEMPERATURE, seed=42,
    )
    return _finish(
        question.id, variant, generated.text, kept_chunks, context, 1,
        perf_counter() - start, generated.prompt_tokens, generated.completion_tokens, [], "один поиск",
        getattr(generated, "truncated", False),
    )


def pack_hits(question, hits, budget, instruction, count_tokens):
    blocks = _chunk_blocks(hits)
    accepted = pack_texts(question, blocks, budget, instruction, count_tokens)
    kept = [hit for hit, block in zip(hits, blocks, strict=True) if block in accepted]
    context = "\n\n".join(accepted) or "Нет найденных материалов."
    return kept, context


def answer_iterative(
    question, retriever, generator, method, *,
    k=SELECTED_K, budget=BUDGET, max_calls=MAX_SEARCH_CALLS, variant="iterative",
):
    """Цикл по мотивам Search-R1 без обучения: ищет, спрашивает модель и останавливается кодом.

    Решение модели («ответить», «искать», «недостаточно») управляет только поиском.
    Итоговый ответ даёт та же инструкция и тот же генератор, что у обычной RAG,
    по всем найденным фрагментам. Черновик из решения в ответ не попадает.
    """
    start = perf_counter()
    seen_queries = []
    found = {}
    order = []
    steps = []
    prompt_tokens = 0
    completion_tokens = 0
    query = question.text
    stop = ""
    answer = ""
    truncated = False
    packed_hits = []
    context = "Нет найденных материалов."
    searches = 0

    while searches < max_calls:
        if query in seen_queries:
            stop = "повтор запроса"
            break
        seen_queries.append(query)
        searches += 1
        step_started = perf_counter()
        hits = retriever.retrieve(query, method, k)
        new_ids = []
        for hit in hits:
            if hit.chunk_id not in found:
                found[hit.chunk_id] = hit
                order.append(hit.chunk_id)
                new_ids.append(hit.chunk_id)
        packed_hits, context = pack_hits(
            question.text, [found[chunk_id] for chunk_id in order],
            budget, DECISION_INSTRUCTION, generator.count,
        )
        generated = generator.complete(
            messages(question.text, context, DECISION_INSTRUCTION),
            temperature=TEMPERATURE, seed=42,
        )
        prompt_tokens += generated.prompt_tokens
        completion_tokens += generated.completion_tokens
        decision = parse_decision(generated.text)
        reason = ""
        if decision.action == "ответить":
            reason = "данных достаточно"
        elif decision.action == "недостаточно":
            reason = "недостаток данных"
            answer = decision.answer or REFUSAL
        elif searches >= max_calls:
            reason = "лимит поисков"
        elif not decision.followup:
            reason = "пустой уточняющий запрос"
        elif decision.followup in seen_queries:
            reason = "повтор запроса"
        elif searches > 1 and not new_ids:
            reason = "новые фрагменты не появились"
        steps.append(StepLog(
            question.id, searches, query,
            [hit.chunk_id for hit in hits], new_ids,
            decision.action, decision.missing, decision.followup, reason,
            perf_counter() - step_started,
            generated.prompt_tokens, generated.completion_tokens,
            decision.parsed,
        ))
        if reason:
            stop = reason
            break
        query = decision.followup

    if not answer:
        packed_hits, context = pack_hits(
            question.text, [found[chunk_id] for chunk_id in order],
            budget, INSTRUCTION, generator.count,
        )
        if packed_hits:
            generated = generator.complete(
                messages(question.text, context, INSTRUCTION), temperature=TEMPERATURE, seed=42,
            )
            prompt_tokens += generated.prompt_tokens
            completion_tokens += generated.completion_tokens
            truncated = getattr(generated, "truncated", False)
            answer = generated.text
        else:
            answer = REFUSAL
        stop = stop or "лимит поисков"
    if stop == "недостаток данных" and not _looks_like_refusal(answer):
        answer = REFUSAL
    return _finish(
        question.id, variant, answer, packed_hits, context, searches,
        perf_counter() - start, prompt_tokens, completion_tokens, steps, stop, truncated,
    )


def _looks_like_refusal(answer):
    text = (answer or "").casefold().replace("ё", "е")
    return any(marker in text for marker in (
        "нет достаточных сведений", "не подтвержд", "в резюме нет", "в корпусе нет", "не указан",
    ))


def cited_docs(answer):
    normalized = (answer or "").translate(str.maketrans({"С": "C", "с": "C", "Р": "R", "р": "R"}))
    numbers = re.findall(r"\[(?:ID\s+)?R(\d+)\]", normalized, flags=re.IGNORECASE)
    return [f"R{int(number)}" for number in dict.fromkeys(numbers)]
