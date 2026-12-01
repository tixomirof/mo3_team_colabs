"""LangGraph-ядро агента AI-HR: приём резюме, согласие, подготовка и ВАЛИДАЦИЯ вопросов
(мост ML-HW14 → ML-HW15), интервью, RAG, отчёты, HITL.

Порядок узлов (FR-005: до согласия вопросы не генерируются и запись не ведётся)::

    intake → check_consent ─┬─ нет → close_no_consent → END
                            └─ да  → prepare_interview → validate_questions → ask_question
    ask_question → process_answer ─┬─ ASR < 0.7 → repeat_question / mark_unintelligible
                                   ├─ вопрос об условиях работы → answer_rag → назад к вопросу/уточнению
                                   ├─ мета-вопрос («а зачем это вам?») → answer_clarification → тот же вопрос
                                   └─ ответ → evaluate_answer ─┬─ неполный → ask_followup (≤2 на вопрос)
                                                               └─ полный → advance_interview
    все вопросы отвечены → post_interview_summary → POST_INTERVIEW_QA:
        candidate_qa ⇄ answer_rag → post_qa_prompt (без лимита) → «вопросов нет» → generate_reports
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import List, TypedDict
from zoneinfo import ZoneInfo

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from knowledge import retrieve_kb
from llm import chat_json, chat_text
from question_validator import apply_verdicts, rule_check, validate_questions as run_validator

ASR_THRESHOLD = 0.7
CONSENT_VERSION = "Согласие на обработку ПДн и участие в AI-интервью v1.3"
DEFAULT_TOPICS = ["опыт", "навыки", "проекты и мотивация"]
VERBOSE = True
MAX_FOLLOWUPS = 2  # предохранитель: не больше 2 уточнений на ОДИН вопрос
VALIDATOR_USE_LLM = os.environ.get("HW15_VALIDATOR_LLM", "1") not in {"0", "false", "no"}

COMPANY_Q_HINTS = (
    "зарплат", "вилк", "оклад", "доход", "удален", "удалён", "гибрид", "офис", "график", "дмс",
    "бонус", "преми", "испытательн", "этап", "оформлен", "отпуск", "релокац", "компан", "команд",
    "когда будет", "обратн", "оффер", "соцпакет", "переезд", "обучен", "адаптац", "руководител",
    "начальник", "стажиров", "трудоустр",
)

try:
    LOCAL_TZ = ZoneInfo("Asia/Yekaterinburg")
except Exception:
    LOCAL_TZ = None

DEFAULT_VACANCY = {
    "title": "Специалист по учёту и документообороту (1С)",
    "company": "ООО «Хартьян»",
    "team": "операционный контур платформы HireOS",
    "city": "Екатеринбург",
    "requirements": [
        "опыт работы с 1С (документы, приход/расход, платежи)",
        "оформление отгрузочных и закрывающих документов",
        "внимательность к данным и регулярная отчётность",
        "взаимодействие с клиентами или контрагентами",
    ],
    "nice_to_have": ["CRM (Битрикс24 или аналог)", "кредитный контроль", "расчёт заработной платы"],
    "responsibilities": (
        "ведение учёта отгрузок и платежей в 1С, подготовка комплектов документов, "
        "сверка с контрагентами, поддержка операционной отчётности HireOS"
    ),
}


class InterviewState(TypedDict, total=False):
    vacancy: dict
    resume: str
    candidate_id: int
    session_id: str
    candidate_name: str
    consent_given: bool
    consent_meta: dict
    questions: list
    current_q_idx: int
    retry_count: int
    hr_live_edits: dict
    hr_edits_applied: list
    simulated_turns: list
    turn_idx: int
    last_confidence: float
    pending_company_question: str
    last_utterance: str
    transcript: list
    rag_qa_log: list
    hr_report: dict
    management_report: dict
    status: str
    next_action: str
    trace: list
    current_question_text: str
    question_validation: list
    validation_summary: dict
    chat: list
    greeted: bool
    after_rag: str
    returning: bool
    hr_edit_log: list
    validator_use_llm: bool
    answer_parts: list
    followup_log: list
    followup_count: int
    current_followup: str
    new_followup: bool
    answer_retries: int
    answer_evaluations: list
    interview_summary: dict
    phase: str


class GeneratedQuestion(BaseModel):
    topic: str
    question: str


class PreparedInterview(BaseModel):
    candidate_name: str
    questions: List[GeneratedQuestion] = Field(min_length=3, max_length=3)


class InterviewScores(BaseModel):
    technical_skills: int = Field(ge=0, le=100)
    communication: int = Field(ge=0, le=100)
    vacancy_fit: int = Field(ge=0, le=100)
    overall: int = Field(ge=0, le=100)
    strengths: List[str]
    risks: List[str]
    unintelligible_flags: List[str]
    summary: str
    justification: str


_GRAPH = None


def _now() -> str:
    dt = datetime.now(LOCAL_TZ) if LOCAL_TZ is not None else datetime.now()
    return dt.isoformat(timespec="seconds")


def _trace(state: dict, node: str, message: str) -> list:
    return list(state.get("trace") or []) + [{"time": _now(), "node": node, "message": message}]


def _chat(state: dict, role: str, text: str, kind: str = "message", **extra) -> list:
    """Реплика в чате кандидата (role: ai | candidate | system)."""
    item = {"time": _now(), "role": role, "kind": kind, "text": text}
    item.update(extra)
    return list(state.get("chat") or []) + [item]


def looks_like_company_question(text: str) -> bool:
    """Эвристика для единого чата: реплика — вопрос о компании, а не ответ на вопрос интервью."""
    t = (text or "").strip().lower().replace("ё", "е")
    if not t:
        return False
    is_question = ("?" in t) or t.startswith((
        "а можно", "можно ли", "а какая", "какая", "какой", "какие", "сколько",
        "есть ли", "а есть", "как у вас", "когда", "а какой", "а какие",
    ))
    return is_question and any(h.replace("ё", "е") in t for h in COMPANY_Q_HINTS)


META_Q_PATTERNS = (
    r"зачем это вам",
    r"зачем вам это",
    r"зачем вам знать",
    r"зачем вам такая",
    r"зачем вы спрашива",
    r"почему (вы )?спрашива",
    r"почему этот вопрос",
    r"что вы имеете в виду",
    r"что имеется в виду",
    r"что именно вы (хотите|имеете|узнать)",
    r"можно (ли )?(по ?)?конкретнее",
    r"поясните (вопрос|пожалуйста|чуть)",
    r"уточните вопрос",
    r"не понял[аи]?( вопрос)?",
    r"не совсем понят",
    r"в каком смысле",
    r"переформулир",
    r"повторите вопрос",
    r"что (это )?значит",
    r"для чего (вам )?это",
    r"с какой целью",
    r"к чему (этот )?вопрос",
    r"зачем такой вопрос",
)


def is_meta_question(text: str) -> bool:
    """Уточнение смысла текущего вопроса интервью, а не вопрос об условиях работы."""
    t = (text or "").strip().lower().replace("ё", "е")
    if not t or looks_like_company_question(t):
        return False
    if any(re.search(p, t) for p in META_Q_PATTERNS):
        return True
    compact = re.sub(r"[^\w\s]", "", t).strip()
    return compact in {
        "зачем", "а зачем", "почему", "а почему", "зачем это", "а зачем это",
        "а почему спрашиваете", "поясните", "не понял", "не поняла",
    }


def pending_question_action(question: str) -> str:
    """Куда направить встречный вопрос: пояснение текущего вопроса или RAG по документам."""
    return "answer_clarification" if is_meta_question(question) else "answer_rag"


def _vacancy_line(vacancy: dict | None) -> str:
    v = vacancy or {}
    bits = [v.get("title") or ""]
    if v.get("responsibilities"):
        bits.append(f"Обязанности: {v['responsibilities']}")
    reqs = v.get("requirements") or []
    if reqs:
        bits.append("Требования: " + ("; ".join(reqs) if isinstance(reqs, list) else str(reqs)))
    return ". ".join(b for b in bits if b) or "вакансия не указана"


def _print_step(node: str, message: str) -> None:
    if VERBOSE:
        print(f"[{node}] {message}")


def _edits_map(raw) -> dict:
    return {int(k): v for k, v in (raw or {}).items()}


def _has_pending_turn(state: dict) -> bool:
    turns = state.get("simulated_turns") or []
    return int(state.get("turn_idx") or 0) < len(turns)


def make_initial_state(
    *,
    session_id: str,
    resume: str,
    vacancy: dict | None = None,
    candidate_id: int | None = None,
    candidate_name: str = "",
    consent_given: bool | None = None,
    simulated_turns: list | None = None,
    hr_live_edits: dict | None = None,
) -> dict:
    return {
        "vacancy": dict(vacancy or DEFAULT_VACANCY),
        "resume": resume or "",
        "candidate_id": candidate_id,
        "session_id": session_id,
        "candidate_name": candidate_name or (f"Кандидат №{candidate_id}" if candidate_id else ""),
        "consent_given": consent_given,
        "consent_meta": {},
        "questions": [],
        "current_q_idx": 0,
        "retry_count": 0,
        "hr_live_edits": _edits_map(hr_live_edits),
        "hr_edits_applied": [],
        "simulated_turns": list(simulated_turns or []),
        "turn_idx": 0,
        "last_confidence": None,
        "pending_company_question": "",
        "last_utterance": "",
        "transcript": [],
        "rag_qa_log": [],
        "hr_report": {},
        "management_report": {},
        "status": "NEW",
        "next_action": "",
        "trace": [],
        "current_question_text": "",
        "question_validation": [],
        "validation_summary": {},
        "chat": [],
        "greeted": False,
        "after_rag": "",
        "returning": False,
        "hr_edit_log": [],
        "validator_use_llm": VALIDATOR_USE_LLM,
        "answer_parts": [],
        "followup_log": [],
        "followup_count": 0,
        "current_followup": "",
        "new_followup": False,
        "answer_retries": 0,
        "answer_evaluations": [],
        "interview_summary": {},
        "phase": "intake",
    }


def intake(state: InterviewState) -> dict:
    """Приём резюме (FR-001) и приветствие с запросом согласия (FR-005)."""
    resume = (state.get("resume") or "").strip()
    if len(resume) < 50:
        msg = (
            f"Резюме отклонено: {len(resume)} символов (нужно не меньше 50). "
            "По FR-001 вопросы не формируются."
        )
        _print_step("intake", msg)
        return {
            "status": "REJECTED_RESUME",
            "next_action": "close_no_consent",
            "trace": _trace(state, "intake", msg),
            "chat": _chat(state, "system", msg, "error"),
        }
    vacancy = state.get("vacancy") or DEFAULT_VACANCY
    name = state.get("candidate_name") or "кандидат"
    greet = (
        f"Здравствуйте, {name}! Я AI-HR платформы HireOS, провожу первичное интервью на вакансию "
        f"«{vacancy.get('title')}» в {vacancy.get('company')}. "
        "Внимание: интервью записывается (текст ответов сохраняется для HR-специалиста). "
        f"Перед началом нужно ваше согласие на обработку персональных данных и запись ({CONSENT_VERSION}). "
        "Вы согласны?"
    )
    msg = f"Резюме принято ({len(resume)} символов). Кандидату показан запрос согласия."
    _print_step("intake", msg)
    return {
        "status": "AWAITING_CONSENT",
        "trace": _trace(state, "intake", msg),
        "chat": _chat(state, "ai", greet, "consent_request"),
    }


def prepare_interview(state: InterviewState) -> dict:
    resume = (state.get("resume") or "").strip()
    if state.get("questions"):
        msg = "Вопросы уже подготовлены ранее, повторная генерация не нужна."
        _print_step("prepare_interview", msg)
        return {"trace": _trace(state, "prepare_interview", msg)}

    vacancy = state["vacancy"]
    fallback_name = state.get("candidate_name") or (
        f"Кандидат №{state['candidate_id']}" if state.get("candidate_id") else "Кандидат"
    )
    cid_hint = ""
    if state.get("candidate_id"):
        cid_hint = (
            f" Если в резюме нет ФИО, в candidate_name верни ровно «{fallback_name}»."
        )
    system = (
        "Ты — модуль подготовки агента AI-HR в системе HireOS. "
        "Составь ровно 3 вопроса для первичного интервью. "
        "Отвечай только валидным JSON без markdown и без пояснений. "
        "Схема: {\"candidate_name\": str, \"questions\": [{\"topic\": str, \"question\": str}, ...]}. "
        "Поля topic — ровно три темы в этом порядке: опыт, навыки, проекты и мотивация. "
        "Вопросы на русском, вежливые, по резюме и вакансии. "
        "Категорию резюме можно учитывать как подсказку, но опирайся в первую очередь на текст опыта. "
        "Пол кандидата не угадывай."
        + cid_hint
    )
    user = (
        f"Вакансия: {vacancy['title']} в {vacancy['company']} ({vacancy['team']}).\n"
        f"Обязанности: {vacancy['responsibilities']}.\n"
        f"Требования: {'; '.join(vacancy['requirements'])}.\n"
        f"Будет плюсом: {'; '.join(vacancy['nice_to_have'])}.\n\n"
        f"Резюме:\n{resume}\n\n"
        f"Темы: {', '.join(DEFAULT_TOPICS)}."
    )
    prepared = chat_json(PreparedInterview, system, user, temperature=0.3, seed=11)
    questions = [q.model_dump() for q in prepared.questions]
    name = (prepared.candidate_name or "").strip() or fallback_name
    if fallback_name and (name.lower().startswith("кандидат") or not re.search(r"[A-Za-zА-Яа-яЁё]{2,}", name)):
        name = fallback_name  # LLM не должна «придумывать» служебное имя вида «Кандидат №22_2»
    msg = (
        f"Резюме принято ({len(resume)} символов). "
        f"Кандидат: {name}. "
        f"Сформированы 3 вопроса: " + "; ".join(f"[{q['topic']}] {q['question']}" for q in questions)
    )
    _print_step("prepare_interview", msg)
    return {
        "candidate_name": name,
        "questions": questions,
        "status": "IN_PROGRESS",
        "trace": _trace(state, "prepare_interview", msg),
    }


def validate_questions(state: InterviewState) -> dict:
    """Узел-мост из 14-й лабы: правила + LLM-критик/редактор проверяют каждый вопрос."""
    questions = list(state.get("questions") or [])
    use_llm = bool(state.get("validator_use_llm", VALIDATOR_USE_LLM))
    verdicts = run_validator(questions, state.get("vacancy") or {}, state.get("resume") or "", use_llm=use_llm)
    fixed = apply_verdicts(questions, verdicts)
    log = [
        {
            "index": i + 1,
            "topic": v.topic,
            "question": v.question,
            "valid": v.valid,
            "score": v.score,
            "final_score": v.final_score,
            "issues": v.issues,
            "improved_question": v.improved_question,
            "compliance_ok": v.compliance_ok,
            "relevance": v.relevance,
            "mode": v.mode,
            "steps": v.steps,
            "final_question": v.final_question,
            "source": "generated",
        }
        for i, v in enumerate(verdicts)
    ]
    n_valid = sum(1 for v in verdicts if v.valid)
    n_fixed = sum(1 for v in verdicts if v.improved_question)
    summary = {
        "total": len(verdicts),
        "valid": n_valid,
        "rewritten": n_fixed,
        "mean_score": round(sum(v.score for v in verdicts) / max(len(verdicts), 1), 1),
        "mean_final_score": round(sum((v.final_score if v.final_score is not None else v.score) for v in verdicts) / max(len(verdicts), 1), 1),
        "mode": "rules+llm" if any(v.mode == "rules+llm" for v in verdicts) else "rules",
        "all_final_valid": all(rule_check(q["question"], state.get("vacancy"), state.get("resume"))["compliance_ok"] for q in fixed),
    }
    msg = (
        f"Валидатор вопросов (ML-HW14 → ML-HW15, {summary['mode']}): валидны {n_valid}/{len(verdicts)}, "
        f"переписано {n_fixed}, средний балл {summary['mean_score']}. "
        + " ".join(
            f"№{row['index']}: {'OK' if row['valid'] else 'исправлен'} ({row['score']})" for row in log
        )
    )
    _print_step("validate_questions", msg)
    note = (
        f"Вопросы сгенерированы и проверены валидатором: {n_valid}/{len(verdicts)} прошли сразу"
        + (f", {n_fixed} переписан(о) автоматически" if n_fixed else "")
        + "."
    )
    return {
        "questions": fixed,
        "question_validation": list(state.get("question_validation") or []) + log,
        "validation_summary": summary,
        "next_action": "ask_question",
        "status": "IN_PROGRESS",
        "trace": _trace(state, "validate_questions", msg),
        # системное сообщение валидатора не идёт в чат кандидата — только в панель HR / трассировку
    }


def check_consent(state: InterviewState) -> dict:
    if state.get("consent_given") is None:
        msg = "Ожидаем решение кандидата по согласию на обработку данных (FR-005)."
        _print_step("check_consent", msg)
        return {
            "status": "AWAITING_CONSENT",
            "next_action": "wait",
            "trace": _trace(state, "check_consent", msg),
        }

    given = bool(state.get("consent_given"))
    meta = {
        "consent_version": CONSENT_VERSION,
        "timestamp": _now(),
        "event": "button_click_agree" if given else "rejected_or_no_click",
        "session_id": state.get("session_id"),
        "candidate": state.get("candidate_name") or "не извлечён",
        "stored_separately_from_video": True,
        "consent_given": given,
    }
    chat = _chat(
        state,
        "candidate",
        "Да, даю согласие на обработку данных и запись." if given else "Нет, согласие не даю.",
        "consent",
    )
    if given:
        msg = (
            f"Согласие получено: нажата кнопка «Даю согласие на обработку данных». "
            f"Версия: {CONSENT_VERSION}. Время: {meta['timestamp']}. "
            "Переход в созвон разрешён."
        )
        action = "prepare_interview"
        status = "IN_PROGRESS"
        chat = _chat({"chat": chat}, "ai", "Спасибо! Сейчас подготовлю вопросы по вашему резюме и вакансии.", "message")
    else:
        msg = (
            "Согласие не получено (отказ или кнопка не нажата). "
            "По FR-005 запись и вопросы не начинаются. Вход в созвон согласие не заменяет."
        )
        action = "close_no_consent"
        status = "PREPARED"
    _print_step("check_consent", msg)
    return {
        "consent_meta": meta,
        "next_action": action,
        "status": status,
        "trace": _trace(state, "check_consent", msg),
        "chat": chat,
    }


def route_after_consent(state: InterviewState) -> str:
    action = state.get("next_action") or ""
    if action == "wait":
        return "wait"
    if action == "close_no_consent" or not state.get("consent_given"):
        return "close_no_consent"
    return "prepare_interview"


def close_no_consent(state: InterviewState) -> dict:
    if (state.get("status") or "") == "REJECTED_RESUME":
        msg = "Сессия закрыта: резюме короче 50 символов (FR-001)."
        _print_step("close_no_consent", msg)
        return {
            "status": "REJECTED_RESUME",
            "hr_report": {"title": "HR-отчёт не сформирован", "status": "REJECTED_RESUME", "note": msg},
            "management_report": {
                "title": "Управленческий отчёт",
                "status": "интервью не проведено",
                "reason": msg,
                "needs_hr_review": False,
            },
            "next_action": "",
            "trace": _trace(state, "close_no_consent", msg),
        }
    msg = (
        "Сессия закрыта без записи и без вопросов (FR-006). "
        "Отчёт, оценивающий ответы, не формируется."
    )
    _print_step("close_no_consent", msg)
    hr = {
        "title": "HR-отчёт не сформирован",
        "status": "CLOSED_NO_CONSENT",
        "note": msg,
        "consent": state.get("consent_meta") or {},
    }
    mgmt = {
        "title": "Управленческий отчёт",
        "status": "интервью не проведено",
        "reason": "кандидат не дал согласие на обработку данных (FR-005, FR-006)",
        "needs_hr_review": False,
        "hitl_note": "Кадровое решение агент не принимает. В этом случае интервью не состоялось.",
    }
    return {
        "status": "CLOSED_NO_CONSENT",
        "hr_report": hr,
        "management_report": mgmt,
        "next_action": "",
        "trace": _trace(state, "close_no_consent", msg),
        "chat": _chat(
            state,
            "ai",
            "Понимаю. Без согласия интервью не проводится: запись не велась, вопросы не задавались, данные ответов не сохраняются. Всего доброго!",
            "closed",
        ),
    }


def ask_question(state: InterviewState) -> dict:
    questions = list(state.get("questions") or [])
    q_idx = int(state.get("current_q_idx") or 0)
    if q_idx >= len(questions):
        msg = "Вопросов больше нет, переходим к резюме интервью."
        _print_step("ask_question", msg)
        return {"next_action": "post_interview_summary", "trace": _trace(state, "ask_question", msg)}

    updates: dict = {}
    applied = list(state.get("hr_edits_applied") or [])
    edits = _edits_map(state.get("hr_live_edits"))
    if q_idx in edits and q_idx not in applied:
        old = questions[q_idx]["question"]
        new_q = edits[q_idx]
        questions[q_idx] = {
            **questions[q_idx],
            "question": new_q,
            "hr_edited": True,
            "original_question": questions[q_idx].get("original_question") or old,
        }
        applied.append(q_idx)
        updates["questions"] = questions
        updates["hr_edits_applied"] = applied
        edit_msg = (
            f"FR-021: HR изменил вопрос №{q_idx + 1} после завершения предыдущего ответа. "
            f"Было: «{old}». Стало: «{new_q}». "
            "Текущий (уже зачитываемый ранее) вопрос не прерывался."
        )
        _print_step("ask_question", edit_msg)
        updates["trace"] = _trace(state, "ask_question", edit_msg)
        state = {**state, **updates}

    current = questions[q_idx]
    greet = None
    if not state.get("greeted"):
        greet = (
            f"Здравствуйте, {state.get('candidate_name') or 'кандидат'}! "
            "Вас собеседует AI-агент AI-HR платформы HireOS. Разговор записывается. "
            f"Будет {len(questions)} вопроса; в любой момент можно задать вопрос о компании. "
            "Начнём с первого вопроса."
        )
        _print_step("ask_question", greet)
        updates["trace"] = _trace({**state, **updates}, "ask_question", greet)
        updates["greeted"] = True

    retry = int(state.get("retry_count") or 0)
    if retry:
        prefix = "Повтор вопроса. "
        chat_prefix = (
            f"Не удалось разобрать ответ (уверенность распознавания {state.get('last_confidence')} "
            f"ниже порога {ASR_THRESHOLD}). Повторю вопрос: "
        )
    elif state.get("returning"):
        prefix = "Возвращаемся к вопросу. "
        chat_prefix = "Вернёмся к нашему вопросу. "
    else:
        prefix = ""
        chat_prefix = ""
    spoken = f"{prefix}Вопрос №{q_idx + 1} [{current.get('topic')}]: {current.get('question')}"
    _print_step("ask_question", spoken)
    updates["trace"] = _trace({**state, **updates}, "ask_question", spoken)
    updates["current_question_text"] = current.get("question") or ""
    updates["returning"] = False
    chat_text_q = f"{chat_prefix}Вопрос {q_idx + 1} из {len(questions)}: {current.get('question')}"
    chat_state = {**state, **updates}
    if greet:
        chat_state = {**chat_state, "chat": _chat(chat_state, "ai", greet, "greeting")}
    updates["chat"] = _chat(
        chat_state, "ai", chat_text_q, "question",
        index=q_idx + 1, topic=current.get("topic"),
        validated=bool(current.get("validated")),
        rewritten=bool(current.get("rewritten_by_validator")),
    )

    if _has_pending_turn({**state, **updates}):
        updates["next_action"] = "process_answer"
        updates["status"] = "IN_PROGRESS"
    else:
        updates["next_action"] = "wait"
        updates["status"] = "WAITING_FOR_ANSWER"
    return updates


def route_after_ask(state: InterviewState) -> str:
    action = state.get("next_action") or ""
    if action == "wait":
        return "wait"
    if action == "generate_reports":
        return "generate_reports"
    if action == "post_interview_summary":
        return "post_interview_summary"
    return "process_answer"


# ---------------------------------------------------------------------------
# Разбор реплики кандидата: ответ, встречный вопрос или и то и другое
# ---------------------------------------------------------------------------

_QUESTION_START = (
    "а ", "а,", "можно", "какая", "какой", "какие", "каков", "сколько", "есть ли", "как ", "когда",
    "что ", "что,", "почему", "зачем", "где", "кто", "правильно ли", "подскажите", "уточните", "скажите",
)


def split_reply(text: str) -> tuple[str, str]:
    """Делит реплику на (ответ, встречный вопрос).

    * чистый вопрос («А можно удалённо?», «Что вы имеете в виду?») → ("", вопрос);
    * ответ + вопрос в конце («Работаю в 1С 5 лет. А какой график?») → (ответ, вопрос);
    * обычный ответ → (ответ, "").
    """
    t = (text or "").strip()
    if not t:
        return "", ""
    low = t.lower().replace("ё", "е")
    if "?" not in t:
        if is_meta_question(t) or looks_like_company_question(t):
            return "", t
        return t, ""
    parts = re.split(r"(?<=[.!?…])\s+", t)
    questions = [p for p in parts if p.strip().endswith("?")]
    answers = [p for p in parts if not p.strip().endswith("?")]
    answer_text = " ".join(answers).strip()
    if len(answer_text) >= 25:
        return answer_text, " ".join(questions).strip()
    if looks_like_company_question(t) or low.startswith(_QUESTION_START) or len(t) <= 160:
        return "", t
    return t, ""


SKIP_PATTERNS = (
    "не знаю", "не могу ответить", "пропустим", "пропусти", "затрудняюсь", "без комментариев",
    "не помню", "не хочу отвечать", "давайте дальше", "следующий вопрос",
)
NO_MORE_QUESTIONS = (
    "нет", "нету", "вопросов нет", "нет вопросов", "больше нет", "всё понятно", "все понятно",
    "спасибо, все", "спасибо, всё", "спасибо все", "спасибо всё", "не имею", "никаких", "всё ясно", "все ясно",
    "завершить", "закончим", "достаточно",
)


def is_skip(text: str) -> bool:
    low = (text or "").lower().replace("ё", "е")
    return any(p.replace("ё", "е") in low for p in SKIP_PATTERNS)


def is_no_more_questions(text: str) -> bool:
    low = re.sub(r"[^\w\s,]", " ", (text or "").lower().replace("ё", "е")).strip()
    if not low:
        return False
    if "?" in (text or ""):
        return False
    words = low.replace(",", " ").split()
    if len(words) <= 6 and any(p.replace("ё", "е") in low for p in NO_MORE_QUESTIONS):
        return True
    return False


class AnswerEvaluation(BaseModel):
    complete: bool
    missing_aspect: str = ""
    followup_question: str = ""


def heuristic_completeness(question: str, answer: str) -> dict:
    """Быстрая эвристика: короткий/односложный/уклончивый ответ точно неполный."""
    words = re.findall(r"[a-zа-яё0-9]+", (answer or "").lower())
    reasons = []
    if len(words) < 6:
        reasons.append(f"слишком короткий ответ ({len(words)} слов)")
    if len(answer or "") < 40:
        reasons.append("меньше 40 символов")
    if words and set(words) <= {"да", "нет", "работал", "работала", "было", "есть", "умею", "знаю", "конечно", "ок", "ага"}:
        reasons.append("односложное подтверждение без деталей")
    has_detail = bool(re.search(r"\d", answer or "")) or len(words) >= 18
    return {"too_short": bool(reasons), "reasons": reasons, "has_detail": has_detail, "words": len(words)}


def llm_completeness(question: str, answer: str, vacancy: dict, followups: list) -> AnswerEvaluation:
    history = "\n".join(f"Уточнение: {f.get('question')}\nОтвет: {f.get('answer')}" for f in followups if f.get("answer"))
    system = (
        "Ты — модуль оценки полноты ответа агента AI-HR. Строго оцени, отвечает ли кандидат на ЗАДАННЫЙ вопрос "
        "достаточно полно для первичного интервью. Полный ответ содержит конкретику: что именно делал, "
        "какими инструментами/способами, в каком объёме или с каким результатом, пример из опыта. "
        "Перечисление 1–3 слов («Шпатель и краску», «Зарплата», «Делал ремонт») — НЕПОЛНЫЙ ответ. "
        "Ответ не по теме вопроса — неполный. "
        "Если ответ неполный, сформулируй ОДИН короткий вежливый уточняющий вопрос именно про недостающий аспект "
        "(не повторяй исходный вопрос дословно, без вопросов о личной жизни, возрасте, семье). "
        "Отвечай только JSON: {\"complete\": bool, \"missing_aspect\": str, \"followup_question\": str}."
    )
    user = (
        f"Вакансия: {vacancy.get('title')}.\n"
        f"Вопрос интервью: {question}\n"
        + (f"Предыдущие уточнения:\n{history}\n" if history else "")
        + f"Ответ кандидата (все части): {answer}"
    )
    return chat_json(AnswerEvaluation, system, user, temperature=0.0, seed=51)


def _template_followup(question: str, missing: str) -> str:
    if missing:
        return f"Уточните, пожалуйста: {missing.rstrip('.')}. Приведите конкретный пример из вашего опыта."
    return "Расскажите, пожалуйста, подробнее: что именно вы делали, какими инструментами и какой был результат? Приведите конкретный пример."


def _current_question(state: dict) -> dict:
    questions = list(state.get("questions") or [])
    q_idx = int(state.get("current_q_idx") or 0)
    return questions[q_idx] if q_idx < len(questions) else {}


def process_answer(state: InterviewState) -> dict:
    turns = list(state.get("simulated_turns") or [])
    turn_idx = int(state.get("turn_idx") or 0)
    if turn_idx >= len(turns):
        msg = "Ожидаем ответ кандидата."
        _print_step("process_answer", msg)
        return {"status": "WAITING_FOR_ANSWER", "next_action": "wait", "trace": _trace(state, "process_answer", msg)}

    turn = turns[turn_idx]
    raw = str(turn.get("text") or "").strip()
    try:
        confidence = float(turn.get("confidence"))
    except (TypeError, ValueError):
        confidence = 1.0
    company_q = str(turn.get("company_question") or "").strip()
    if turn.get("auto_split", True) and raw and not company_q:
        raw, company_q = split_reply(raw)
    text = raw
    retry = int(state.get("retry_count") or 0)
    q_idx = int(state.get("current_q_idx") or 0)
    in_followup = bool(state.get("current_followup"))

    msg = (
        f"Реплика кандидата (ход {turn_idx + 1}, уверенность ASR={confidence}"
        + (", ответ на уточнение" if in_followup else "")
        + f"): «{text}»"
        + (f" Встречный вопрос: «{company_q}»" if company_q else "")
    )
    _print_step("process_answer", msg)
    chat = list(state.get("chat") or [])
    if text:
        chat = _chat({"chat": chat}, "candidate", text, "followup_answer" if in_followup else "answer",
                     confidence=confidence, index=q_idx + 1)
    if company_q:
        chat = _chat({"chat": chat}, "candidate", company_q, "company_question")
    base = {
        "turn_idx": turn_idx + 1,
        "last_confidence": confidence,
        "last_utterance": text,
        "pending_company_question": company_q,
        "trace": _trace(state, "process_answer", msg),
        "chat": chat,
    }

    if not text and company_q:
        action = pending_question_action(company_q)
        if action == "answer_clarification":
            note = "Мета-вопрос про смысл текущего вопроса интервью — поясняем и переспрашиваем, без RAG по документам компании."
            after, returning = "wait", False
        else:
            note = "Вопрос об условиях работы / компании — RAG, затем возвращаемся к текущему вопросу/уточнению."
            after, returning = ("ask_followup" if in_followup else "ask_question"), True
        _print_step("process_answer", note)
        return {
            **base,
            "after_rag": after,
            "returning": returning,
            "next_action": action,
            "status": "IN_PROGRESS",
            "trace": _trace({**state, "trace": base["trace"]}, "process_answer", note),
        }

    if confidence < ASR_THRESHOLD and retry == 0:
        note = f"Уверенность ASR {confidence} ниже порога {ASR_THRESHOLD} (BRULE-003). Повторяем вопрос один раз."
        _print_step("process_answer", note)
        return {**base, "retry_count": 1, "next_action": "repeat_question", "status": "IN_PROGRESS",
                "trace": _trace({**state, "trace": base["trace"]}, "process_answer", note)}

    if confidence < ASR_THRESHOLD and retry >= 1:
        note = f"Повторный ответ снова ниже порога {ASR_THRESHOLD} (уверенность {confidence}). Помечаем как «неразборчиво»."
        _print_step("process_answer", note)
        return {**base, "next_action": "mark_unintelligible", "status": "IN_PROGRESS",
                "trace": _trace({**state, "trace": base["trace"]}, "process_answer", note)}

    parts = list(state.get("answer_parts") or [])
    parts.append(text)
    followups = list(state.get("followup_log") or [])
    if in_followup and followups and not followups[-1].get("answer"):
        followups[-1] = {**followups[-1], "answer": text, "confidence": confidence}
    note = "Ответ принят к оценке полноты (evaluate_answer)."
    _print_step("process_answer", note)
    return {
        **base,
        "answer_parts": parts,
        "followup_log": followups,
        "answer_retries": max(int(state.get("answer_retries") or 0), retry),
        "retry_count": 0,
        "next_action": "evaluate_answer",
        "status": "IN_PROGRESS",
        "trace": _trace({**state, "trace": base["trace"]}, "process_answer", note),
    }


def route_after_answer(state: InterviewState) -> str:
    return state.get("next_action") or "evaluate_answer"


def evaluate_answer(state: InterviewState) -> dict:
    """Оценка полноты ответа: эвристика + LLM. Неполный ответ → уточнение (ask_followup)."""
    current = _current_question(state)
    question = current.get("question") or ""
    parts = list(state.get("answer_parts") or [])
    answer = " ".join(parts).strip()
    followups = list(state.get("followup_log") or [])
    n_follow = int(state.get("followup_count") or 0)
    last = parts[-1] if parts else ""
    heur = heuristic_completeness(question, answer)

    complete, missing, follow_q, source = False, "", "", "rules"
    skipped = is_skip(last)
    if skipped:
        complete, missing, source = True, "кандидат отказался или затруднился ответить", "rules"
    else:
        try:
            ev = llm_completeness(question, answer, state.get("vacancy") or {}, followups)
            complete, missing, follow_q, source = bool(ev.complete), ev.missing_aspect.strip(), ev.followup_question.strip(), "rules+llm"
        except Exception as exc:  # noqa: BLE001 - без LLM решаем по эвристике
            complete = not heur["too_short"] and heur["has_detail"]
            source = f"rules (LLM недоступна: {type(exc).__name__})"
        if heur["too_short"]:
            complete = False
            missing = missing or "; ".join(heur["reasons"])

    valve = (not complete) and n_follow >= MAX_FOLLOWUPS
    evaluation = {
        "index": int(state.get("current_q_idx") or 0) + 1,
        "answer": answer,
        "complete": complete,
        "missing_aspect": missing,
        "followup_question": follow_q,
        "heuristics": heur,
        "followups_so_far": n_follow,
        "skipped": skipped,
        "safety_valve": valve,
        "mode": source,
    }
    log = list(state.get("answer_evaluations") or []) + [evaluation]

    if complete or valve:
        entry = {
            "index": int(state.get("current_q_idx") or 0) + 1,
            "topic": current.get("topic"),
            "question": question,
            "answer": answer,
            "answer_parts": parts,
            "followups": followups,
            "clarified": bool(followups),
            "complete": bool(complete and not skipped),
            "skipped": skipped,
            "missing_aspect": "" if complete and not skipped else missing,
            "confidence": state.get("last_confidence"),
            "unintelligible": False,
            "retries": int(state.get("answer_retries") or 0),
            "hr_edited": bool(current.get("hr_edited")),
            "hr_added": bool(current.get("hr_added")),
        }
        if valve:
            entry["note"] = f"После {n_follow} уточнений ответ остаётся неполным: {missing}. Отмечено для HR."
        elif skipped:
            entry["note"] = "Кандидат затруднился ответить / попросил пропустить вопрос. Отмечено для HR."
        transcript = list(state.get("transcript") or []) + [entry]
        msg = (
            f"Ответ на вопрос №{entry['index']} "
            + ("полный" if complete and not skipped else ("пропущен кандидатом" if skipped else "неполный, лимит уточнений исчерпан"))
            + (f" (уточнений: {len(followups)})" if followups else "")
            + f" [{source}]."
        )
        _print_step("evaluate_answer", msg)
        updates = {
            "transcript": transcript,
            "answer_evaluations": log,
            "answer_parts": [],
            "followup_log": [],
            "followup_count": 0,
            "answer_retries": 0,
            "current_followup": "",
            "trace": _trace(state, "evaluate_answer", msg),
        }
        if state.get("pending_company_question"):
            updates.update(
                next_action=pending_question_action(state.get("pending_company_question") or ""),
                after_rag="advance_interview",
            )
        else:
            updates["next_action"] = "advance_interview"
        return updates

    follow_q = follow_q or _template_followup(question, missing)
    prev_fu = [str(f.get("question") or "").strip().lower() for f in state.get("followup_log") or []]
    if follow_q.strip().lower() in prev_fu:
        # не повторяем одно и то же уточнение дословно
        follow_q = _template_followup(question, missing or "какие именно действия вы выполняли и с каким результатом")
    msg = (
        f"Ответ на вопрос №{evaluation['index']} неполный: {missing or 'не хватает конкретики'}. "
        f"Уточнение {n_follow + 1} из максимум {MAX_FOLLOWUPS}: «{follow_q}» [{source}]."
    )
    _print_step("evaluate_answer", msg)
    updates = {
        "answer_evaluations": log,
        "current_followup": follow_q,
        "new_followup": True,
        "trace": _trace(state, "evaluate_answer", msg),
    }
    if state.get("pending_company_question"):
        updates.update(
            next_action=pending_question_action(state.get("pending_company_question") or ""),
            after_rag="ask_followup",
        )
    else:
        updates["next_action"] = "ask_followup"
    return updates


def route_after_evaluate(state: InterviewState) -> str:
    return state.get("next_action") or "advance_interview"


def ask_followup(state: InterviewState) -> dict:
    follow_q = state.get("current_followup") or ""
    n = int(state.get("followup_count") or 0)
    updates: dict = {"returning": False, "new_followup": False}
    if state.get("new_followup"):
        n += 1
        updates["followup_count"] = n
        updates["followup_log"] = list(state.get("followup_log") or []) + [{"question": follow_q, "answer": ""}]
        prefix = ""
    elif int(state.get("retry_count") or 0):
        prefix = (f"Не удалось разобрать ответ (уверенность распознавания {state.get('last_confidence')} "
                  f"ниже порога {ASR_THRESHOLD}). Повторю уточнение: ")
    else:
        prefix = "Возвращаемся к уточнению. "
    msg = f"{prefix}Уточнение №{n} к вопросу №{int(state.get('current_q_idx') or 0) + 1}: {follow_q}"
    _print_step("ask_followup", msg)
    updates["trace"] = _trace(state, "ask_followup", msg)
    updates["chat"] = _chat(state, "ai", f"{prefix}{follow_q}", "followup",
                            index=int(state.get("current_q_idx") or 0) + 1, followup_no=n)
    if _has_pending_turn({**state, **updates}):
        updates.update(next_action="process_answer", status="IN_PROGRESS")
    else:
        updates.update(next_action="wait", status="WAITING_FOR_ANSWER")
    return updates


def repeat_question(state: InterviewState) -> dict:
    msg = "Повтор вопроса по правилу BRULE-003."
    _print_step("repeat_question", msg)
    return {"next_action": "ask_followup" if state.get("current_followup") else "ask_question",
            "trace": _trace(state, "repeat_question", msg)}


def route_after_repeat(state: InterviewState) -> str:
    return state.get("next_action") or "ask_question"


def mark_unintelligible(state: InterviewState) -> dict:
    q_idx = int(state.get("current_q_idx") or 0)
    current_q = _current_question(state)
    conf = state.get("last_confidence")
    parts = list(state.get("answer_parts") or [])
    if parts:
        entry = {
            "index": q_idx + 1, "topic": current_q.get("topic"), "question": current_q.get("question"),
            "answer": " ".join(parts), "answer_parts": parts, "followups": state.get("followup_log") or [],
            "clarified": True, "complete": False, "confidence": conf, "unintelligible": False,
            "clarification_unintelligible": True, "retries": 1, "hr_edited": bool(current_q.get("hr_edited")),
            "note": "Ответ на уточнение не удалось разобрать после повтора (FR-009); сохранена разборчивая часть.",
        }
        text = "К сожалению, я снова не совсем разобрал ответ. Давайте продолжим со следующим вопросом, а этот фрагмент посмотрит коллега из HR."
    else:
        entry = {
            "index": q_idx + 1, "topic": current_q.get("topic"), "question": current_q.get("question"),
            "answer": "неразборчиво", "confidence": conf, "unintelligible": True, "retries": 1,
            "hr_edited": bool(current_q.get("hr_edited")),
            "note": "Предполагаемый текст вместо неразборчивого фрагмента не подставлялся (FR-009).",
        }
        text = "К сожалению, я снова не разобрал ответ. Давайте перейдём к следующему вопросу — коллега из HR посмотрит эту часть записи."
    transcript = list(state.get("transcript") or []) + [entry]
    msg = (f"Ответ на вопрос №{q_idx + 1} помечен как «неразборчиво» для проверки HR "
           f"(уверенность после повтора: {conf}). Исходный звук текстом не восстанавливался.")
    _print_step("mark_unintelligible", msg)
    return {
        "transcript": transcript, "retry_count": 0, "answer_parts": [], "followup_log": [],
        "followup_count": 0, "current_followup": "", "next_action": "advance_interview",
        "trace": _trace(state, "mark_unintelligible", msg),
        "chat": _chat(state, "system", text, "unintelligible"),
    }


def answer_clarification(state: InterviewState) -> dict:
    """Короткое пояснение, зачем задан текущий вопрос / что он значит — без документов компании."""
    question = (state.get("pending_company_question") or "").strip()
    vacancy = state.get("vacancy") or {}
    current = _current_question(state)
    follow = (state.get("current_followup") or "").strip()
    after = state.get("after_rag") or "wait"
    reask = follow or (current.get("question") or "")
    should_reask = after not in {"advance_interview", "post_qa_prompt", "generate_reports"}
    title = vacancy.get("title") or "этой позиции"
    system = (
        "Ты — AI-HR и сейчас разговариваешь с кандидатом. Кандидат задал уточняющий вопрос "
        "про смысл текущего вопроса интервью (зачем спрашиваем, что имеется в виду, можно ли конкретнее). "
        "Ответь напрямую, тепло и естественно, от первого лица («мы», «нам», «на этой позиции»), "
        "одним-двумя предложениями: зачем этот опыт или навык важен именно для ЭТОЙ вакансии "
        "или что именно мы хотим услышать. "
        "Не оценивай кандидата, не подсказывай «правильный» ответ, не ссылайся на документы компании, "
        "не пиши в третьем лице («Вопрос кандидата не соответствует…»), не говори "
        "«вопрос будет передан HR-специалисту» и не упоминай другие должности. "
        + (
            "В конце того же сообщения мягко повтори текущий вопрос интервью (или уточнение), "
            "чтобы кандидат мог на него ответить."
            if should_reask else
            "Текущий вопрос уже отработан — не повторяй его, просто коротко ответь."
        )
    )
    user = (
        f"Вакансия: {_vacancy_line(vacancy)}\n"
        f"Текущий вопрос интервью: {current.get('question') or '—'}\n"
        + (f"Текущее уточнение: {follow}\n" if follow else "")
        + f"Вопрос кандидата: {question}"
    )
    try:
        answer = chat_text(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3, max_tokens=280, seed=23,
        ).strip()
    except Exception:
        answer = ""
    if not answer:
        answer = (
            f"Нам важно это понять, потому что на позиции «{title}» такой опыт напрямую связан с задачами роли."
            + (f" Расскажите, пожалуйста: {reask}" if should_reask and reask else "")
        )
    elif should_reask and reask and reask.rstrip("?").lower() not in answer.lower():
        answer = answer.rstrip() + (" " if answer.endswith((".", "!", "…")) else ". ") + reask
    updates: dict = {"pending_company_question": "", "after_rag": "", "returning": False}
    if after == "ask_followup" and state.get("new_followup"):
        n = int(state.get("followup_count") or 0) + 1
        updates.update(
            followup_count=n,
            followup_log=list(state.get("followup_log") or []) + [{"question": follow, "answer": ""}],
            new_followup=False,
        )
    if should_reask:
        if _has_pending_turn({**state, **updates}):
            updates.update(next_action="process_answer", status="IN_PROGRESS")
        else:
            updates.update(next_action="wait", status="WAITING_FOR_ANSWER")
    else:
        updates["next_action"] = after
    msg = f"Пояснение мета-вопроса «{question}» (без RAG). Ответ агента: {answer}"
    _print_step("answer_clarification", msg)
    updates["trace"] = _trace(state, "answer_clarification", msg)
    updates["chat"] = _chat(state, "ai", answer, "clarification")
    return updates


def route_after_clarification(state: InterviewState) -> str:
    return state.get("next_action") or "wait"


def answer_rag(state: InterviewState) -> dict:
    question = (state.get("pending_company_question") or "").strip()
    docs = retrieve_kb(question, k=2)
    fragments = "\n\n".join(f"Документ: «{d['title']}», версия {d['version']}\n{d['text']}" for d in docs)
    current = _current_question(state)
    vacancy = state.get("vacancy") or {}
    title = vacancy.get("title") or ""
    phase = "после интервью" if state.get("status") == "POST_INTERVIEW_QA" or state.get("after_rag") == "post_qa_prompt" else "во время интервью"
    system = (
        "Ты — AI-HR и сейчас разговариваешь с кандидатом. Ответь ему напрямую, тепло и по-русски, "
        "от первого лица («Мы…», «У нас…», «На этой позиции…»), кратко (2–4 предложения). "
        "Опирайся только на переданные фрагменты документов компании. "
        f"Текущая вакансия кандидата — «{title or 'не указана'}». "
        "Условия, которые во фрагментах даны для всех сотрудников или без привязки к должности "
        "(ДМС, график, этапы найма, испытательный срок), применяй и к этой вакансии. "
        "Не переноси на неё вилку оклада, название или условия, явно указанные для ДРУГОЙ должности "
        "(например, не называй «специалиста по учёту и документообороту», если вакансия другая). "
        "Если по заданному вопросу во фрагментах нет ответа, честно скажи: "
        "«В наших документах этого нет, я передам вопрос коллегам из HR». "
        "Не добавляй эту фразу, если ты уже дал конкретный ответ по фрагментам. "
        "Никогда не пиши в третьем лице («Вопрос кандидата не соответствует целям интервью…»), "
        "не рассуждай о целях интервью и не цитируй корпоративные критерии оценки. "
        "Не вставляй в ответ названия и версии документов — источники будут показаны отдельно HR. "
        "Не выдумывай условия, не сообщай кадровое решение и не обещай оффер."
    )
    user = (
        f"Этап: {phase}.\n"
        f"Текущая вакансия: {_vacancy_line(vacancy)}\n"
        + (f"Текущий вопрос интервью: {current.get('question')}\n" if phase == "во время интервью" and current else "")
        + f"Вопрос кандидата: {question}\n\nРазрешённые фрагменты:\n{fragments}"
    )
    answer = chat_text([{"role": "system", "content": system}, {"role": "user", "content": user}],
                       temperature=0.2, max_tokens=400, seed=21)
    spoken = re.sub(r"(?:\n\s*)*(?:источник(?:и|а)?|документы?)\s*[:—].*$", "", answer, flags=re.I | re.S).strip() or answer
    sources = [f"«{d['title']}», {d['version']}" for d in docs]
    log = list(state.get("rag_qa_log") or []) + [{
        "question": question, "answer": answer, "spoken": spoken, "sources": sources, "phase": phase,
        "documents": [{"title": d["title"], "version": d["version"], "score": d.get("score")} for d in docs],
    }]
    msg = f"Вопрос кандидата ({phase}): «{question}». Источники: {', '.join(sources)}.\nОтвет агента: {answer}"
    _print_step("answer_rag", msg)
    after = state.get("after_rag") or "advance_interview"
    return {
        "rag_qa_log": log, "pending_company_question": "", "next_action": after, "after_rag": "",
        "trace": _trace(state, "answer_rag", msg),
        "chat": _chat(state, "ai", spoken, "rag_answer", sources=sources),
    }


def route_after_rag(state: InterviewState) -> str:
    return state.get("next_action") or "advance_interview"


def advance_interview(state: InterviewState) -> dict:
    nxt = int(state.get("current_q_idx") or 0) + 1
    total = len(state.get("questions") or [])
    if nxt < total:
        msg, action = f"Переходим к вопросу №{nxt + 1} из {total}.", "ask_question"
    else:
        msg, action = f"Все {total} вопросов сценария отвечены. Переходим к резюме интервью и вопросам кандидата.", "post_interview_summary"
    _print_step("advance_interview", msg)
    return {"current_q_idx": nxt, "retry_count": 0, "next_action": action, "status": "IN_PROGRESS",
            "trace": _trace(state, "advance_interview", msg)}


def route_after_advance(state: InterviewState) -> str:
    return state.get("next_action") or "post_interview_summary"


class InterviewSummary(BaseModel):
    topics: List[str]
    takeaways: List[str]


def post_interview_summary(state: InterviewState) -> dict:
    """Краткое резюме для кандидата (без оценок) + приглашение задать вопросы."""
    transcript = list(state.get("transcript") or [])
    rows = "\n".join(
        f"- [{r.get('topic')}] Вопрос: {r.get('question')} | Ответ: {r.get('answer')}" for r in transcript
    )
    system = (
        "Ты — AI-HR. Составь для кандидата краткое резюме прошедшего интервью: темы и 2–4 ключевых тезиса из ЕГО ответов. "
        "Без оценок, баллов и кадровых выводов, нейтрально, по-русски: только то, что кандидат рассказал, "
        "без указания недостатков и того, чего он НЕ сказал. "
        "Отвечай только JSON: {\"topics\": [str], \"takeaways\": [str]}."
    )
    try:
        s = chat_json(InterviewSummary, system, f"Интервью:\n{rows}", temperature=0.2, seed=61)
        topics, takeaways = s.topics, s.takeaways
    except Exception:  # noqa: BLE001
        topics = [str(r.get("topic")) for r in transcript]
        takeaways = [f"{r.get('topic')}: {str(r.get('answer'))[:120]}" for r in transcript if not r.get("unintelligible")]
    clar = sum(1 for r in transcript if r.get("clarified"))
    text = (
        "Спасибо, основные вопросы интервью закончились. Краткое резюме нашей беседы:\n"
        f"• Темы: {', '.join(topics)}.\n"
        + "".join(f"• {t}\n" for t in takeaways)
        + (f"• По {clar} вопрос(ам) мы дополнительно уточняли детали.\n" if clar else "")
        + "\nЕсть ли у вас вопросы по вакансии, команде или условиям работы? "
        "Если вопросов нет, напишите «нет» или нажмите «Вопросов нет, завершить»."
    )
    summary = {"topics": topics, "takeaways": takeaways, "clarified_questions": clar, "answered": len(transcript)}
    msg = f"Резюме интервью отправлено кандидату ({len(takeaways)} тезисов). Фаза POST_INTERVIEW_QA: ждём вопросы кандидата."
    _print_step("post_interview_summary", msg)
    updates = {
        "interview_summary": summary, "phase": "post_interview_qa",
        "trace": _trace(state, "post_interview_summary", msg),
        "chat": _chat(state, "ai", text, "summary"),
    }
    if _has_pending_turn({**state, **updates}):
        updates.update(status="POST_INTERVIEW_QA", next_action="candidate_qa")
    else:
        updates.update(status="POST_INTERVIEW_QA", next_action="wait")
    return updates


def route_after_summary(state: InterviewState) -> str:
    return "candidate_qa" if state.get("next_action") == "candidate_qa" else "wait"


def candidate_qa(state: InterviewState) -> dict:
    """Открытый цикл вопросов кандидата после интервью — без лимита."""
    turns = list(state.get("simulated_turns") or [])
    turn_idx = int(state.get("turn_idx") or 0)
    if turn_idx >= len(turns):
        return {"status": "POST_INTERVIEW_QA", "next_action": "wait",
                "trace": _trace(state, "candidate_qa", "Ожидаем вопросы кандидата.")}
    turn = turns[turn_idx]
    text = str(turn.get("text") or turn.get("company_question") or "").strip()
    chat = _chat(state, "candidate", text, "post_question")
    base = {"turn_idx": turn_idx + 1, "chat": chat}
    if turn.get("finish") or is_no_more_questions(text):
        msg = f"Кандидат завершил вопросы: «{text}». Формируем отчёты."
        _print_step("candidate_qa", msg)
        return {**base, "status": "IN_PROGRESS", "next_action": "generate_reports",
                "trace": _trace(state, "candidate_qa", msg)}
    n = len([r for r in state.get("rag_qa_log") or [] if r.get("phase") == "после интервью"]) + 1
    msg = f"Вопрос кандидата после интервью №{n}: «{text}» → RAG."
    _print_step("candidate_qa", msg)
    return {**base, "pending_company_question": text, "after_rag": "post_qa_prompt",
            "status": "POST_INTERVIEW_QA", "next_action": "answer_rag",
            "trace": _trace(state, "candidate_qa", msg)}


def route_after_candidate_qa(state: InterviewState) -> str:
    return state.get("next_action") or "wait"


def post_qa_prompt(state: InterviewState) -> dict:
    text = "Остались ли у вас ещё вопросы? Если нет — напишите «нет» или нажмите «Вопросов нет, завершить»."
    updates = {"chat": _chat(state, "ai", text, "invite_more"), "status": "POST_INTERVIEW_QA",
               "trace": _trace(state, "post_qa_prompt", "Спрашиваем, есть ли ещё вопросы.")}
    updates["next_action"] = "candidate_qa" if _has_pending_turn({**state, **updates}) else "wait"
    return updates


def generate_reports(state: InterviewState) -> dict:
    transcript = list(state.get("transcript") or [])
    unintel = [
        f"Вопрос №{row['index']} ({row.get('topic')}): «{row.get('question')}»"
        for row in transcript
        if row.get("unintelligible")
    ]
    stopped = (state.get("status") or "") == "STOP_REQUESTED"
    incomplete = [
        f"Вопрос №{row['index']} ({row.get('topic')}): {row.get('missing_aspect') or 'неполный ответ'}"
        for row in transcript
        if not row.get("unintelligible") and row.get("complete") is False
    ]
    vacancy = state["vacancy"]
    payload = {
        "vacancy": vacancy,
        "candidate_name": state.get("candidate_name"),
        "transcript": transcript,
        "rag_qa": state.get("rag_qa_log") or [],
        "unintelligible": unintel,
        "incomplete_answers": incomplete,
        "stopped_by_hr": stopped,
    }
    system = (
        "Ты — модуль отчётов агента AI-HR. Оцени первичное интервью только по транскрипции, "
        "резюме и критериям вакансии. Не принимай кадровое решение и не рекомендуй нанять или отказать. "
        "Отвечай только валидным JSON без markdown. "
        "Схема: {\"technical_skills\": 0-100, \"communication\": 0-100, \"vacancy_fit\": 0-100, "
        "\"overall\": 0-100, \"strengths\": [str], \"risks\": [str], "
        "\"unintelligible_flags\": [str], \"summary\": str, \"justification\": str}. "
        "Если ответ помечен как «неразборчиво», не додумывай его текст; укажи это в unintelligible_flags и risks."
    )
    user = (
        f"Вакансия: {vacancy['title']} в {vacancy['company']}.\n"
        f"Требования: {'; '.join(vacancy['requirements'])}.\n"
        f"Кандидат: {state.get('candidate_name')}.\n"
        f"Данные интервью (JSON):\n{payload}"
    )
    scores = chat_json(InterviewScores, system, user, temperature=0.2, seed=31)
    score_map = {
        "Технические навыки": scores.technical_skills,
        "Коммуникация": scores.communication,
        "Соответствие вакансии": scores.vacancy_fit,
        "Итоговый балл": scores.overall,
    }
    if unintel or stopped:
        status = "COMPLETED_WITH_GAPS" if unintel else "STOPPED_BY_HR"
        status_label = "завершено с пробелами" if unintel else "завершено досрочно по команде HR"
    else:
        status = "COMPLETED"
        status_label = "завершено"
    hr = {
        "title": "HR-отчёт по первичному AI-интервью",
        "session_id": state.get("session_id"),
        "candidate": state.get("candidate_name"),
        "candidate_id": state.get("candidate_id"),
        "vacancy": vacancy.get("title"),
        "company": vacancy.get("company"),
        "consent": state.get("consent_meta") or {},
        "questions_and_answers": transcript,
        "rag_qa": state.get("rag_qa_log") or [],
        "scores": score_map,
        "strengths": scores.strengths,
        "risks": scores.risks,
        "unintelligible_flags": unintel or scores.unintelligible_flags,
        "summary": scores.summary,
        "justification": scores.justification,
        "question_validation": state.get("validation_summary") or {},
        "answer_completeness": {
            "answered": len(transcript),
            "complete": sum(1 for r in transcript if r.get("complete")),
            "clarified": sum(1 for r in transcript if r.get("clarified")),
            "followups_total": sum(len(r.get("followups") or []) for r in transcript),
            "incomplete_or_skipped": incomplete,
            "evaluations": state.get("answer_evaluations") or [],
        },
        "post_interview_qa": [r for r in state.get("rag_qa_log") or [] if r.get("phase") == "после интервью"],
        "interview_summary_for_candidate": state.get("interview_summary") or {},
        "hitl": True,
        "hitl_note": "Отчёт готов к проверке HR (UC-REVIEW-01). Кадровое решение без контроля человека не формируется.",
    }
    topics_covered = []
    for q in state.get("questions") or []:
        row = next((t for t in transcript if t.get("question") == q.get("question")), None)
        if row and row.get("unintelligible"):
            topics_covered.append(f"{q.get('topic')}: неразборчиво")
        elif row and row.get("skipped"):
            topics_covered.append(f"{q.get('topic')}: кандидат затруднился ответить")
        elif row and row.get("complete") is False:
            topics_covered.append(f"{q.get('topic')}: ответ неполный после уточнений")
        elif row and row.get("clarified"):
            topics_covered.append(f"{q.get('topic')}: получен полный ответ после уточнений ({len(row.get('followups') or [])})")
        elif row:
            topics_covered.append(f"{q.get('topic')}: получен полный ответ")
        else:
            topics_covered.append(f"{q.get('topic')}: не задавался")
    mgmt = {
        "title": "Управленческий отчёт",
        "session_id": state.get("session_id"),
        "status": status_label,
        "topics_covered": topics_covered,
        "incompleteness_reasons": unintel + incomplete,
        "candidate_questions_after_interview": len([r for r in state.get("rag_qa_log") or [] if r.get("phase") == "после интервью"]),
        "needs_hr_review": True,
        "technical_issues": ([f"Низкая уверенность ASR, ответ помечен «неразборчиво»: {x}" for x in unintel] if unintel else []),
        "scores_overview": score_map,
        "hitl_note": "Отчёт готов к проверке HR (UC-REVIEW-01). Кадровое решение без контроля человека не формируется.",
    }
    msg = (
        f"Отчёты сформированы. Статус: {status}. "
        f"Баллы: техн. {scores.technical_skills}, коммуникация {scores.communication}, "
        f"соответствие {scores.vacancy_fit}, итого {scores.overall}."
    )
    _print_step("generate_reports", msg)
    final_text = (
        "Интервью остановлено HR-специалистом. Спасибо за уделённое время!"
        if stopped else
        "Спасибо за беседу и вопросы! Первичное интервью завершено. Результаты проверит HR-специалист "
        "и свяжется с вами — решение о следующем этапе принимает человек, а не AI."
    )
    return {
        "hr_report": hr,
        "management_report": mgmt,
        "status": status,
        "next_action": "",
        "trace": _trace(state, "generate_reports", msg),
        "chat": _chat(state, "ai", final_text, "finished"),
    }


def _wait_node(state: InterviewState) -> dict:
    return {}


def route_from_start(state: InterviewState) -> str:
    status = state.get("status") or "NEW"
    if status in ("NEW", ""):
        return "intake"
    if status in ("PREPARED", "AWAITING_CONSENT"):
        return "check_consent"
    if status == "WAITING_FOR_ANSWER" and _has_pending_turn(state):
        return "process_answer"
    if status == "POST_INTERVIEW_QA" and _has_pending_turn(state):
        return "candidate_qa"
    if status in ("STOP_REQUESTED", "FINISH_REQUESTED"):
        return "generate_reports"
    return "wait"


def build_graph():
    graph = StateGraph(InterviewState)
    for name, fn in [
        ("intake", intake), ("prepare_interview", prepare_interview), ("validate_questions", validate_questions),
        ("check_consent", check_consent), ("close_no_consent", close_no_consent), ("ask_question", ask_question),
        ("process_answer", process_answer), ("evaluate_answer", evaluate_answer), ("ask_followup", ask_followup),
        ("repeat_question", repeat_question), ("mark_unintelligible", mark_unintelligible),
        ("answer_clarification", answer_clarification), ("answer_rag", answer_rag),
        ("advance_interview", advance_interview), ("post_interview_summary", post_interview_summary),
        ("candidate_qa", candidate_qa), ("post_qa_prompt", post_qa_prompt), ("generate_reports", generate_reports),
        ("wait", _wait_node),
    ]:
        graph.add_node(name, fn)

    graph.add_conditional_edges(START, route_from_start, {
        "intake": "intake", "check_consent": "check_consent", "process_answer": "process_answer",
        "candidate_qa": "candidate_qa", "generate_reports": "generate_reports", "wait": "wait",
    })
    graph.add_conditional_edges(
        "intake",
        lambda s: "close_no_consent" if s.get("status") == "REJECTED_RESUME" else "check_consent",
        {"check_consent": "check_consent", "close_no_consent": "close_no_consent"},
    )
    graph.add_conditional_edges("check_consent", route_after_consent, {
        "prepare_interview": "prepare_interview", "close_no_consent": "close_no_consent", "wait": "wait",
    })
    graph.add_edge("prepare_interview", "validate_questions")
    graph.add_edge("validate_questions", "ask_question")
    graph.add_edge("close_no_consent", END)
    graph.add_conditional_edges("ask_question", route_after_ask, {
        "process_answer": "process_answer", "post_interview_summary": "post_interview_summary",
        "generate_reports": "generate_reports", "wait": "wait",
    })
    graph.add_conditional_edges("process_answer", route_after_answer, {
        "evaluate_answer": "evaluate_answer", "repeat_question": "repeat_question",
        "mark_unintelligible": "mark_unintelligible", "answer_rag": "answer_rag",
        "answer_clarification": "answer_clarification", "wait": "wait",
    })
    graph.add_conditional_edges("evaluate_answer", route_after_evaluate, {
        "ask_followup": "ask_followup", "answer_rag": "answer_rag",
        "answer_clarification": "answer_clarification", "advance_interview": "advance_interview",
    })
    graph.add_conditional_edges("ask_followup", lambda s: s.get("next_action") or "wait", {
        "process_answer": "process_answer", "wait": "wait",
    })
    graph.add_conditional_edges("repeat_question", route_after_repeat, {
        "ask_question": "ask_question", "ask_followup": "ask_followup",
    })
    graph.add_edge("mark_unintelligible", "advance_interview")
    graph.add_conditional_edges("answer_clarification", route_after_clarification, {
        "ask_question": "ask_question", "ask_followup": "ask_followup",
        "advance_interview": "advance_interview", "post_qa_prompt": "post_qa_prompt",
        "process_answer": "process_answer", "wait": "wait",
    })
    graph.add_conditional_edges("answer_rag", route_after_rag, {
        "ask_question": "ask_question", "ask_followup": "ask_followup",
        "advance_interview": "advance_interview", "post_qa_prompt": "post_qa_prompt",
    })
    graph.add_conditional_edges("advance_interview", route_after_advance, {
        "ask_question": "ask_question", "post_interview_summary": "post_interview_summary",
    })
    graph.add_conditional_edges("post_interview_summary", route_after_summary, {
        "candidate_qa": "candidate_qa", "wait": "wait",
    })
    graph.add_conditional_edges("candidate_qa", route_after_candidate_qa, {
        "answer_rag": "answer_rag", "generate_reports": "generate_reports", "wait": "wait",
    })
    graph.add_conditional_edges("post_qa_prompt", lambda s: s.get("next_action") or "wait", {
        "candidate_qa": "candidate_qa", "wait": "wait",
    })
    graph.add_edge("generate_reports", END)
    graph.add_edge("wait", END)
    return graph.compile()


def _run_config(state: dict) -> dict:
    """Лимит шагов LangGraph зависит от числа необработанных реплик — искусственного потолка нет.

    На одну реплику кандидата приходится не больше ~8 узлов (ответ → оценка → RAG → уточнение/следующий вопрос),
    поэтому берём с большим запасом 60 + 20 × (реплики) + 15 × (вопросы сценария).
    """
    pending = max(0, len(state.get("simulated_turns") or []) - int(state.get("turn_idx") or 0))
    return {"recursion_limit": 60 + 20 * pending + 15 * len(state.get("questions") or [])}


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def start_session(
    *,
    session_id: str,
    resume: str,
    vacancy: dict | None = None,
    candidate_id: int | None = None,
    candidate_name: str = "",
    consent_given: bool | None = None,
    simulated_turns: list | None = None,
    hr_live_edits: dict | None = None,
) -> dict:
    state = make_initial_state(
        session_id=session_id,
        resume=resume,
        vacancy=vacancy,
        candidate_id=candidate_id,
        candidate_name=candidate_name,
        consent_given=consent_given,
        simulated_turns=simulated_turns,
        hr_live_edits=hr_live_edits,
    )
    return get_graph().invoke(state, config=_run_config(state))


def submit_consent(state: dict, given: bool) -> dict:
    nxt = dict(state)
    nxt["consent_given"] = bool(given)
    nxt["status"] = "AWAITING_CONSENT"
    return get_graph().invoke(nxt, config=_run_config(nxt))


def submit_answer(state: dict, text: str, confidence: float, company_question: str = "") -> dict:
    nxt = dict(state)
    turns = list(nxt.get("simulated_turns") or [])
    turns.append({
        "text": text,
        "confidence": float(confidence),
        "company_question": company_question or "",
    })
    nxt["simulated_turns"] = turns
    if nxt.get("status") not in ("WAITING_FOR_ANSWER", "POST_INTERVIEW_QA"):
        nxt["status"] = "WAITING_FOR_ANSWER"
    return get_graph().invoke(nxt, config=_run_config(nxt))


def finish_candidate_qa(state: dict) -> dict:
    """Кнопка «Вопросов нет, завершить» в фазе POST_INTERVIEW_QA."""
    nxt = dict(state)
    nxt["chat"] = _chat(nxt, "candidate", "Вопросов нет, завершить интервью.", "post_question")
    nxt["trace"] = _trace(nxt, "candidate_qa", "Кандидат нажал «Вопросов нет, завершить». Формируем отчёты.")
    nxt["status"] = "FINISH_REQUESTED"
    return get_graph().invoke(nxt, config=_run_config(nxt))


def add_hr_question(state: dict, question: str, topic: str = "вопрос HR") -> dict:
    """HR добавляет новый вопрос в конец сценария; интервью не закончится, пока на него не ответят."""
    nxt = dict(state)
    res = rule_check(question, nxt.get("vacancy"), nxt.get("resume") or "", [q.get("question") for q in nxt.get("questions") or []])
    log = list(nxt.get("hr_edit_log") or [])
    entry = {"time": _now(), "index": len(nxt.get("questions") or []) + 1, "question": question, "added": True,
             "applied": bool(res["compliance_ok"]), "valid": res["valid"], "score": res["score"],
             "issues": res["issues"], "compliance_ok": res["compliance_ok"]}
    log.append(entry)
    nxt["hr_edit_log"] = log
    if not res["compliance_ok"]:
        nxt["trace"] = _trace(nxt, "hr_edit", f"Новый вопрос HR отклонён валидатором: {'; '.join(res['issues'])}")
        return nxt
    nxt["questions"] = list(nxt.get("questions") or []) + [{
        "topic": topic, "question": question, "hr_added": True, "validated": True,
        "validation_valid": res["valid"], "validation_score": res["score"],
    }]
    nxt["trace"] = _trace(nxt, "hr_edit", f"HR добавил вопрос №{entry['index']}: «{question}» (балл правил {res['score']}).")
    return nxt


def apply_hr_edit(state: dict, index: int, question: str, validate: bool = True) -> dict:
    """FR-021: правка HR. Перед применением правка проходит быстрые правила валидатора;
    дискриминационная формулировка (нарушение комплаенса) не применяется."""
    nxt = dict(state)
    log = list(nxt.get("hr_edit_log") or [])
    entry = {"time": _now(), "index": int(index) + 1, "question": question, "applied": True}
    if validate:
        res = rule_check(question, nxt.get("vacancy"), nxt.get("resume") or "")
        entry.update(valid=res["valid"], score=res["score"], issues=res["issues"], compliance_ok=res["compliance_ok"])
        if not res["compliance_ok"]:
            entry["applied"] = False
            log.append(entry)
            nxt["hr_edit_log"] = log
            nxt["question_validation"] = list(nxt.get("question_validation") or []) + [{
                "index": int(index) + 1, "topic": "правка HR", "question": question, "valid": False,
                "score": res["score"], "issues": res["issues"], "improved_question": None,
                "compliance_ok": False, "relevance": res["relevance"], "mode": "rules",
                "steps": ["RULES: правка HR отклонена — нарушение комплаенса"], "final_question": None,
                "source": "hr_edit_rejected",
            }]
            nxt["trace"] = _trace(nxt, "hr_edit", f"Правка HR вопроса №{int(index) + 1} отклонена валидатором: {'; '.join(res['issues'])}")
            return nxt
    edits = _edits_map(nxt.get("hr_live_edits"))
    edits[int(index)] = question
    nxt["hr_live_edits"] = edits
    log.append(entry)
    nxt["hr_edit_log"] = log
    return nxt


def stop_by_hr(state: dict) -> dict:
    nxt = dict(state)
    nxt["status"] = "STOP_REQUESTED"
    return get_graph().invoke(nxt, config=_run_config(nxt))


def record_hitl(state: dict, decision: str, comment: str = "") -> dict:
    nxt = dict(state)
    hr = dict(nxt.get("hr_report") or {})
    mgmt = dict(nxt.get("management_report") or {})
    entry = {
        "decision": decision,
        "comment": comment,
        "timestamp": _now(),
        "recorded_by": "HR",
    }
    hr["hitl"] = True
    hr["hitl_decision"] = entry
    mgmt["hitl_decision"] = entry
    nxt["hr_report"] = hr
    nxt["management_report"] = mgmt
    msg = f"HR зафиксировал решение (HITL): {decision}."
    _print_step("hitl", msg)
    nxt["trace"] = _trace(nxt, "hitl", msg)
    return nxt


def public_view(state: dict) -> dict:
    """Компактное состояние для веб-API и печати в ноутбуке."""
    questions = state.get("questions") or []
    q_idx = int(state.get("current_q_idx") or 0)
    current = questions[q_idx] if q_idx < len(questions) and state.get("status") in {"IN_PROGRESS", "WAITING_FOR_ANSWER"} else None
    return {
        "session_id": state.get("session_id"),
        "status": state.get("status"),
        "candidate_id": state.get("candidate_id"),
        "candidate_name": state.get("candidate_name"),
        "vacancy": state.get("vacancy"),
        "consent_given": state.get("consent_given"),
        "consent_meta": state.get("consent_meta") or {},
        "questions": questions,
        "current_q_idx": q_idx,
        "current_question": current,
        "retry_count": state.get("retry_count") or 0,
        "transcript": state.get("transcript") or [],
        "rag_qa_log": state.get("rag_qa_log") or [],
        "hr_edits_applied": state.get("hr_edits_applied") or [],
        "hr_live_edits": state.get("hr_live_edits") or {},
        "hr_report": state.get("hr_report") or {},
        "management_report": state.get("management_report") or {},
        "trace": state.get("trace") or [],
        "question_validation": state.get("question_validation") or [],
        "validation_summary": state.get("validation_summary") or {},
        "chat": state.get("chat") or [],
        "hr_edit_log": state.get("hr_edit_log") or [],
        "current_followup": state.get("current_followup") or "",
        "followup_count": state.get("followup_count") or 0,
        "answer_evaluations": state.get("answer_evaluations") or [],
        "interview_summary": state.get("interview_summary") or {},
        "phase": state.get("phase") or "",
    }


def print_full(title: str, result: dict) -> None:
    import json

    view = public_view(result)
    print("=" * 78)
    print(title)
    print("=" * 78)
    print(f"Статус сессии: {view['status']}")
    print(f"Кандидат: {view['candidate_name']}")
    print(f"Сессия: {view['session_id']}")
    print()
    print("--- Согласие ---")
    print(json.dumps(view["consent_meta"], ensure_ascii=False, indent=2) or "—")
    print()
    print("--- Вопросы сценария ---")
    for i, q in enumerate(view["questions"] or [], 1):
        mark = " (правка HR)" if q.get("hr_edited") else ""
        print(f"{i}. [{q.get('topic')}]{mark} {q.get('question')}")
        if q.get("original_question"):
            print(f"   исходный текст до правки: {q.get('original_question')}")
    print()
    print("--- Валидация вопросов (ML-HW14 → ML-HW15) ---")
    if not view["question_validation"]:
        print("Валидация не выполнялась (вопросы не генерировались).")
    else:
        print(json.dumps(view["validation_summary"], ensure_ascii=False, indent=2))
        for row in view["question_validation"]:
            mark = "OK" if row.get("valid") else "ИСПРАВЛЕН"
            print(f"№{row.get('index')} [{row.get('topic')}] {mark}, балл {row.get('score')}, режим {row.get('mode')}")
            print(f"   исходный: {row.get('question')}")
            if row.get("improved_question"):
                print(f"   итоговый: {row.get('improved_question')}")
            for issue in row.get("issues") or []:
                print(f"   - {issue}")
            for step in row.get("steps") or []:
                print(f"   · {step}")
    print()
    print("--- Оценка полноты ответов (evaluate_answer) ---")
    if not view["answer_evaluations"]:
        print("Ответов не было.")
    for ev in view["answer_evaluations"]:
        verdict = "полный" if ev.get("complete") else ("пропуск" if ev.get("skipped") else "НЕПОЛНЫЙ")
        print(f"Вопрос №{ev.get('index')}: {verdict} [{ev.get('mode')}], уточнений до оценки: {ev.get('followups_so_far')}"
              + (", сработал предохранитель" if ev.get("safety_valve") else ""))
        print(f"   ответ: {ev.get('answer')}")
        if not ev.get("complete"):
            print(f"   не хватает: {ev.get('missing_aspect')}")
            if ev.get("followup_question"):
                print(f"   уточнение: {ev.get('followup_question')}")
    print()
    print("--- Резюме для кандидата (POST_INTERVIEW_QA) ---")
    print(json.dumps(view["interview_summary"], ensure_ascii=False, indent=2) if view["interview_summary"] else "—")
    print()
    print("--- Трассировка узлов ---")
    for i, item in enumerate(view["trace"] or [], 1):
        print(f"{i:02d}. [{item.get('time')}] {item.get('node')}: {item.get('message')}")
    print()
    print("--- Транскрипция ---")
    if not view["transcript"]:
        print("Записи и ответов нет.")
    else:
        print(json.dumps(view["transcript"], ensure_ascii=False, indent=2))
    print()
    print("--- Вопросы кандидата и ответы RAG ---")
    if not view["rag_qa_log"]:
        print("Вопросов о компании не было.")
    else:
        print(json.dumps(view["rag_qa_log"], ensure_ascii=False, indent=2))
    print()
    print("--- HR-отчёт ---")
    print(json.dumps(view["hr_report"], ensure_ascii=False, indent=2))
    print()
    print("--- Управленческий отчёт ---")
    print(json.dumps(view["management_report"], ensure_ascii=False, indent=2))
    print("=" * 78)
