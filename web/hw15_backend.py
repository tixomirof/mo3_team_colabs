"""FastAPI-роутер AI-HR: то же LangGraph-ядро, что и в ноутбуке 15-й лабы.

Изменения (ML-HW15 v2):
* поиск кандидатов идёт по ПОЛНОМУ корпусу ML-HW11 (400 резюме) через BM25
  по основам слов, без подмешивания текста вакансии к запросу и без
  зависимости от ML-HW10 / HuggingFace (причина нерелевантной выдачи и 500);
* чат от лица соискателя: `/sessions/{sid}/message` сам различает ответ на
  вопрос интервью и вопрос о компании (RAG);
* вопросы после согласия генерируются и проверяются валидатором ML-HW14 → 15;
* HR-инструменты (правки FR-021, валидация, отчёты, HITL) — отдельные ручки.
"""

from __future__ import annotations

import logging
import os
import sys
import traceback
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

_HW15_CANDIDATES = [
    Path(os.getenv("HW15_DIR") or ""),
    Path(os.getenv("REPO_ROOT") or os.getenv("HW11_REPO_DIR") or "") / "labs" / "ML-HW15",
    Path(__file__).resolve().parents[1] / "labs" / "ML-HW15",
]
HW15 = next((p for p in _HW15_CANDIDATES if str(p) not in ("", ".") and (p / "aihr_graph.py").is_file()), None)
if HW15 is None:
    HW15 = Path(__file__).resolve().parents[1] / "labs" / "ML-HW15"
if str(HW15) not in sys.path:
    sys.path.insert(0, str(HW15))

from aihr_graph import (  # noqa: E402
    ASR_THRESHOLD,
    add_hr_question,
    apply_hr_edit,
    finish_candidate_qa,
    get_graph,
    looks_like_company_question,
    public_view,
    record_hitl,
    start_session,
    stop_by_hr,
    submit_answer,
    submit_consent,
)
from corpus import corpus_stats, get_candidate, load_corpus, preview, search as corpus_search  # noqa: E402
from llm import MODEL_NAME, NUM_CTX, STATS as LLM_STATS  # noqa: E402
from question_validator import validate_question  # noqa: E402
from reports import report_json, report_markdown  # noqa: E402
from vacancies import VACANCIES, custom_vacancy, get_vacancy  # noqa: E402

router = APIRouter(prefix="/api/aihr", tags=["aihr"])
_SESSIONS: dict[str, dict] = {}
FINISHED = {"CLOSED_NO_CONSENT", "COMPLETED", "COMPLETED_WITH_GAPS", "STOPPED_BY_HR", "REJECTED_RESUME"}
ACTIVE = {"WAITING_FOR_ANSWER", "POST_INTERVIEW_QA"}  # интервью и фаза вопросов кандидата — без лимита ходов


log = logging.getLogger("hw15.backend")


def _safe(action: str, fn, *args, **kwargs):
    """Любая непредвиденная ошибка графа/LLM → структурированный JSON, а не «Internal Server Error».

    Состояние сессии в _SESSIONS не меняется (присваивание делается только после успешного вызова),
    поэтому кандидат может повторить отправку.
    """
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        log.error("AI-HR: ошибка в действии «%s»\n%s", action, traceback.format_exc())
        name = type(exc).__name__
        text = str(exc)
        llm_problem = any(k in (name + text) for k in ("Ollama", "requests", "Connection", "Timeout", "context size", "JSON"))
        if "exceeds the available context size" in text:
            hint = "Текст оказался слишком длинным для контекста модели (4096 токенов) — отправьте его короче."
        elif llm_problem:
            hint = "Локальная модель сейчас недоступна или ответила ошибкой. Подождите несколько секунд и повторите."
        else:
            hint = "Повторите действие; если ошибка сохраняется — сообщите HR."
        raise HTTPException(
            status_code=503 if llm_problem else 500,
            detail={
                "message": f"Не удалось выполнить действие «{action}»: {hint}",
                "error_type": name,
                "action": action,
                "retryable": True,
                "technical": text[:300],
            },
        ) from exc


class SearchIn(BaseModel):
    query: str = ""
    top_k: int = Field(default=10, ge=1, le=50)
    category: str | None = None
    vacancy_id: str | None = None


class CustomVacancyIn(BaseModel):
    title: str
    requirements: str = ""
    responsibilities: str = ""


class StartIn(BaseModel):
    candidate_id: int
    vacancy_id: str | None = "uchet-1c"
    vacancy: CustomVacancyIn | None = None
    consent: bool | None = None


class ConsentIn(BaseModel):
    given: bool


class MessageIn(BaseModel):
    text: str
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)


class AnswerIn(BaseModel):
    text: str
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    company_question: str = ""


class EditIn(BaseModel):
    index: int = Field(ge=0, le=49)
    question: str


class AddQuestionIn(BaseModel):
    question: str = Field(min_length=10, max_length=400)
    topic: str = "вопрос HR"


class HitlIn(BaseModel):
    decision: str
    comment: str = ""


class ValidateIn(BaseModel):
    question: str
    topic: str = ""
    vacancy_id: str | None = "uchet-1c"
    candidate_id: int | None = None
    use_llm: bool = True


def _vacancy_card(v: dict) -> dict:
    return {k: v.get(k) for k in ("id", "title", "company", "team", "city", "requirements", "nice_to_have", "responsibilities", "keywords")}


def _card(item: dict) -> dict:
    return {
        "candidate_id": item["candidate_id"],
        "rid": item.get("rid") or f"R{item['candidate_id']}",
        "category": item.get("category"),
        "chars": item.get("chars"),
        "valid": item.get("valid"),
        "score": item.get("score"),
        "coverage": item.get("coverage"),
        "matched_terms": item.get("matched_terms") or [],
        "snippet": item.get("snippet") or preview(item),
        "preview": preview(item),
    }


def _get(sid: str) -> dict:
    if sid not in _SESSIONS:
        raise HTTPException(status_code=404, detail=f"Сессия {sid} не найдена")
    return _SESSIONS[sid]


def _view(state: dict) -> dict:
    view = public_view(state)
    view["finished"] = view.get("status") in FINISHED
    view["asr_threshold"] = ASR_THRESHOLD
    return view


@router.get("/vacancy")
def vacancy():
    v = get_vacancy(None)
    return {"vacancy": _vacancy_card(v), "model": MODEL_NAME, "num_ctx": NUM_CTX}


@router.get("/vacancies")
def vacancies():
    return {"vacancies": [_vacancy_card(v) for v in VACANCIES], "default": VACANCIES[0]["id"]}


@router.get("/corpus")
def corpus():
    return corpus_stats()


@router.post("/search")
def search(body: SearchIn):
    vac = get_vacancy(body.vacancy_id) if body.vacancy_id else None
    res = corpus_search(body.query, top_k=body.top_k, category=body.category or None, vacancy=vac)
    return {
        "query": res["query"],
        "used_query": res["used_query"],
        "query_stems": res["query_stems"],
        "total_corpus": res["total_corpus"],
        "total_matches": res["total_matches"],
        "note": res.get("note") or "",
        "method": "BM25 по основам слов (стемминг + префиксы), полный корпус ML-HW11",
        "candidates": [_card(h) for h in res["results"]],
    }


@router.get("/candidates/{candidate_id}")
def candidate(candidate_id: int):
    try:
        item = get_candidate(candidate_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**_card(item), "text": item["text"], "document": item["document"]}


@router.post("/sessions")
def open_session(body: StartIn):
    try:
        item = get_candidate(body.candidate_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not item.get("valid"):
        raise HTTPException(status_code=400, detail="Резюме короче 50 символов (FR-001).")
    if body.vacancy and body.vacancy.title.strip():
        vac = custom_vacancy(body.vacancy.title, body.vacancy.requirements, body.vacancy.responsibilities)
    else:
        vac = get_vacancy(body.vacancy_id)
    sid = f"INT-15-{uuid.uuid4().hex[:8]}"
    state = _safe(
        "запуск интервью",
        start_session,
        session_id=sid,
        resume=item["document"],
        vacancy=vac,
        candidate_id=item["candidate_id"],
        candidate_name=f"Кандидат №{item['candidate_id']}",
        consent_given=body.consent,
    )
    _SESSIONS[sid] = state
    return _view(state)


@router.get("/sessions/{sid}")
def session(sid: str):
    return _view(_get(sid))


@router.post("/sessions/{sid}/consent")
def consent(sid: str, body: ConsentIn):
    current = _get(sid)
    if current.get("status") != "AWAITING_CONSENT":
        raise HTTPException(status_code=409, detail=f"Согласие уже обработано (статус {current.get('status')}).")
    state = _safe("согласие", submit_consent, current, body.given)
    _SESSIONS[sid] = state
    return _view(state)


@router.post("/sessions/{sid}/message")
def message(sid: str, body: MessageIn):
    """Единый чат кандидата: ответ на вопрос интервью или вопрос о компании."""
    current = _get(sid)
    text = (body.text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Пустое сообщение")
    status = current.get("status")
    if status == "AWAITING_CONSENT":
        low = text.lower()
        if any(w in low for w in ("не согла", "нет", "отказ")):
            state = _safe("согласие", submit_consent, current, False)
        elif any(w in low for w in ("да", "соглас", "соглашаюсь", "ок", "хорошо")):
            state = _safe("согласие", submit_consent, current, True)
        else:
            raise HTTPException(status_code=409, detail="Сначала ответьте на запрос согласия: «Да» или «Нет».")
        _SESSIONS[sid] = state
        return _view(state)
    if status not in ACTIVE:
        raise HTTPException(status_code=409, detail=f"Сейчас нельзя отправить сообщение (статус {status}).")
    # Граф сам разделяет реплику на ответ и встречный вопрос (split_reply). Вопрос без «?»
    # («какой график работы») во время интервью распознаём эвристикой.
    if status == "WAITING_FOR_ANSWER" and "?" not in text and looks_like_company_question(text):
        state = _safe("ответ", submit_answer, current, "", 1.0, text)
    else:
        state = _safe("ответ", submit_answer, current, text, body.confidence, "")
    _SESSIONS[sid] = state
    return _view(state)


@router.post("/sessions/{sid}/finish")
def finish(sid: str):
    """Кнопка «Вопросов нет, завершить» в фазе вопросов кандидата."""
    current = _get(sid)
    if current.get("status") != "POST_INTERVIEW_QA":
        raise HTTPException(status_code=409, detail=f"Завершение доступно после всех вопросов интервью (статус {current.get('status')}).")
    state = _safe("завершение интервью", finish_candidate_qa, current)
    _SESSIONS[sid] = state
    return _view(state)


@router.post("/sessions/{sid}/hr-add")
def hr_add(sid: str, body: AddQuestionIn):
    """HR добавляет вопрос в конец сценария: интервью не закончится, пока кандидат на него не ответит."""
    current = _get(sid)
    if current.get("status") not in ("WAITING_FOR_ANSWER", "IN_PROGRESS"):
        raise HTTPException(status_code=409, detail="Добавить вопрос можно только во время основного интервью.")
    state = _safe("добавление вопроса HR", add_hr_question, current, body.question.strip(), body.topic or "вопрос HR")
    _SESSIONS[sid] = state
    view = _view(state)
    view["hr_edit_result"] = (state.get("hr_edit_log") or [{}])[-1]
    return view


@router.post("/sessions/{sid}/answer")
def answer(sid: str, body: AnswerIn):
    current = _get(sid)
    if current.get("status") not in ACTIVE:
        raise HTTPException(status_code=409, detail=f"Сейчас нельзя ответить (статус {current.get('status')}).")
    state = _safe("ответ", submit_answer, current, body.text, body.confidence, body.company_question)
    _SESSIONS[sid] = state
    return _view(state)


@router.post("/sessions/{sid}/hr-edit")
def hr_edit(sid: str, body: EditIn):
    current = _get(sid)
    n = len(current.get("questions") or [])
    if n and body.index >= n:
        raise HTTPException(status_code=400, detail=f"В сценарии только {n} вопроса.")
    if n and body.index <= int(current.get("current_q_idx") or 0) and current.get("status") in ACTIVE:
        raise HTTPException(status_code=409, detail="Этот вопрос уже задан; по FR-021 правка применяется к следующим вопросам.")
    state = _safe("правка вопроса", apply_hr_edit, current, body.index, body.question)
    _SESSIONS[sid] = state
    view = _view(state)
    view["hr_edit_result"] = (state.get("hr_edit_log") or [{}])[-1]
    return view


@router.post("/validate")
def validate(body: ValidateIn):
    vac = get_vacancy(body.vacancy_id)
    resume = ""
    if body.candidate_id:
        try:
            resume = get_candidate(body.candidate_id)["document"]
        except KeyError:
            resume = ""
    verdict = _safe("проверка вопроса", validate_question, body.question, vac, resume, body.topic, use_llm=body.use_llm)
    return verdict.model_dump()


@router.post("/sessions/{sid}/stop")
def stop(sid: str):
    current = _get(sid)
    if current.get("status") in FINISHED:
        raise HTTPException(status_code=409, detail="Сессия уже завершена.")
    if not current.get("questions"):
        raise HTTPException(status_code=409, detail="Интервью ещё не началось.")
    state = _safe("остановка интервью", stop_by_hr, current)
    _SESSIONS[sid] = state
    return _view(state)


@router.post("/sessions/{sid}/hitl")
def hitl(sid: str, body: HitlIn):
    state = _safe("решение HR", record_hitl, _get(sid), body.decision, body.comment)
    _SESSIONS[sid] = state
    return _view(state)


@router.get("/sessions/{sid}/export")
def export(sid: str, format: str = Query(default="json")):
    state = _get(sid)
    fmt = (format or "json").lower()
    if fmt == "md":
        body = report_markdown(state)
        return PlainTextResponse(body, media_type="text/markdown; charset=utf-8")
    data = report_json(state).encode("utf-8")
    return Response(data, media_type="application/json; charset=utf-8")


def health_info() -> dict:
    get_graph()
    stats = corpus_stats()
    return {
        "ready": True,
        "model": MODEL_NAME,
        "num_ctx": NUM_CTX,
        "llm_guard": dict(LLM_STATS),
        "sessions": len(_SESSIONS),
        "corpus_total": stats["total"],
        "vacancies": len(VACANCIES),
    }


# Корпус грузится при импорте (0,5 с), чтобы первый поиск не ждал.
try:
    load_corpus()
except Exception:  # noqa: BLE001 - покажем ошибку в /api/health
    pass
