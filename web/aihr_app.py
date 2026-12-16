"""AI-HR web application (ТЗ AI-HW06-v2, TEAM-11): role-based UI + voice interview, driven only by the
LangGraph graphs of labs/Lab10_ML-HW15_langgraph_aihr.ipynb (package aihr_core)."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import tempfile
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Cookie, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

log = logging.getLogger("aihr.app")
REPO = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[1]))
DATA = Path(os.environ.get("AIHR_DATA_DIR", "/data"))
DATA.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("AIHR_REPORT_DIR", str(DATA / "reports"))
STATIC = Path(__file__).resolve().parent / "static" / "app"


def _prepare_corpus() -> None:
    """Same as notebook step 3: the whole 6000-resume CSV with candidate_id = index."""
    src = REPO / "data" / "resumes_ru_6000_labeled.csv"
    dst = DATA / "hw15_resumes_full.csv"
    if not dst.exists() and src.exists():
        raw = pd.read_csv(src)
        full = raw[raw["text"].fillna("").str.strip() != ""].copy()
        full["candidate_id"] = full["index"].astype(int)
        full.to_csv(dst, index=False)
    if dst.exists():
        os.environ["HW15_RESUMES_CSV"] = str(dst)


_prepare_corpus()

from aihr_core import graphs_nb as G          # noqa: E402  (imports llm/corpus/knowledge of ML-HW15)
from aihr_core import dialogue                 # noqa: E402  (фильтр шумов ASR до графа)
from aihr_core import media, voice, telemost_link, scheduler, question_history   # noqa: E402
from aihr_core.engine import Engine, staff_error  # noqa: E402
from aihr_core.store import Store, new_id, now_iso   # noqa: E402
import corpus as corpus_mod                   # noqa: E402
corpus_mod._STATE.clear()   # as in notebook step 3: reload the corpus from the full 6000-resume CSV
import llm as llm_mod                         # noqa: E402
from vacancies import VACANCIES, custom_vacancy   # noqa: E402

store = Store(str(DATA / "aihr_app.sqlite"))
engine = Engine(store, DATA)

# ---------------------------------------------------------------- roles (ТЗ, таблица 3)
ROLE_TITLES = {"hr": "HR-специалист", "manager": "Нанимающий менеджер", "head": "Руководитель", "admin": "Администратор",
               "candidate": "Кандидат"}
# ТЗ, раздел 4.4, таблица 3 «Права пользователей» (столбцы: Запуск, Контроль, HR-отчёт, Упр. отчёт, Архив, Настр.,
# Участие, Согласие). «Контроль» по ТЗ включает проверку и правку отчёта и обратную связь -> review, feedback.
# Не из таблицы 3: decision — фиксация кадрового решения: только нанимающий менеджер и HR-специалист (ТЗ: «Решение
# принимает HR-специалист»; УПИИ, табл. 3, шаг 8: менеджер принимает, HR фиксирует); retention — сроки хранения и
# удаление (УПИИ: администратор AI-HR / ответственный за ПДн — объединены в роль «Администратор»).
ALL = {"launch", "control", "hr_report", "mgr_report", "archive", "settings", "join"}
CONTROL = {"review", "feedback"}
PERMS = {
    "hr": ALL | CONTROL | {"decision"},
    "manager": {"hr_report", "mgr_report", "decision"},
    "head": ALL | CONTROL,
    "admin": ALL | CONTROL | {"consent_test", "retention"},
}
CARD_ORDER = ["launch", "control", "hr_report", "mgr_report", "archive", "settings", "join", "consent_test", "decision",
              "retention"]      # порядок столбцов таблицы 3 ТЗ, затем дополнительные права
PERM_RU = {"launch": "Запуск", "control": "Контроль", "hr_report": "HR-отчёт", "mgr_report": "Упр. отчёт", "archive": "Архив",
           "settings": "Настройки", "join": "Участие", "consent_test": "Согласие (тест)", "decision": "Фиксация решения",
           "review": "Проверка отчёта", "feedback": "Пожелания и рейтинг", "retention": "Сроки хранения"}

DEFAULT_SETTINGS = {
    "llm_model": llm_mod.MODEL_NAME,
    "asr_min_confidence": G.ASR_MIN_CONFIDENCE,
    "min_judge_score": G.MIN_JUDGE_SCORE,
    "default_time_limit_min": 30,
    "retention_full_days": 30,
    "retention_short_days": 90,
    "score_descriptions": dict(G.DEFAULT_SCORE_DESCRIPTIONS),
    "score_mode": "llm",    # FR-031: HR задаёт уровни или поручает LLM определить степень соответствия
    "tts_speaker": voice.TTS_SPEAKER,
}


def settings() -> dict:
    return store.get_settings(DEFAULT_SETTINGS)


def apply_settings(s: dict) -> None:
    """Runtime knobs the notebook exposes as module constants (routing reads them at call time)."""
    G.ASR_MIN_CONFIDENCE = float(s["asr_min_confidence"])
    G.MIN_JUDGE_SCORE = int(s["min_judge_score"])
    llm_mod.MODEL_NAME = G.MODEL_NAME = s["llm_model"]
    voice.TTS_SPEAKER = s.get("tts_speaker") or voice.TTS_SPEAKER


apply_settings(settings())
router = APIRouter()


# Staff password: only its SHA-256 is configured (env AIHR_STAFF_PASSWORD_SHA256 in docker-compose.yml).
STAFF_PASSWORD_SHA256 = os.environ.get("AIHR_STAFF_PASSWORD_SHA256", "").strip().lower()


def _session_secret() -> bytes:
    env = os.environ.get("AIHR_SESSION_SECRET", "")
    if env:
        return env.encode()
    f = DATA / ".session_secret"
    if not f.exists():
        f.write_text(uuid.uuid4().hex + uuid.uuid4().hex)
    return f.read_text().strip().encode()


SESSION_SECRET = _session_secret()


def _sign(uid: str) -> str:
    return uid + "." + hmac.new(SESSION_SECRET, uid.encode(), hashlib.sha256).hexdigest()


def cookie_uid(aihr_user: str | None) -> str:
    """Cookie = user_id + HMAC: a hand-written cookie with a bare user id is not accepted."""
    uid, _, sig = (aihr_user or "").rpartition(".")
    if uid and hmac.compare_digest(_sign(uid), aihr_user or ""):
        return uid
    return ""


def password_ok(pw: str) -> bool:
    if not STAFF_PASSWORD_SHA256:
        return False
    return hmac.compare_digest(hashlib.sha256((pw or "").encode()).hexdigest(), STAFF_PASSWORD_SHA256)


def user(aihr_user: str | None) -> dict:
    u = store.one("SELECT * FROM users WHERE id=?", (cookie_uid(aihr_user),))
    if not u:
        raise HTTPException(401, "Войдите: выберите пользователя и введите пароль")
    u["perms"] = sorted(PERMS[u["role"]])
    return u


def need(u: dict, perm: str) -> None:
    if perm not in PERMS[u["role"]]:
        raise HTTPException(403, f"Роль «{ROLE_TITLES[u['role']]}» не имеет права «{PERM_RU.get(perm, perm)}» (ТЗ, таблица 3)")


def sess(sid: str) -> dict:
    s = store.session(sid)
    if not s:
        raise HTTPException(404, "Сессия не найдена")
    return s


def waiting(s: dict) -> dict:
    return json.loads(s.get("waiting") or "{}")


# ---------------------------------------------------------------- health (ТЗ 4.1 / FR-026)
_health_cache = {"t": 0.0, "ok": False, "detail": ""}


_RAG_READY = {"ok": None, "detail": ""}
_RAG_CHECK_STARTED = False


def _check_rag() -> None:
    """Проверка KB с таймаутом. Сбой/таймаут не валит health навечно (FAQ деградирует мягко)."""
    import concurrent.futures
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(G.retrieve_kb, "график работы", 1)
            fut.result(timeout=45)
        _RAG_READY.update(ok=True, detail="")
    except Exception as exc:  # noqa: BLE001
        log.warning("RAG health check degraded: %s", exc)
        # не держим плашку/warming из‑за RAG: диалог и так идёт; FAQ может ответить слабее
        _RAG_READY.update(ok=True, detail=f"RAG degraded: {exc}")


def _ensure_rag_check_async() -> None:
    """RAG-проверка может грузить индекс минутами — никогда не блокируем /health."""
    global _RAG_CHECK_STARTED
    if _RAG_READY["ok"] is not None or _RAG_CHECK_STARTED:
        return
    _RAG_CHECK_STARTED = True

    def _run():
        try:
            _check_rag()
        except Exception as exc:  # noqa: BLE001
            log.warning("RAG health thread: %s", exc)
            _RAG_READY.update(ok=True, detail=f"RAG degraded: {exc}")
        _health_cache["t"] = 0  # сбросить кэш health после результата

    threading.Thread(target=_run, daemon=True, name="aihr-rag-health").start()


def agent_available() -> tuple[bool, str]:
    """ТЗ 4.1 / FR-026. Возвращает (ok, detail). ok=True только когда всё готово к диалогу.
    Во время прогрева ASR/TTS/RAG detail начинается с «warming:» — процесс жив, плашка «недоступен» не нужна.
    Вызов всегда быстрый (<~2 с): RAG не проверяется синхронно."""
    if time.time() - _health_cache["t"] < 4:
        return _health_cache["ok"], _health_cache["detail"]
    import urllib.request
    hard, warm = [], []
    if os.environ.get("AIHR_FORCE_UNAVAILABLE") == "1" or (DATA / "FORCE_UNAVAILABLE").exists():
        hard.append("принудительно выключен (тест плашки)")
    try:
        with urllib.request.urlopen(f"{llm_mod.OLLAMA_HOST}/api/tags", timeout=1.5) as r:
            if r.status != 200:
                hard.append("LLM")
    except Exception as exc:  # noqa: BLE001
        hard.append(f"LLM (Ollama): {exc}")
    for k in ("asr", "tts"):
        st = voice.STATUS.get(k) or "not loaded"
        if st == "ready":
            continue
        if st in ("loading", "not loaded"):
            warm.append(f"{k.upper()}: {st}")
        else:
            hard.append(f"{k.upper()}: {st}")
    if _RAG_READY["ok"] is None:
        _ensure_rag_check_async()
        warm.append("RAG: checking")
    elif not _RAG_READY["ok"]:
        hard.append(_RAG_READY["detail"] or "RAG")
    try:
        store.one("SELECT 1 AS x")
        (DATA / ".probe").write_text("ok")
    except Exception as exc:  # noqa: BLE001
        hard.append(f"хранилище: {exc}")
    if hard:
        ok, detail = False, "; ".join(hard)
    elif warm:
        ok, detail = False, "warming: " + "; ".join(warm)  # ещё не готов к диалогу, но сервис жив
    else:
        ok, detail = True, ""
    _health_cache.update(t=time.time(), ok=ok, detail=detail)
    return ok, detail


def _health_payload() -> tuple[int, dict]:
    """HTTP для /health: 200 ok | 200 warming | 503 unavailable. Плашка красная только на 503."""
    ok, detail = agent_available()
    if ok:
        return 200, {"status": "ok"}
    if str(detail).startswith("warming:"):
        return 200, {"status": "warming", "detail": detail}
    return 503, {"status": "unavailable", "detail": detail}


@router.get("/api/app/health")
def app_health():
    code, body = _health_payload()
    if code == 503:
        return JSONResponse(body, status_code=503)
    return body


@router.get("/api/app/health/details")
def app_health_details(aihr_user: str | None = Cookie(None)):
    user(aihr_user)
    ok, detail = agent_available()
    return {"ok": ok, "detail": detail, "llm": llm_mod.MODEL_NAME, "voice": voice.STATUS, "rag": _RAG_READY,
            "phase": "ready" if ok else ("warming" if str(detail).startswith("warming:") else "unavailable")}


# ---------------------------------------------------------------- pages
def _page(name: str) -> HTMLResponse:
    return HTMLResponse((STATIC / name).read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


@router.get("/app", response_class=HTMLResponse)
def page_app():
    return _page("app.html")


@router.get("/interview/{token}", response_class=HTMLResponse)
def page_candidate(token: str):
    if not store.session_by_token(token):
        raise HTTPException(404, "Ссылка недействительна")
    return _page("candidate.html")


@router.get("/app/static/{name:path}")
def app_static(name: str):
    p = (STATIC / name).resolve()
    if STATIC not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p)


# ---------------------------------------------------------------- auth (demo users, permissions on server)
class LoginIn(BaseModel):
    user_id: str
    password: str = ""


@router.get("/api/app/users")
def users():
    return [{**u, "role_title": ROLE_TITLES[u["role"]], "perms": [PERM_RU[p] for p in CARD_ORDER if p in PERMS[u["role"]]]}
            for u in store.q("SELECT * FROM users")]


@router.post("/api/app/login")
def login(body: LoginIn):
    u = store.one("SELECT * FROM users WHERE id=?", (body.user_id,))
    if not u:
        raise HTTPException(404, "Нет такого пользователя")
    if not password_ok(body.password):
        raise HTTPException(401, "Неверный пароль" if body.password else "Введите пароль")
    r = JSONResponse({"ok": True, "user": u})
    r.set_cookie("aihr_user", _sign(u["id"]), httponly=True, samesite="lax")
    return r


@router.post("/api/app/logout")
def logout():
    r = JSONResponse({"ok": True})
    r.delete_cookie("aihr_user")
    return r


@router.get("/api/app/me")
def me(aihr_user: str | None = Cookie(None)):
    u = user(aihr_user)
    return {**u, "role_title": ROLE_TITLES[u["role"]], "perm_titles": [PERM_RU[p] for p in u["perms"]]}


# ---------------------------------------------------------------- vacancies, corpus, resumes
def all_vacancies() -> list[dict]:
    out = [v for v in VACANCIES if v.get("id") != "custom"]
    out += [json.loads(r["data"]) for r in store.q("SELECT data FROM vacancies ORDER BY created_at")]
    return out


def vacancy(vid: str) -> dict:
    for v in all_vacancies():
        if v["id"] == vid:
            return v
    raise HTTPException(400, "Вакансия не найдена")


@router.get("/api/app/vacancies")
def vacancies(aihr_user: str | None = Cookie(None)):
    user(aihr_user)
    return all_vacancies()


class VacancyIn(BaseModel):
    title: str
    requirements: str = ""
    responsibilities: str = ""


@router.post("/api/app/vacancies")
def add_vacancy(body: VacancyIn, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "launch")
    v = custom_vacancy(body.title, body.requirements, body.responsibilities)
    v["id"] = new_id("vac")
    store.x("INSERT INTO vacancies VALUES(?,?,?,?)", (v["id"], json.dumps(v, ensure_ascii=False), u["id"], now_iso()))
    return v


@router.get("/api/app/corpus/search")
def corpus_search(q: str = "", vacancy_id: str = "", category: str = "", top_k: int = 30,
                  aihr_user: str | None = Cookie(None)):
    """Поиск по корпусу как на старом сайте AI-HR: совпавшие слова, подсветка, фильтр по сфере, подбор под вакансию."""
    u = user(aihr_user); need(u, "launch")
    vac = vacancy(vacancy_id) if vacancy_id and not q.strip() else None
    data = corpus_mod.search(q, top_k=max(1, min(int(top_k), 60)), category=category or None, vacancy=vac)
    stats = corpus_mod.corpus_stats()
    return {"stats": {"total": stats.get("total"), "categories": sorted((stats.get("categories") or {}).keys())},
            "query": data.get("query") or "", "used_query": data.get("used_query") or "", "by_vacancy": bool(vac),
            "total_matches": data.get("total_matches"), "note": data.get("note") or "",
            "hits": [{"candidate_id": h["candidate_id"], "category": h.get("category"), "score": h.get("score"),
                      "chars": h.get("chars"), "valid": h.get("valid"),
                      "matched_terms": [t for t in (h.get("matched_terms") or []) if not str(t).startswith("категория:")],
                      "snippet": h.get("snippet") or corpus_mod.preview(h, 300)} for h in data.get("results", [])]}


@router.get("/api/app/corpus/{cid}")
def corpus_get(cid: int, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "launch")
    try:
        c = corpus_mod.get_candidate(cid)
    except KeyError as exc:
        raise HTTPException(404, str(exc))
    return {"candidate_id": cid, "category": c.get("category"), "document": c.get("document")}


@router.post("/api/app/resumes")
async def upload_resume(file: UploadFile = File(...), aihr_user: str | None = Cookie(None)):
    """FR-001: формат PDF/DOCX/TXT, текст не короче 50 символов, файл и кодировка целы — иначе отказ с причиной."""
    u = user(aihr_user); need(u, "launch")
    data = await file.read()
    rf = media.parse_resume(file.filename or "resume.txt", data)
    ok, reason, text = media.check_resume(rf)
    up_id = new_id("res")
    d = DATA / "uploads"; d.mkdir(exist_ok=True)
    path = d / f"{up_id}_{Path(file.filename or 'resume').name}"
    path.write_bytes(data)
    store.x("INSERT INTO events(session_id, ts, actor, kind, data) VALUES(?,?,?,?,?)",
            ("", time.time(), u["id"], "resume_upload", json.dumps({"id": up_id, "ok": ok, "reason": reason, "file": file.filename},
                                                                  ensure_ascii=False)))
    return {"upload_id": up_id, "ok": ok, "reason": reason, "chars": len(text), "name": media.name_from_resume(text, ""),
            "preview": text[:600], "resume_file": {**rf, "path": str(path)}}


# ---------------------------------------------------------------- sessions
class SessionIn(BaseModel):
    vacancy_id: str
    email: str
    corpus_id: int | None = None
    resume_file: dict | None = None        # from /api/app/resumes
    candidate_name: str = ""
    interview_datetime: str
    timezone: str = "Asia/Yekaterinburg (UTC+5)"
    topics: list[str] = Field(default_factory=lambda: list(G.DEFAULT_TOPICS))
    key_questions: list[str] = Field(default_factory=list)
    hr_rules: str = ""
    scenario: list[str] = Field(default_factory=list)
    time_limit_min: int | None = None
    telemost_available: bool = True
    video_mode: str = "telemost"     # telemost — настоящий Яндекс Телемост с ботом AI-HR; browser — резервная голосовая комната


def _candidate_int_id() -> int:
    n = store.one("SELECT COUNT(*) AS n FROM candidates")["n"]
    return 900001 + n


@router.post("/api/app/sessions")
def create_session(body: SessionIn, aihr_user: str | None = Cookie(None)):
    """HR creates the task (вход подграфа preparation) and launches the orchestrator thread."""
    u = user(aihr_user); need(u, "launch")
    email = (body.email or "").strip()
    if not email:
        raise HTTPException(400, "Укажите email кандидата")
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]{2,}", email):
        raise HTTPException(400, "Некорректный email кандидата (пример: candidate@mail.ru)")
    fio = (body.candidate_name or "").strip()
    if not fio:
        raise HTTPException(400, "Укажите ФИО кандидата")
    if re.match(r"^кандидат\s*№?\s*\d+\s*$", fio, re.I):
        raise HTTPException(400, "Укажите настоящее ФИО кандидата, а не номер из корпуса")
    if not (body.interview_datetime or "").strip():
        raise HTTPException(400, "Укажите дату и время собеседования")
    start = scheduler.start_ts({"interview_datetime": body.interview_datetime.strip(), "timezone": body.timezone})
    if start is None:
        raise HTTPException(400, "Дата и время собеседования — в формате ГГГГ-ММ-ДД ЧЧ:ММ")
    if start < time.time():
        raise HTTPException(400, "Дата и время собеседования уже прошли — выберите будущее время")
    busy_msg = scheduler.conflict_message(start, body.time_limit_min or settings()["default_time_limit_min"])
    if busy_msg:
        raise HTTPException(409, busy_msg)
    body.email, body.interview_datetime = email, body.interview_datetime.strip()
    vac = vacancy(body.vacancy_id)
    if body.corpus_id is not None:
        try:
            c = corpus_mod.get_candidate(body.corpus_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc))
        rf = {"name": f"resume_{body.corpus_id}.txt", "format": "txt", "text": c["document"], "readable": True, "encoding_ok": True}
        cid_int, source = int(body.corpus_id), f"корпус 6000 резюме, №{body.corpus_id}"
    elif body.resume_file:
        rf = {k: body.resume_file.get(k) for k in ("name", "format", "text", "readable", "encoding_ok")}
        cid_int, source = _candidate_int_id(), f"загружен файл {rf['name']}"
    else:
        raise HTTPException(400, "Нужно резюме: загрузите файл или выберите кандидата из корпуса")
    ok, reason, text = media.check_resume(rf)
    name = fio  # ФИО обязательно с формы; номер корпуса — отдельно в corpus_id
    cand_id = new_id("cand")
    store.x("INSERT INTO candidates(id, name, email, source, corpus_id, resume_name, resume_format, resume_text, resume_path, "
            "created_by, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (cand_id, name, body.email, source, cid_int, rf.get("name"), rf.get("format"), text, (body.resume_file or {}).get("path", ""),
             u["id"], now_iso()))
    st = settings()
    sid = new_id("s")
    token = uuid.uuid4().hex[:16]
    init = {"candidate_id": cid_int, "resume_file": rf, "email": body.email, "vacancy": vac,
            "interview_datetime": body.interview_datetime, "timezone": body.timezone,
            "scenario": [q for q in body.scenario if q.strip()], "topics": [t for t in body.topics if t.strip()],
            "hr_rules": body.hr_rules, "key_questions": [q for q in body.key_questions if q.strip()],
            "session_id": sid, "time_limit_min": body.time_limit_min or st["default_time_limit_min"],
            "telemost_available": body.telemost_available,
            "video_mode": body.video_mode if body.video_mode in ("telemost", "browser") else "telemost",
            "score_descriptions": st["score_descriptions"], "trace": []}
    store.x("INSERT INTO sessions(id, token, candidate_id, vacancy_id, created_by, created_at, input, stage, status, waiting) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (sid, token, cand_id, vac["id"], u["id"], now_iso(), json.dumps(init, ensure_ascii=False), "preparation",
             "Подготовка: AI-HR проверяет резюме и составляет сценарий", "{}"))
    engine.submit(sid, ("start", init), u["name"], "запуск подготовки")
    return {"session_id": sid, "candidate_link": f"/interview/{token}", "resume_ok": ok, "resume_reason": reason}


def _awaits_decision(s: dict, v: dict | None = None) -> bool:
    """Ждём решение: interrupt decision ИЛИ уже «без решения» (decision_pending), статус ещё ожидает."""
    v = v or {}
    ds = (v.get("decision_status") or "")
    dsl = ds.lower()
    # «прошёл» / «не прошёл» уже в state — не держим ожидание (даже если status в SQLite отстал)
    if ds and "ожидает" not in dsl and waiting(s).get("kind") != "decision":
        return False
    st = (s.get("status") or "")
    # финальный статус в карточке сессии тоже снимает ожидание
    if re.search(r"прошёл первичное|не прошёл первичное", st, re.I) and waiting(s).get("kind") != "decision":
        return False
    return waiting(s).get("kind") == "decision" or "ожидает решения" in st.lower() or "ожидает решения" in dsl


def _candidate_label(name: str | None, corpus_id) -> tuple[str, str]:
    """Подпись в списке: «Кандидат №N · ФИО» если ФИО задано, иначе только номер. Возвращает (display, fio)."""
    name = (name or "").strip()
    no = corpus_id
    try:
        no = int(no) if no is not None and str(no).strip() != "" else None
    except (TypeError, ValueError):
        no = None
    is_ph = (not name) or bool(re.match(r"^кандидат\s*№?\s*\d+\s*$", name, re.I))
    fio = "" if is_ph else name
    if no is not None and fio:
        return f"Кандидат №{no} · {fio}", fio
    if no is not None:
        return f"Кандидат №{no}", ""
    return (fio or name or "Кандидат"), fio


def _is_live(s: dict) -> bool:
    """«● идёт» только если бот реально во встрече или перезаходит — не по waiting=ready/будущему слоту."""
    if s.get("interview_ended") or s.get("ended_at"):
        return False
    w = waiting(s).get("kind")
    if w not in ("answer", "ready", "hr_control", "reconnect", "bot_wait"):
        return False
    if not telemost_link.needs_bot(s["id"]):
        # резерв браузер: только реальный диалог после открытия слота
        if w not in ("answer", "hr_control"):
            return False
        inp = json.loads(s.get("input") or "{}")
        has = bool(store.one("SELECT id FROM messages WHERE session_id=? AND speaker='кандидат' LIMIT 1", (s["id"],)))
        return bool(s.get("interview_started") and scheduler.slot_opened(inp) and has)
    bp = _bot_phase(s)
    return bool(bp.get("in_call") or bp.get("rejoining"))


def _session_card(s: dict, u: dict, v: dict | None = None) -> dict:
    c = store.one("SELECT name, email, source, corpus_id FROM candidates WHERE id=?", (s["candidate_id"],)) or {}
    vac = next((vv for vv in all_vacancies() if vv["id"] == s["vacancy_id"]), {"title": s["vacancy_id"]})
    w = waiting(s)
    cand_label, cand_fio = _candidate_label(c.get("name"), c.get("corpus_id"))
    out = {"id": s["id"], "candidate": cand_label, "candidate_fio": cand_fio, "candidate_no": c.get("corpus_id"),
           "vacancy": vac.get("title"),
           "created_at": s["created_at"], "status": _bot_status_text(s, s["status"]), "stage": s["stage"], "busy": bool(s["busy"]),
           "waiting": w.get("kind"), "awaits_decision": _awaits_decision(s, v), "error": None, "retention": s.get("retention"),
           "is_live": _is_live(s)}
    # T-37: последняя реплика для индикатора в списке (роли с «Контроль» видят в UI)
    if u and "control" in (u.get("perms") or []):
        lm = store.one("SELECT speaker, text FROM messages WHERE session_id=? AND kind!='system' ORDER BY id DESC LIMIT 1",
                       (s["id"],))
        if lm:
            out["last_line"] = f"{lm['speaker']}: {(lm['text'] or '')[:120]}"
    try:   # назначенное время собеседования (текущее, с учётом переноса) — Екб, ДД.ММ.ГГГГ ЧЧ:ММ
        _ts = scheduler.start_ts(json.loads(s.get("input") or "{}"))
        out["scheduled"] = scheduler.local(_ts) or "-"
        out["scheduled_ts"] = _ts            # для сортировки списка по дате собеседования
    except Exception:  # noqa: BLE001
        out["scheduled"] = "-"
        out["scheduled_ts"] = None
    if s.get("error"):
        ev = store.one("SELECT data FROM events WHERE session_id=? AND kind='error' ORDER BY id DESC LIMIT 1", (s["id"],))
        evd = json.loads(ev["data"]) if ev and ev.get("data") else {}
        out["error"] = out["error_ru"] = evd.get("staff") or staff_error(s["error"])
        if u["role"] == "admin":                     # технические детали — только администратору
            out["error_tech"] = s["error"]
            out["error_tb"] = evd.get("tb", "")
    if "launch" in PERMS[u["role"]]:
        out["candidate_link"] = f"/interview/{s['token']}"
        out["email"] = c.get("email")
    return out


@router.get("/api/app/sessions")
def list_sessions(aihr_user: str | None = Cookie(None)):
    u = user(aihr_user)
    rows = store.q("SELECT * FROM sessions WHERE retention!='deleted' ORDER BY created_at DESC")
    if u["role"] == "manager":   # only sessions with reports
        rows = [r for r in rows if store.one("SELECT id FROM reports WHERE session_id=?", (r["id"],))]
    return [_session_card(r, u) for r in rows]


def _scores(v: dict) -> dict:
    return v.get("scores") or {}


@router.get("/api/app/sessions/{sid}")
def session_detail(sid: str, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user)
    s = sess(sid)
    if u["role"] == "manager" and not store.one("SELECT id FROM reports WHERE session_id=?", (sid,)):
        raise HTTPException(403, "Нанимающий менеджер видит только сессии с готовыми отчётами")
    v = engine.values(sid)
    out = {"card": _session_card(s, u, v), "waiting": waiting(s),
           "decision_status": v.get("decision_status"), "session_status": v.get("session_status"),
           "manager_decision": v.get("manager_decision"), "scores": _scores(v)}
    perms = PERMS[u["role"]]
    if "launch" in perms or "control" in perms:
        inp = json.loads(s["input"])
        out["task"] = {k: inp.get(k) for k in ("email", "interview_datetime", "timezone", "topics", "key_questions", "hr_rules",
                                               "scenario", "time_limit_min")}
        out["task"]["vacancy"] = inp["vacancy"]["title"]
        out["prep"] = {"prep_status": v.get("prep_status"), "hr_message": v.get("hr_message"), "gaps": v.get("gaps"),
                       "validation_log": v.get("validation_log"), "scenario_saved": v.get("scenario_saved"),
                       "scenario_source": v.get("scenario_source"), "resume_reject_reason": v.get("resume_reject_reason"),
                       "missing_inputs": v.get("missing_inputs")}
        out["invitation"] = json.loads(s["invitation"]) if s.get("invitation") else v.get("invitation")
        out["room"] = telemost_link.room(s["id"])
        out["schedule"] = scheduler.view(sid)
        out["question_history"] = question_history.build(v.get("validation_log"), v.get("scenario_saved"))
        if out["room"].get("mode") == "telemost" and not s.get("interview_ended"):
            out["room"]["bot"] = telemost_link.bot_status(s["token"])
            out["room"]["bot_phase"] = _bot_phase(s).get("label")
        out["consents"] = store.q("SELECT agreed, text_version, button, clicked_at, event, actor, test_only FROM consents "
                                  "WHERE session_id=?", (sid,))
        # при slot_wait interrupt в iv_save_consent граф ещё не записал consent_record — берём из таблицы consents
        out["consent_record"] = v.get("consent_record")
        if not out["consent_record"] and out["consents"]:
            c0 = out["consents"][0]
            out["consent_record"] = {"text_version": c0["text_version"], "confirmed_at": c0["clicked_at"],
                                     "event": c0["event"], "reply": c0["button"], "from_db": True}
        out["live"] = {"q_index": v.get("q_index"), "current_question": v.get("current_question"),
                       "covered_topics": v.get("covered_topics"), "topics": v.get("topics"),
                       "interview_started": s.get("interview_started"), "interview_ended": s.get("interview_ended"),
                       "time_limit_min": inp.get("time_limit_min"), "pending_edits": PENDING_EDITS.get(sid, []),
                       "hr_interventions": v.get("hr_interventions"), "technical_issues": v.get("technical_issues"),
                       "end_reason": v.get("end_reason"), "missed_topics": v.get("missed_topics")}
        out["events"] = store.q("SELECT ts, actor, kind, data FROM events WHERE session_id=? ORDER BY id DESC LIMIT 60", (sid,))
    if "archive" in perms:
        out["messages"] = [{**m, "meta": json.loads(m["meta"] or "{}")} for m in
                           store.q("SELECT id, ts, speaker, text, kind, duration, meta FROM messages WHERE session_id=? ORDER BY id", (sid,))]
        out["transcript"] = v.get("transcript")
        out["qa_log"] = v.get("qa_log")
        out["files"] = _files(sid)
        out["route"] = [json.loads(e["data"]).get("route") for e in
                        store.q("SELECT data FROM events WHERE session_id=? AND kind='step' ORDER BY id", (sid,))]
    out["reports"] = _reports(sid, u)
    out["reviews"] = store.q("SELECT accept, comment, author, created_at FROM reviews WHERE session_id=? ORDER BY id", (sid,))
    if "feedback" in perms:
        out["feedback"] = store.q("SELECT text, rating, author, created_at FROM feedback WHERE session_id=? ORDER BY id", (sid,))
    out["notifications"] = store.q("SELECT to_role, channel, text, created_at FROM notifications WHERE session_id=?", (sid,))
    return out


def _reports(sid: str, u: dict) -> list:
    perms = PERMS[u["role"]]
    out = []
    for r in store.q("SELECT * FROM reports WHERE session_id=? ORDER BY kind, version", (sid,)):
        if (r["kind"] == "hr" and "hr_report" not in perms) or (r["kind"] == "manager" and "mgr_report" not in perms):
            continue
        out.append({"id": r["id"], "kind": r["kind"], "version": r["version"], "source": r["source"], "author": r["author"],
                    "created_at": r["created_at"], "content": json.loads(r["content"]), "short": bool(r["short"]),
                    "docx": bool(r["docx"]), "pdf": bool(r["pdf"])})
    return out


def _files(sid: str) -> dict:
    d = DATA / "sessions" / sid
    out = {}
    for ext in ("srt", "vtt", "json", "txt"):
        if (d / "transcript" / f"transcript.{ext}").exists():
            out[f"transcript_{ext}"] = f"/api/app/sessions/{sid}/file/transcript.{ext}"
    for f in ("interview.m4a", "interview.mp4"):
        if (d / "recording" / f).exists():
            out[f] = f"/api/app/sessions/{sid}/file/{f}"
    return out


@router.get("/api/app/sessions/{sid}/file/{name}")
def session_file(sid: str, name: str, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "archive")
    sess(sid)
    d = DATA / "sessions" / sid
    p = (d / ("transcript" if name.startswith("transcript.") else "recording") / name).resolve()
    if d.resolve() not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=f"{sid}_{name}")


@router.get("/api/app/reports/{rid}/{fmt}")
def report_file(rid: int, fmt: str, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user)
    r = store.one("SELECT * FROM reports WHERE id=?", (rid,))
    if not r:
        raise HTTPException(404)
    need(u, "hr_report" if r["kind"] == "hr" else "mgr_report")
    p = r.get(fmt) if fmt in ("docx", "pdf") else None
    if not p or not Path(p).exists():
        raise HTTPException(404, "Файл отчёта не создан")
    return FileResponse(p, filename=Path(p).name)


# ---------------------------------------------------------------- HR actions on a running session
PENDING_EDITS: dict[str, list] = {}


class ControlIn(BaseModel):
    action: str                 # intervene | resume_ai | end_call | no_show | cancel | edit_question | reschedule | disconnect | reconnect
    n: int | None = None
    question: str = ""
    datetime: str = ""


PRE_START_WAIT = ("arrival", "consent", "slot_wait", "bot_wait", "ready")
STATUS_CANCELLED = "Собеседование отменено"
STATUS_NO_SHOW = "Кандидат не явился"


def _resume(sid: str, value, actor: str, label: str, expect: tuple) -> dict:
    s = sess(sid)
    w = waiting(s)
    if s["busy"]:
        raise HTTPException(409, "AI-HR ещё обрабатывает предыдущий шаг")
    if w.get("kind") not in expect:
        raise HTTPException(409, f"Граф сейчас не ждёт этого события (ожидание: {w.get('kind') or '—'})")
    engine.submit(sid, ("resume", value), actor, label)
    return {"ok": True, "submitted": label}


def _has_candidate_speech(sid: str) -> bool:
    return bool(store.one("SELECT id FROM messages WHERE session_id=? AND speaker='кандидат' LIMIT 1", (sid,)))


def _can_cancel_prestart(s: dict) -> bool:
    """Отмена до начала вопросов: waiting в PRE_START и кандидат ещё не отвечал."""
    w = waiting(s).get("kind")
    if w not in PRE_START_WAIT:
        return False
    if s.get("interview_ended") or s.get("ended_at"):
        return False
    if w == "ready" and s.get("interview_started") and _has_candidate_speech(s["id"]):
        return False
    return not _has_candidate_speech(s["id"]) if w in ("ready", "answer") else True


def _force_end_prestart(sid: str, *, status: str, actor: str, reason: str, mail_kind: str | None = None,
                        notify_hr: bool = False) -> dict:
    """Завершить сессию до вопросов без ветки графа (cancel / no-show на slot/consent/ready)."""
    s = sess(sid)
    if s.get("busy"):
        raise HTTPException(409, "AI-HR ещё обрабатывает предыдущий шаг")
    scheduler.cancel_pending(sid, reason)
    try:
        telemost_link.stop_bot(s["token"])
    except Exception:  # noqa: BLE001
        log.exception("stop_bot on force end %s", sid)
    mail_res = {}
    if mail_kind:
        try:
            mail_res = scheduler.send_mail(sid, mail_kind, actor)
        except Exception as exc:  # noqa: BLE001
            log.exception("mail %s for %s", mail_kind, sid)
            mail_res = {"delivery": "ошибка", "error": str(exc)[:200]}
    store.update_session(sid, status=status, waiting={"kind": "finished", "say": "", "id": None},
                         ended_at=now_iso(), busy=0, error=None)
    store.message(sid, "система", reason, kind="system")
    store.event(sid, actor, "session_force_end", {"status": status, "reason": reason, "mail": mail_res})
    if notify_hr:
        store.notify(sid, "hr", f"{status}: {sid}. {reason}", "HireOS")
    return {"ok": True, "status": status, "mail": mail_res}


def _mark_no_show(sid: str, actor: str, *, manual: bool = False) -> dict:
    """Кандидат не явился: ветка графа на arrival или принудительный статус на остальных пре-стартах."""
    s = sess(sid)
    w = waiting(s).get("kind")
    if s.get("interview_ended") or s.get("ended_at") or w in ("finished", "decision"):
        raise HTTPException(409, "Собеседование уже завершено")
    if _has_candidate_speech(sid):
        raise HTTPException(409, "Кандидат уже отвечал — неявка недоступна")
    label = "кандидат не явился" + (" (вручную)" if manual else ": прошло 20 минут после начала")
    if w == "arrival":
        res = _resume(sid, "нет", actor, label, ("arrival",))
        scheduler.cancel_pending(sid, "неявка")
        try:
            telemost_link.stop_bot(s["token"])
        except Exception:  # noqa: BLE001
            pass
        return res
    if w in PRE_START_WAIT or (w == "answer" and not _has_candidate_speech(sid)):
        return _force_end_prestart(sid, status=STATUS_NO_SHOW, actor=actor, reason=label, notify_hr=True)
    raise HTTPException(409, f"Неявку нельзя отметить в текущем состоянии ({w or '—'})")


def _cancel_session(sid: str, actor: str, *, by_candidate: bool = False) -> dict:
    s = sess(sid)
    if not _can_cancel_prestart(s):
        raise HTTPException(409, "Отменить можно только до начала собеседования")
    who = "кандидат" if by_candidate else actor
    reason = (f"Собеседование отменено {'кандидатом' if by_candidate else 'HR'} ({who}).")
    return _force_end_prestart(sid, status=STATUS_CANCELLED, actor=actor, reason=reason,
                               mail_kind="cancellation", notify_hr=by_candidate)


@router.post("/api/app/sessions/{sid}/control")
def control(sid: str, body: ControlIn, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user)
    s = sess(sid)
    a = body.action
    if a == "reschedule":            # FR-004: перенос -> пересчёт напоминаний и входа бота, обновлённое приглашение
        need(u, "launch")
        new_dt = (body.datetime or "").strip()
        inp = json.loads(s["input"] or "{}")
        T = scheduler.start_ts({**inp, "interview_datetime": new_dt})
        if T is None:
            raise HTTPException(400, "Укажите дату и время в формате ГГГГ-ММ-ДД ЧЧ:ММ")
        if T < time.time():
            raise HTTPException(400, "Дата и время уже прошли — выберите будущее время")
        busy_msg = scheduler.conflict_message(T, inp.get("time_limit_min"), exclude=sid)
        if busy_msg:
            raise HTTPException(409, busy_msg)
        if waiting(s).get("kind") not in PRE_START_WAIT or _has_candidate_speech(sid):
            raise HTTPException(409, "Перенести можно только до начала собеседования")
        inv = json.loads(s["invitation"] or "{}") or engine.values(sid).get("invitation") or {}
        inv = {**inv, "datetime": new_dt, "updated": now_iso()}
        store.update_session(sid, invitation=inv)
        store.event(sid, u["name"], "reschedule", {"datetime": new_dt})
        store.message(sid, "система", f"Время собеседования перенесено на {new_dt}; напоминания и вход бота пересчитаны.",
                      kind="system")
        res = scheduler.reschedule(sid, new_dt, u["name"])
        inv["delivery"] = "обновлённое приглашение: " + (res.get("delivery") or "не отправлено")
        store.update_session(sid, invitation=inv)
        return {"ok": True, "invitation": inv, "schedule": scheduler.view(sid)}
    if a == "cancel":
        need(u, "launch")
        return _cancel_session(sid, u["name"], by_candidate=False)
    need(u, "control")
    if a == "retry":
        if s["busy"] or (waiting(s).get("kind") != "failed" and not s.get("error")):
            raise HTTPException(409, "Повторять нечего")
        store.update_session(sid, error=None)
        engine.submit(sid, ("retry", None), u["name"], "повтор шага графа")
        return {"ok": True}
    if a == "no_show":
        return _mark_no_show(sid, u["name"], manual=True)
    if a == "intervene":             # FR-023
        return _resume(sid, {"kind": "hr_intervention", "by": f"{u['name']} ({ROLE_TITLES[u['role']]})"}, u["name"],
                       "вмешательство HR", ("answer", "ready"))
    if a == "resume_ai":
        st = engine.values(sid)
        if s.get("interview_ended"):
            raise HTTPException(409, "Видеозвонок завершён — возврат управления недоступен (FR-023)")
        lim = float(json.loads(s["input"]).get("time_limit_min") or 30) * 60
        if s.get("interview_started") and time.time() - float(s["interview_started"]) > lim:
            raise HTTPException(409, "Лимит времени истёк — возврат управления недоступен (FR-023)")
        del st
        return _resume(sid, {"kind": "hr_return"}, u["name"], "Продолжить с AI-HR", ("hr_control",))
    if a == "end_call":
        w = waiting(s).get("kind")
        if w == "hr_control":
            return _resume(sid, {"kind": "call_ended"}, u["name"], "HR завершил звонок", ("hr_control",))
        return _resume(sid, {"kind": "candidate_done"}, u["name"], "HR завершил собеседование", ("answer", "ready"))
    if a == "time_limit":
        return _resume(sid, {"kind": "time_limit"}, u["name"], "истёк лимит времени (вручную)", ("answer", "ready"))
    if a == "edit_question":          # FR-021: правка ждёт следующего события и применяется после ответа
        if not body.n or not body.question.strip():
            raise HTTPException(400, "Нужны номер вопроса и новый текст")
        PENDING_EDITS.setdefault(sid, []).append({"n": body.n, "question": body.question.strip(), "by": u["name"], "at": now_iso()})
        store.event(sid, u["name"], "hr_edit", {"n": body.n, "question": body.question})
        return {"ok": True, "pending": PENDING_EDITS[sid]}
    raise HTTPException(400, "Неизвестное действие")


class DecisionIn(BaseModel):
    decision: str            # да | нет | без решения
    comment: str = ""


@router.post("/api/app/sessions/{sid}/decision")
def decision(sid: str, body: DecisionIn, aihr_user: str | None = Cookie(None)):
    """Решение менеджера: interrupt графа или повторная фиксация после «без решения» (FR-017–FR-019)."""
    u = user(aihr_user); need(u, "decision")
    if body.decision not in ("да", "нет", "без решения"):
        raise HTTPException(400, "Решение: да / нет / без решения")
    s = sess(sid)
    who = "нанимающий менеджер" if u["role"] == "manager" else f"{ROLE_TITLES[u['role']]} фиксирует решение менеджера"
    comment = f"{body.comment} [{u['name']}, {who}]".strip()
    payload = {"decision": body.decision, "comment": comment}
    w = waiting(s)
    if w.get("kind") == "decision":
        return _resume(sid, payload, u["name"], f"решение: {body.decision}", ("decision",))
    # после «без решения» interrupt уже снят, но статус остаётся «ожидает решения» — пишем в state напрямую
    v = engine.values(sid)
    if not _awaits_decision(s, v):
        raise HTTPException(409, f"Граф сейчас не ждёт решения (ожидание: {w.get('kind') or '—'})")
    if body.decision == "без решения":
        store.event(sid, u["name"], "submit", {"label": "решение: без решения", "value": payload})
        return {"ok": True, "submitted": "решение: без решения (уже ожидает)"}
    if body.decision == "да":
        status = "Прошёл первичное собеседование"
    else:
        status = "Не прошёл первичное собеседование"
    md = {"reply": body.decision, "comment": comment, "by": who, "at": now_iso()}
    hireos = {"candidate_id": v.get("candidate_id"), "updated": "смоделировано", "status": status}
    engine.graph.update_state(engine.cfg(sid), {"decision_status": status, "manager_decision": md, "hireos_record": hireos})
    # sync при ended_at+finished раньше выходил без обновления status — пишем явно
    store.update_session(sid, status=status)
    store.event(sid, u["name"], "submit", {"label": f"решение: {body.decision}", "value": payload})
    engine.sync(sid)
    return {"ok": True, "submitted": f"решение: {body.decision}"}


class ReviewIn(BaseModel):
    accept: bool
    comment: str = ""


@router.post("/api/app/sessions/{sid}/review")
def review(sid: str, body: ReviewIn, aihr_user: str | None = Cookie(None)):
    """FR-017: HR принимает или отклоняет результат проверки отчёта (решение, автор, время)."""
    u = user(aihr_user); need(u, "review")
    sess(sid)
    store.x("INSERT INTO reviews(session_id, accept, comment, author, created_at) VALUES(?,?,?,?,?)",
            (sid, int(body.accept), body.comment, u["name"], now_iso()))
    return {"ok": True}


class FeedbackIn(BaseModel):
    text: str
    rating: int


@router.post("/api/app/sessions/{sid}/feedback")
def feedback(sid: str, body: FeedbackIn, aihr_user: str | None = Cookie(None)):
    """FR-032: пожелания и рейтинг 0–100 (вне диапазона — отказ)."""
    u = user(aihr_user); need(u, "feedback")
    sess(sid)
    if not 0 <= body.rating <= 100:
        raise HTTPException(422, "Рейтинг должен быть от 0 до 100")
    store.x("INSERT INTO feedback(session_id, text, rating, author, created_at) VALUES(?,?,?,?,?)",
            (sid, body.text, body.rating, u["name"], now_iso()))
    return {"ok": True}


class ReportEditIn(BaseModel):
    content: dict


@router.post("/api/app/sessions/{sid}/reports/{kind}")
def edit_report(sid: str, kind: str, body: ReportEditIn, aihr_user: str | None = Cookie(None)):
    """FR-022: исправление отчёта сохраняется новой версией человека (автор, время), AI-версия не перезаписывается."""
    u = user(aihr_user); need(u, "control"); need(u, "hr_report" if kind == "hr" else "mgr_report")
    if kind not in ("hr", "manager"):
        raise HTTPException(400)
    last = store.one("SELECT MAX(version) AS v FROM reports WHERE session_id=? AND kind=?", (sid, kind))
    ver = int(last["v"] or 0) + 1
    docx, pdf = media.render_report(DATA, sid, kind, ver, body.content, engine.values(sid))
    store.x("INSERT INTO reports(session_id, kind, version, source, author, created_at, content, docx, pdf) VALUES(?,?,?,?,?,?,?,?,?)",
            (sid, kind, ver, "человек", u["name"], now_iso(), json.dumps(body.content, ensure_ascii=False), docx, pdf))
    store.event(sid, u["name"], "report_edit", {"kind": kind, "version": ver})
    return {"ok": True, "version": ver}


@router.post("/api/app/sessions/{sid}/finalize-files")
def finalize_files(sid: str, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "archive")
    return _finalize(sid)


def _finalize_marker(sid: str) -> Path:
    return DATA / "sessions" / sid / "recording" / ".finalize_done"


def _finalize(sid: str) -> dict:
    v = engine.values(sid)
    out = {"transcripts": media.write_transcripts(store, DATA, sid, v)}
    try:
        out["recording"] = media.build_recording(store, DATA, sid)
    except Exception as exc:  # noqa: BLE001
        out["recording_error"] = str(exc)
        log.warning("build_recording %s: %s", sid, exc)
    store.event(sid, "system", "files", out)
    try:
        m = _finalize_marker(sid)
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(json.dumps({"ts": time.time(), "ok": "recording_error" not in out}, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return out


# ---------------------------------------------------------------- candidate (no account, link token)
def by_token(token: str) -> dict:
    s = store.session_by_token(token)
    if not s:
        raise HTTPException(404, "Ссылка недействительна")
    return s


def _bot_phase(s: dict) -> dict:
    """Где бот AI-HR относительно встречи в Телемосте: для страницы кандидата и статуса у сотрудников."""
    if not telemost_link.needs_bot(s["id"]):
        return {"needed": False, "in_call": False}
    inp = json.loads(s.get("input") or "{}")
    T = scheduler.start_ts(inp)
    join_ts = (T - scheduler.BOT_LEAD_MIN * 60) if T else None
    st = telemost_link.bot_live(s["token"]) if not s.get("interview_ended") else {}
    inc = telemost_link.in_call(st)
    bot_done = str(st.get("status") or "").startswith(BOT_DONE)
    hhmm = scheduler.local(join_ts)[-5:] if join_ts else ""
    was = bool(telemost_link.room(s["id"]).get("joined_at"))
    if _final_state(s, {"bot_done": bot_done}):
        label, inc = _final_state(s, {"bot_done": bot_done}), False
    elif inc:
        label = "AI-HR в звонке"
    elif waiting(s).get("kind") == "failed" or s.get("error"):
        label = "Технический сбой — собеседование продолжится после восстановления"
    elif was and s.get("interview_started"):
        label = "AI-HR переподключается…"        # бот был во встрече во время собеседования и вышел/упал
    elif join_ts and time.time() >= join_ts:
        label = "AI-HR подключается к встрече…"
    else:
        label = f"AI-HR подключится в {hhmm}" if hhmm else "AI-HR подключится за 5 минут до начала"
    return {"needed": True, "in_call": inc, "label": label, "join_at": hhmm, "start": scheduler.local(T), "bot_done": bot_done,
            "rejoining": bool(was and s.get("interview_started") and not inc and not _final_state(s, {"bot_done": bot_done})
                              and not (waiting(s).get("kind") == "failed" or s.get("error")))}


BOT_DONE = ("собеседование завершено", "кандидат отказался", "кандидат не явил", "превышено время", "бот вышел")


def _final_state(s: dict, bp: dict | None = None) -> str | None:
    """Встреча окончена (завершено, кандидат не пришёл, отказ, отмена, бот вышел после конца) — ссылку больше не выдаём."""
    st = s.get("status") or ""
    w = waiting(s).get("kind")
    if re.search(r"Отказ", st):
        return "Собеседование не состоится"
    if re.search(r"не пришёл|не явил", st):
        return "Собеседование не состоялось"
    if re.search(r"не создана|не принято|Не хватает|отмен", st, re.I) or s.get("retention") == "deleted":
        return "Собеседование не состоится"
    if s.get("interview_ended") or s.get("ended_at") or w in ("finished", "decision"):
        return "Собеседование завершено"
    if bp and bp.get("bot_done"):
        return "Собеседование завершено"
    return None


def _cand_telemost_link_ok(s: dict) -> bool:
    """Ссылка Телемоста уже доступна кандидату (как в cand_state: согласие + бот во встрече / браузер)."""
    if s.get("interview_ended") or s.get("ended_at") or _final_state(s):
        return False
    if not consent_given(s["id"]):
        return False
    bp = _bot_phase(s)
    if not bp.get("needed"):
        return True  # резерв браузер — «комната» это страница интервью
    return bool(bp.get("in_call"))


def _bot_status_text(s: dict, status: str) -> str:
    w = waiting(s).get("kind")
    if w not in ("arrival", "consent", "bot_wait", "slot_wait", "ready", "answer", "hr_control", "reconnect"):
        return status
    inp = json.loads(s.get("input") or "{}")
    T = scheduler.start_ts(inp)
    when = scheduler.local(T) if T else ""
    slot_ok = scheduler.slot_opened(inp)
    link_ok = _cand_telemost_link_ok(s)
    has_speech = _has_candidate_speech(s["id"])

    # ссылка Телемоста уже у кандидата — ждём, что он зайдёт / начнёт
    if link_ok and w in ("bot_wait", "ready", "arrival", "consent") and not has_speech:
        return "Ожидается подключение кандидата"

    # время ещё не настало — без «ожидается подключение»
    if not slot_ok and w in ("arrival", "consent", "slot_wait", "bot_wait", "ready") and not has_speech:
        return f"Встреча запланирована{(' · ' + when + ' Екб') if when else ''}"

    # согласие до входа бота / слота после T0
    if w == "consent":
        return status
    if w == "slot_wait":
        return f"Встреча запланирована{(' · ' + when + ' Екб') if when else ''}"
    if w in ("ready", "answer") and not slot_ok and not has_speech:
        return f"Встреча запланирована{(' · ' + when + ' Екб') if when else ''}"

    bp = _bot_phase(s)
    if w == "arrival":
        return f"Встреча запланирована{(' · ' + when + ' Екб') if when else ''}"
    if not bp["needed"] or bp["in_call"] or _final_state(s, bp):
        return status
    if w == "bot_wait" or (w in ("answer", "ready") and not bp["rejoining"]):
        return "Согласие получено — " + bp["label"]
    return status + " · " + bp["label"]


def _bot_joined_hook(sid: str) -> None:
    """Бот во встрече → сразу к вопросу «готов?» (старт сценария — по подтверждению кандидата, можно раньше слота)."""
    s = store.session(sid)
    if not s:
        return
    try:
        _resume(sid, "bot_joined", "AI-HR (бот во встрече)", "AI-HR вошёл во встречу — вопрос готовности",
                ("bot_wait", "slot_wait"))
    except HTTPException as exc:
        log.info("bot_joined resume skipped for %s: %s", sid, exc.detail)


def _slot_open_hook(sid: str) -> None:
    """Наступило назначенное время: снимаем slot_wait → дальше бот или сразу вопросы."""
    try:
        _resume(sid, "slot_open", "AI-HR (планировщик)", "наступило время собеседования", ("slot_wait",))
    except HTTPException as exc:
        log.info("slot_open resume skipped for %s: %s", sid, exc.detail)


@router.get("/api/app/c/{token}")
def cand_state(token: str, request: Request, after: int = 0):
    s = by_token(token)
    w = waiting(s)
    inv = json.loads(s["invitation"] or "{}")
    msgs = store.q("SELECT id, ts, speaker, text, kind, audio, duration, meta FROM messages WHERE session_id=? AND id>? "
                   "AND kind!='system' ORDER BY id", (s["id"], after))
    for m in msgs:
        meta = json.loads(m.pop("meta") or "{}")
        m["tts"] = meta.get("tts")
        m["played_at"] = meta.get("played_at")  # бот при rejoin не должен заново озвучивать
        m["has_audio"] = bool(m.pop("audio"))
        m["confidence"] = meta.get("confidence")
    ok = consent_given(s["id"])
    bp = _bot_phase(s)
    # ссылка на встречу в Телемосте — только когда согласие записано И бот AI-HR действительно в звонке
    fin = _final_state(s, bp)
    link_ok = ok and not fin and (not bp["needed"] or bp["in_call"])
    if not link_ok:
        inv = {k: v for k, v in inv.items() if not (isinstance(v, str) and "telemost" in v.lower())}
        ph = ("[встреча завершена]" if fin else "[ссылка появится после согласия]" if not ok
              else "[ссылка появится, когда AI-HR подключится к встрече]")
        for m in msgs:
            m["text"] = re.sub(r"https?://telemost\.yandex\.\S+", ph, m.get("text") or "")
    if bp["needed"]:
        is_bot = request.headers.get("user-agent", "").startswith("python-httpx")   # сам бот AI-HR (aihr_telemost)
        if not is_bot:
            # в транскрипции кандидата реплики AI-HR появляются только после того, как бот произнёс их во встрече
            shown = []
            for m in msgs:
                if m["speaker"] == "AI-HR" and not str(m.get("tts") or "").startswith("error"):
                    pm = store.one("SELECT meta FROM messages WHERE id=?", (m["id"],)) or {}
                    if "played_at" not in (pm.get("meta") or ""):
                        break
                shown.append(m)
            msgs = shown
        if bp["in_call"] and w.get("kind") == "bot_wait" and not s["busy"]:
            _bot_joined_hook(s["id"])      # бот уже во встрече (например, вошёл до согласия) — начинаем вопросы
    inp = json.loads(s.get("input") or "{}")
    T = scheduler.start_ts(inp)
    slot_ok = scheduler.slot_opened(inp)
    return {"status": s["status"], "waiting": w.get("kind"), "busy": bool(s["busy"]), "invitation": inv, "consent_given": ok,
            "consent_text": CONSENT_TEXT, "consent_version": G.CONSENT_TEXT_VERSION, "consent_button": G.CONSENT_BUTTON,
            "ai_notice": G.AI_NOTICE, "messages": msgs,
            "ended": bool(s.get("interview_ended")) or bool(s.get("ended_at")) or w.get("kind") in ("finished", "decision") or bool(fin),
            "final": fin,
            "started": bool(s.get("interview_started")), "room": _room_public(s, link_ok),
            "slot_opened": slot_ok, "slot_starts_at": scheduler.local(T) if T else "",
            "bot": {k: bp.get(k) for k in ("needed", "in_call", "label", "join_at", "start", "rejoining")},
            "mails": [{k: m[k] for k in ("label", "sent_at", "subject", "delivery")} for m in scheduler.mails(s["id"])]}


def consent_given(sid: str) -> bool:
    """Согласие записано и не было отказа (после отказа ссылка не выдаётся никогда)."""
    rows = store.q("SELECT agreed FROM consents WHERE session_id=?", (sid,))
    return bool(rows) and all(r["agreed"] for r in rows)


def _room_public(s: dict, consent_ok: bool = False) -> dict:
    r = telemost_link.room(s["id"])
    out = {k: r.get(k) for k in ("mode", "join_url", "fallback")} if r else {}
    if out.get("mode") == "telemost" and not consent_ok:
        out["join_url"] = ""
    return out


@router.post("/api/app/c/{token}/join")
def cand_join(token: str):
    s = by_token(token)
    if waiting(s).get("kind") != "arrival":
        return {"ok": True, "note": "уже подключены"}
    return _resume(s["id"], "да", "кандидат", "кандидат подключился к видеозвонку", ("arrival",))


class ConsentIn(BaseModel):
    agree: bool
    test_by: str = ""     # admin test consent (ТЗ: только на тестовых данных)


@router.post("/api/app/c/{token}/consent")
def cand_consent(token: str, body: ConsentIn, request: Request, aihr_user: str | None = Cookie(None)):
    """FR-005 / FR-025: отдельный текст согласия, кнопка, время, версия, событие нажатия — отдельно от записи.
    Сотрудник с cookie без test_by → 403. Кандидатская страница шлёт consent без cookie (credentials:omit).
    Админ на тестовых данных — только с явным test_by."""
    s = by_token(token)
    actor, test_only = "кандидат", 0
    uid = cookie_uid(aihr_user)
    if uid and not body.test_by:
        raise HTTPException(403, "Согласие подтверждает только кандидат (администратор — только на тестовых данных)")
    if body.test_by and uid:
        u = store.one("SELECT * FROM users WHERE id=?", (uid,))
        if u and "consent_test" not in PERMS.get(u["role"], set()):
            raise HTTPException(403, "Согласие подтверждает только кандидат (администратор — только на тестовых данных)")
        if u:
            actor, test_only = f"{u['name']} (администратор, тестовые данные)", 1
    reply = G.CONSENT_BUTTON if body.agree else "нет, не даю"
    res = _resume(s["id"], reply, actor, "согласие" if body.agree else "отказ от согласия", ("consent",))
    store.x("INSERT INTO consents(session_id, candidate_id, agreed, text_version, text, button, clicked_at, event, actor, user_agent, test_only) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (s["id"], s["candidate_id"], int(body.agree), G.CONSENT_TEXT_VERSION, CONSENT_TEXT, G.CONSENT_BUTTON, now_iso(),
             f"нажата кнопка «{G.CONSENT_BUTTON}»" if body.agree else "нажата кнопка «Отказаться»", actor,
             request.headers.get("user-agent", "")[:200], test_only))
    return res


NOISE_COUNT: dict = {}     # подряд идущие шумовые реплики по сессии


@router.post("/api/app/c/{token}/audio")
async def cand_audio(token: str, file: UploadFile = File(...), spoken_at: float = Form(0.0)):
    """Voice reply: audio is saved on the server first (FR-012), then ASR (GigaAM v3), then the graph is resumed
    with a 'voice' event {text, asr_confidence} — routing by confidence is done by the graph (FR-008)."""
    s = by_token(token)
    w = waiting(s)
    t_recv = time.time()
    d = DATA / "sessions" / s["id"] / "audio"
    d.mkdir(parents=True, exist_ok=True)
    raw = d / f"cand_{int(t_recv * 1000)}{Path(file.filename or 'a.webm').suffix or '.webm'}"
    raw.write_bytes(await file.read())
    import anyio
    res = await anyio.to_thread.run_sync(voice.transcribe, raw)
    if not res["speech"]:
        store.event(s["id"], "кандидат", "no_speech", {"file": raw.name})
        return {"speech": False, "text": "", "note": "Речь не обнаружена — уверенность не назначается (FR-008)"}
    # «Алло» / «слышите?» — всегда ответить, граф не трогаем (любой этап, даже busy)
    if dialogue.is_hearing_check(res["text"]):
        meta = {"confidence": res["confidence"], "asr_seconds": res["seconds"],
                "spoken_at": spoken_at or (t_recv - res["duration"]), "received_at": t_recv,
                "hearing_check": True}
        store.message(s["id"], "кандидат", res["text"], kind="notice", audio=str(raw),
                      duration=res["duration"], meta=meta)
        engine._bot_say(s["id"], "Да, я вас слышу.", kind="notice")
        store.event(s["id"], "кандидат", "hearing_check", {"text": res["text"], "waiting": w.get("kind")})
        return {"speech": True, "hearing_check": True, "text": res["text"],
                "confidence": res["confidence"], "asr_seconds": res["seconds"]}
    if dialogue.is_noise(res["text"], res["confidence"]):
        n = NOISE_COUNT.get(s["id"], 0) + 1
        NOISE_COUNT[s["id"]] = n
        store.event(s["id"], "кандидат", "asr_noise", {"file": raw.name, "text": res["text"], "confidence": res["confidence"], "n": n})
        if n == 2:
            engine._bot_say(s["id"], "Не расслышал, повторите, пожалуйста.", kind="notice")
        return {"speech": False, "text": "", "note": "Шум распознавания — реплика не передана AI-HR"}
    NOISE_COUNT.pop(s["id"], None)
    # ранний старт / обычный ответ — только на ready/answer
    if s["busy"]:
        raise HTTPException(409, "AI-HR ещё обрабатывает предыдущий шаг")
    if w.get("kind") == "slot_wait":
        try:
            _resume(s["id"], "slot_open", "кандидат", "кандидат на связи — ранний старт", ("slot_wait",))
        except HTTPException:
            pass
        s = by_token(token)
        w = waiting(s)
    if w.get("kind") not in ("answer", "ready"):
        return {"speech": False, "text": res["text"], "note": f"сейчас этап «{w.get('kind') or '—'}» — реплика не в граф"}
    meta = {"confidence": res["confidence"], "asr_seconds": res["seconds"], "spoken_at": spoken_at or (t_recv - res["duration"]),
            "received_at": t_recv, "unintelligible": res["confidence"] < G.ASR_MIN_CONFIDENCE}
    store.message(s["id"], "кандидат", res["text"], kind="answer", audio=str(raw), duration=res["duration"], meta=meta)
    ev = {"kind": "voice", "text": res["text"], "asr_confidence": res["confidence"]}
    if PENDING_EDITS.get(s["id"]):
        ev["hr_edits"] = PENDING_EDITS.pop(s["id"])
    engine.submit(s["id"], ("resume", ev), "кандидат", "голосовая реплика")
    return {"speech": True, "text": res["text"], "confidence": res["confidence"], "asr_seconds": res["seconds"]}


@router.post("/api/app/c/{token}/event")
def cand_event(token: str, kind: str = Form(...)):
    s = by_token(token)
    if kind == "disconnect":
        return _resume(s["id"], {"kind": "disconnect"}, "кандидат", "обрыв связи", ("answer", "ready"))
    if kind == "reconnect":
        return _resume(s["id"], {"kind": "reconnect"}, "кандидат", "переподключение", ("reconnect",))
    if kind in ("decline", "cancel"):
        # отмена до начала: с любого пре-старта (приглашение / согласие / ожидание слота / бота / ready)
        if _can_cancel_prestart(s):
            return _cancel_session(s["id"], "кандидат", by_candidate=True)
        raise HTTPException(409, "Отменить можно только до начала собеседования")
    raise HTTPException(400)


@router.post("/api/app/c/{token}/played/{mid}")
def cand_played(token: str, mid: int):
    s = by_token(token)
    # после конца интервью бот/rejoin не должен ставить played_at «сейчас» —
    # иначе таймлайн записи раздувается на десятки часов и OOM при миксе
    if s.get("interview_ended") or s.get("ended_at"):
        return {"ok": True, "skipped": "ended"}
    m = store.one("SELECT meta FROM messages WHERE id=? AND session_id=?", (mid, s["id"]))
    if m:
        meta = json.loads(m["meta"] or "{}")
        meta.setdefault("played_at", time.time())
        store.x("UPDATE messages SET meta=? WHERE id=?", (json.dumps(meta, ensure_ascii=False), mid))
    return {"ok": True}


@router.get("/api/app/c/{token}/tts/{mid}")
def cand_tts(token: str, mid: int):
    s = by_token(token)
    m = store.one("SELECT audio FROM messages WHERE id=? AND session_id=? AND speaker='AI-HR'", (mid, s["id"]))
    if not m or not m["audio"]:
        raise HTTPException(404, "Озвучка ещё готовится")
    return FileResponse(m["audio"], media_type="audio/wav")


@router.post("/api/app/c/{token}/camera")
async def cand_camera(token: str, file: UploadFile = File(...)):
    s = by_token(token)
    d = DATA / "sessions" / s["id"] / "recording"
    d.mkdir(parents=True, exist_ok=True)
    (d / "camera.webm").write_bytes(await file.read())
    return {"ok": True}


@router.post("/api/app/c/{token}/remote_dump")
async def cand_remote_dump(token: str, file: UploadFile = File(...),
                           started_at: float = Form(0.0), rate: int = Form(16000), append: int = Form(1)):
    """Непрерывный PCM remote (кандидат) из Телемост-бота → telemost_remote.wav для микса записи."""
    s = by_token(token)
    d = DATA / "sessions" / s["id"] / "recording"
    d.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    if not raw:
        return {"ok": True, "bytes": 0}
    pcm_path = d / "telemost_remote.pcm"
    meta_path = d / "telemost_remote.meta.json"
    mode = "ab" if append and pcm_path.exists() else "wb"
    with open(pcm_path, mode) as f:
        f.write(raw)
    meta = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta = {}
    if not meta.get("started_at") and started_at:
        meta["started_at"] = float(started_at)
    meta["rate"] = int(rate or 16000)
    meta["bytes"] = pcm_path.stat().st_size
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    # собираем WAV с заголовком (перезаписываем целиком — дешево относительно PCM)
    sr = int(meta["rate"])
    pcm = pcm_path.read_bytes()
    import wave as _wave
    wav_path = d / "telemost_remote.wav"
    with _wave.open(str(wav_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return {"ok": True, "bytes": len(pcm), "wav": str(wav_path)}


@router.post("/api/app/c/{token}/tts-preview")
def cand_notice_tts(token: str):
    """AI notice read aloud before recording (ТЗ 4.3.1)."""
    s = by_token(token)
    p = DATA / "sessions" / s["id"] / "audio" / "notice.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        voice.synthesize(G.AI_NOTICE, p)
    return FileResponse(p, media_type="audio/wav")


# ---------------------------------------------------------------- settings, summary, retention
@router.get("/api/app/settings")
def get_settings(aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "settings")
    s = settings()
    s["fixed_prompt"] = "скрыт (FR-031: фиксированная часть промпта со шкалой 0–100 недоступна для изменения)"
    s["consent_text"] = CONSENT_TEXT
    s["voice"] = voice.STATUS
    return s


class SettingsIn(BaseModel):
    values: dict


EDITABLE = {"llm_model", "asr_min_confidence", "min_judge_score", "default_time_limit_min", "retention_full_days",
            "retention_short_days", "score_descriptions", "score_mode", "tts_speaker"}


@router.put("/api/app/settings")
def put_settings(body: SettingsIn, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "settings")
    bad = set(body.values) - EDITABLE
    if bad:
        raise HTTPException(403, f"Эти настройки не редактируются: {', '.join(sorted(bad))}")
    if ({"retention_full_days", "retention_short_days"} & set(body.values)) and "retention" not in PERMS[u["role"]]:
        raise HTTPException(403, "Сроки хранения меняет только администратор")
    for k, val in body.values.items():
        store.set_setting(k, val, u["name"])
    apply_settings(settings())
    return settings()


@router.get("/api/app/summary")
def summary(aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "hr_report")
    rows = store.q("SELECT * FROM sessions WHERE retention!='deleted'")
    by_status: dict = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    fb = store.q("SELECT rating FROM feedback")
    return {"sessions": len(rows), "by_status": by_status, "feedback_count": len(fb),
            "avg_agent_rating": round(sum(f["rating"] for f in fb) / len(fb), 1) if fb else None,
            "notifications": store.q("SELECT session_id, to_role, text, created_at FROM notifications ORDER BY id DESC LIMIT 20")
            if "launch" in PERMS[u["role"]] else []}


@router.post("/api/app/retention/run")
def retention(dry_run: bool = True, aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "retention")
    s = settings()
    return {"dry_run": dry_run, "actions": media.run_retention(store, DATA, int(s["retention_full_days"]),
                                                               int(s["retention_short_days"]), u["name"], dry_run)}


@router.get("/api/app/deletion-log")
def deletion_log(aihr_user: str | None = Cookie(None)):
    u = user(aihr_user); need(u, "settings")
    return store.q("SELECT * FROM deletion_log ORDER BY id DESC")


@router.get("/api/app/graphs")
def graphs(aihr_user: str | None = Cookie(None)):
    user(aihr_user)
    g = engine.graph.get_graph()
    return {"nodes": list(g.nodes), "edges": [[e.source, e.target, bool(e.conditional)] for e in g.edges],
            "images": sorted(p.name for p in (STATIC / "graphs").glob("*.png")) if (STATIC / "graphs").exists() else []}


# auto-finalize files when the interview ends (transcripts + recording are built once the call is closed)
def _finalizer():
    done = set()
    while True:
        time.sleep(5)
        try:
            for s in store.q("SELECT id, waiting, busy FROM sessions WHERE interview_ended IS NOT NULL"):
                sid = s["id"]
                if sid in done:
                    continue
                # уже есть m4a/mp4 или маркер прошлой попытки — не пересобирать при каждом рестарте
                if media.recording_ready(DATA, sid) or _finalize_marker(sid).exists():
                    done.add(sid)
                    continue
                if json.loads(s["waiting"] or "{}").get("kind") in ("decision", "finished") and not s["busy"]:
                    try:
                        _finalize(sid)
                    except Exception:  # noqa: BLE001
                        log.exception("finalize failed for %s", sid)
                        try:
                            m = _finalize_marker(sid)
                            m.parent.mkdir(parents=True, exist_ok=True)
                            m.write_text(json.dumps({"ts": time.time(), "ok": False}, ensure_ascii=False), encoding="utf-8")
                        except Exception:  # noqa: BLE001
                            pass
                    done.add(sid)
        except Exception:  # noqa: BLE001
            log.exception("finalizer")


threading.Thread(target=_finalizer, daemon=True, name="aihr-finalizer").start()


def _sched_no_show(sid: str) -> None:
    """Планировщик / дочистка: прошло 20 мин после начала — статус «кандидат не явился», не «идёт»."""
    try:
        _mark_no_show(sid, "AI-HR (планировщик)", manual=False)
    except HTTPException as exc:
        log.info("no-show skipped for %s: %s", sid, exc.detail)


scheduler.HOOKS["no_show"] = _sched_no_show
scheduler.HOOKS["bot_joined"] = _bot_joined_hook
scheduler.HOOKS["slot_open"] = _slot_open_hook
scheduler.start()
threading.Thread(target=voice.warmup, daemon=True, name="aihr-voice-warmup").start()

CONSENT_TEXT = (
    "СОГЛАСИЕ НА ОБРАБОТКУ ПЕРСОНАЛЬНЫХ ДАННЫХ\n"
    "Оператор: отдел подбора персонала, проводящий собеседование (AI-HR). Я добровольно даю оператору согласие на обработку моих имени, контактов, резюме, изображения, "
    "голоса, ответов, вопросов, транскрипции и результатов первичного собеседования для организации и проведения первичного "
    "собеседования и подготовки отчётов HR-специалиста. Разрешаю сбор, запись, систематизацию, хранение, уточнение, извлечение, "
    "использование, удаление и уничтожение этих данных с автоматизацией и без неё. Во время видеозвонка система записывает "
    "изображение и звук после моего подтверждения. Из аудиозаписи система получает текст моих ответов и вопросов с отметками "
    "времени. Записи с обработанной речью и отчеты хранятся на сервере компании. Доступ к материалам предоставляется "
    "уполномоченным сотрудникам в пределах их прав. Материалы не раскрываются неопределённому кругу лиц. Предварительные оценки "
    "проверяет HR-специалист; агент не принимает решение о найме.\n"
    "Аудио- и видеозаписи, транскрипция и полные результаты хранятся один месяц после окончания первичного собеседования. "
    "После удаления видео, аудио, транскрипции и полных ответов карточка, согласие и краткие отчёты хранятся ещё три месяца. "
    "Я могу отозвать согласие по указанному контакту оператора.\n"
    "Нажимая «Даю согласие на обработку данных», подтверждаю, что прочитал этот отдельный текст и согласен с описанной обработкой."
)
