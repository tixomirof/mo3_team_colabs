"""Session driver: every AI-HR session is one LangGraph thread of the notebook's InterviewOrchestrator.
The app never changes graph state directly: it only calls graph.stream(init) to start and
graph.stream(Command(resume=...)) to answer the interrupt the graph is waiting on. State is persisted by SqliteSaver."""
from __future__ import annotations

import json
import logging
import os
import queue
import smtplib
import socket
import sqlite3
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from . import graphs_nb as G
from . import telemost_link, scheduler, question_history, dialogue
from . import report_labels  # noqa: F401  (app-level: Russian, non-technical DOCX/PDF report blocks)
from . import voice
from .store import Store, now_iso

log = logging.getLogger("aihr.engine")

# ---- устойчивость шагов графа: автоповтор временных сбоев, понятная ошибка для сотрудников
STEP_RETRIES = int(os.environ.get("AIHR_STEP_RETRIES", "2"))          # автоповторы шага при временном сбое
STEP_BACKOFF_S = float(os.environ.get("AIHR_STEP_BACKOFF_S", "3"))    # пауза: 3 с, затем 6 с
_TRANSIENT_NAMES = {"ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout", "PoolTimeout", "ReadError",
                    "WriteError", "RemoteProtocolError", "TimeoutException", "APIConnectionError", "APITimeoutError",
                    "ServiceUnavailableError", "SMTPServerDisconnected", "SMTPConnectError", "BrokenPipeError",
                    "ConnectionResetError", "ConnectionRefusedError", "ConnectionAbortedError", "IncompleteRead"}
_TRANSIENT_TEXT = ("after shutdown", "executor shutdown", "event loop is closed", "connection refused", "timed out",
                   "server disconnected", "connection reset", "temporarily unavailable", "name or service not known",
                   "502 bad gateway", "503 service unavailable", "model is loading", "playwright timeout")
STAFF_ERR_TRANSIENT = ("Шаг не выполнен из-за временного технического сбоя (связь с моделью, почтой или Телемостом "
                       "либо перезапуск сервиса); автоматические повторы не помогли. Все данные сохранены — нажмите "
                       "«Повторить шаг», чтобы продолжить с того же места.")
STAFF_ERR_OTHER = ("Шаг не выполнен из-за ошибки. Все данные сохранены — нажмите «Повторить шаг»; если ошибка "
                   "повторится, обратитесь к администратору.")


def is_transient(exc: BaseException) -> bool:
    """Временный сбой (пул потоков закрыт, таймаут, нет связи с Ollama/SMTP/Телемостом) — шаг можно повторить."""
    seen, e = set(), exc
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        if isinstance(e, (TimeoutError, ConnectionError, socket.timeout, smtplib.SMTPServerDisconnected,
                          smtplib.SMTPConnectError)):
            return True
        if type(e).__name__ in _TRANSIENT_NAMES:
            return True
        msg = str(e).lower()
        if any(t in msg for t in _TRANSIENT_TEXT):
            return True
        e = e.__cause__ or e.__context__
    return False


def staff_error(error: str | None, transient: bool | None = None) -> str | None:
    if not error:
        return None
    if transient is None:
        transient = any(t in error.lower() for t in _TRANSIENT_TEXT) or any(n in error for n in _TRANSIENT_NAMES)
    return STAFF_ERR_TRANSIENT if transient else STAFF_ERR_OTHER


class _Interrupted(Exception):
    """Шаг прерван остановкой сервиса — будет продолжен автоматически после запуска."""

STATUS_RU = {
    "AWAITING_VALID_RESUME": "Резюме не принято",
    "AWAITING_TASK_DETAILS": "Не хватает данных задания",
    "INVITATION_NOT_SENT": "Встреча не создана, приглашение не отправлено",
    "CANDIDATE_NOT_ARRIVED": "Кандидат не явился",
    "CONSENT_DECLINED": "Отказ от участия (согласие не дано)",
    "CANCELLED": "Собеседование отменено",
    "INVITED": "Приглашение отправлено",
    "CONSENT_GRANTED": "Согласие получено",
}
WAIT_RU = {
    # «ожидается подключение кандидата» — только когда ссылка Телемоста уже у кандидата (см. _bot_status_text)
    "arrival": "Встреча запланирована",
    "consent": "Ожидается согласие кандидата",
    "slot_wait": "Встреча запланирована",
    "bot_wait": "Ожидается подключение AI-HR к встрече",
    "ready": "Ожидается готовность кандидата начать собеседование",
    "answer": "Идёт собеседование — AI-HR ждёт ответа кандидата",
    "hr_control": "Пауза: разговор ведёт HR-специалист",
    "reconnect": "Обрыв связи — ожидается переподключение",
    "decision": "Отчёты готовы — ожидается решение",
}


def waiting_kind(value) -> str:
    v = value if isinstance(value, dict) else {"say": str(value)}
    if v.get("await_slot"):
        return "slot_wait"
    if v.get("await_bot"):
        return "bot_wait"
    if v.get("await_ready"):
        return "ready"
    if "consent_button" in v:
        return "consent"
    if "invitation" in v:
        return "arrival"
    if "hr_report" in v or "manager_report" in v:
        return "decision"
    ev = v.get("events") or []
    if "reconnect" in ev and "voice" not in ev:
        return "reconnect"
    if ev and set(ev) <= {"hr_return", "call_ended"}:
        return "hr_control"
    return "answer"


def build_graph(checkpointer):
    """Exactly the notebook's cell 64 assembly, but with a persistent checkpointer."""
    return G.build_orchestrator(G.build_preparation_graph(), G.build_invitation_graph(),
                                G.build_interview_graph(G.answer_candidate_graph),
                                G.build_completion_graph(G.reports_graph), checkpointer=checkpointer)


class Engine:
    def __init__(self, store: Store, data_dir: Path):
        self.store = store
        self.data_dir = data_dir
        telemost_link.install(store, data_dir)   # real Telemost instead of the notebook's test link
        scheduler.install(store)                 # invitations, reminders, bot join at T-5
        question_history.install(store)          # versions of each question: critic -> editor -> re-check
        dialogue.install()                       # repeat / clarify / non-answer, vacancy card in candidate Q&A
        self.conn = sqlite3.connect(str(data_dir / "checkpoints.sqlite"), check_same_thread=False)
        self.saver = SqliteSaver(self.conn)
        self.saver.setup()
        self.graph = build_graph(self.saver)
        self.run_lock = threading.Lock()          # one graph step at a time: one GPU, one Ollama model
        self.queues: dict[str, queue.Queue] = {}
        self._pool_lock = threading.Lock()
        self._tts_pool: ThreadPoolExecutor | None = None   # создаётся лениво и пересоздаётся, если был закрыт
        self.settings_fn = lambda: {}
        self._stop = False
        threading.Thread(target=self._timer, daemon=True, name="aihr-timer").start()
        # шаги, которые выполнялись при остановке контейнера (busy=1), продолжаются с чекпоинта после запуска
        self._to_resume = [r["id"] for r in self.store.q("SELECT id FROM sessions WHERE busy=1")]
        self.store.x("UPDATE sessions SET busy=0 WHERE busy=1")
        threading.Thread(target=self._recover, daemon=True, name="aihr-recover").start()

    # ---------------------------------------------------------------- self-healing pool
    def tts_executor(self) -> ThreadPoolExecutor:
        """Общий пул озвучки: если его кто-то закрыл (shutdown), создаётся новый — «cannot schedule new futures
        after shutdown» больше не роняет шаг графа."""
        with self._pool_lock:
            p = self._tts_pool
            if p is None or getattr(p, "_shutdown", False) or getattr(p, "_broken", False):
                if p is not None:
                    log.warning("TTS pool was shut down — recreating it")
                p = self._tts_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
            return p

    @property
    def tts_pool(self) -> ThreadPoolExecutor:      # совместимость со старым кодом
        return self.tts_executor()

    def submit_bg(self, fn, *args) -> bool:
        for _ in range(2):
            try:
                self.tts_executor().submit(fn, *args)
                return True
            except RuntimeError as exc:
                if "shutdown" not in str(exc):
                    raise
                with self._pool_lock:
                    self._tts_pool = None         # пересоздать и попробовать ещё раз
        log.warning("background job skipped: interpreter is shutting down")
        return False

    # ---------------------------------------------------------------- graceful shutdown / recovery
    def shutdown(self) -> None:
        """Остановка контейнера: новые шаги не начинаются, выполняющиеся помечаются «прерван» (busy остаётся 1),
        после запуска они автоматически продолжаются с последнего чекпоинта LangGraph."""
        if self._stop:
            return
        self._stop = True
        try:
            scheduler.stop()
        except Exception:  # noqa: BLE001
            log.exception("scheduler stop")
        for r in self.store.q("SELECT id FROM sessions WHERE busy=1"):
            self.store.event(r["id"], "system", "interrupted",
                             {"reason": "остановка сервиса во время шага — будет продолжено после запуска"})
        log.info("engine shutdown: in-flight steps marked for auto-resume")

    def _recover(self) -> None:
        time.sleep(float(os.environ.get("AIHR_RECOVER_DELAY_S", "5")))
        for sid in self._to_resume:
            try:
                snap = self.snapshot(sid)
                if snap["interrupt"] is not None or not snap["next"] and snap["values"]:
                    self.sync(sid)                    # шаг успел завершиться — только обновить карточку
                    continue
                self.store.event(sid, "system", "auto_resume", {"reason": "перезапуск сервиса во время шага"})
                self.store.message(sid, "система", "Сервис был перезапущен во время шага — AI-HR автоматически "
                                   "продолжает с сохранённого места.", kind="system")
                self.submit(sid, ("retry", None), "система", "автовозобновление после перезапуска")
            except Exception:  # noqa: BLE001
                log.exception("auto-resume of %s failed", sid)
        # карточки сессий с ошибкой: обновить состояние, чтобы была доступна кнопка «Повторить шаг»
        for r in self.store.q("SELECT id FROM sessions WHERE error IS NOT NULL AND busy=0"):
            try:
                self.sync(r["id"])
            except Exception:  # noqa: BLE001
                log.exception("sync of %s failed", r["id"])
        self._requeue_tts()

    def _requeue_tts(self) -> None:
        try:
            rows = self.store.q("SELECT id, session_id, text FROM messages WHERE ts>? AND meta LIKE '%\"tts\": \"pending\"%'",
                                (time.time() - 2 * 3600,))
        except Exception:  # noqa: BLE001
            return
        for r in rows:
            self.submit_bg(self._tts_job, r["session_id"], r["id"], r["text"])

    def _input_for(self, sid: str, kind: str, value):
        if kind == "start":
            return value
        if kind == "resume":
            return Command(resume=value)
        # retry: продолжить с чекпоинта; если чекпоинта ещё нет (упал самый первый шаг) — начать с исходных данных
        if self.graph.get_state(self.cfg(sid)).values:
            return None
        s = self.store.session(sid) or {}
        return json.loads(s.get("input") or "{}") or None

    # ---------------------------------------------------------------- graph access
    def cfg(self, sid: str) -> dict:
        return {"configurable": {"thread_id": sid}, "recursion_limit": 300}

    def snapshot(self, sid: str) -> dict:
        """Parent state merged with the state of the running subgraph(s): while a subgraph is interrupted its
        fields (invitation, transcript, q_index...) live in the subgraph checkpoint, not yet in the parent."""
        snap = self.graph.get_state(self.cfg(sid), subgraphs=True)
        merged = dict(snap.values or {})
        interrupts = [i for t in (snap.tasks or ()) for i in (t.interrupts or ())]

        def walk(s):
            for t in (s.tasks or ()):
                sub = getattr(t, "state", None)
                if sub is not None and hasattr(sub, "values"):
                    merged.update(dict(sub.values or {}))
                    interrupts.extend(i for tt in (sub.tasks or ()) for i in (tt.interrupts or ()))
                    walk(sub)
        walk(snap)
        snap_values = merged
        it = interrupts[0] if interrupts else None
        return {"values": snap_values, "next": list(snap.next or ()),
                "interrupt": it.value if it is not None else None,
                "interrupt_id": getattr(it, "id", None) or getattr(it, "interrupt_id", None) if it is not None else None}

    def values(self, sid: str) -> dict:
        return self.snapshot(sid)["values"]

    # ---------------------------------------------------------------- submit work
    def submit(self, sid: str, payload, actor: str, label: str) -> None:
        """payload: ("start", init_state), ("resume", value) or ("retry", None) — re-run the failed step from the checkpoint."""
        self.store.event(sid, actor, "submit", {"label": label, "value": payload[1] if payload[0] == "resume" else "init"})
        q = self.queues.get(sid)
        if q is None:
            q = self.queues[sid] = queue.Queue()
            threading.Thread(target=self._worker, args=(sid, q), daemon=True, name=f"aihr-{sid}").start()
        self.store.update_session(sid, busy=1)
        q.put(payload)

    def _worker(self, sid: str, q: queue.Queue) -> None:
        while True:
            kind, value = q.get()
            interrupted = False
            try:
                if self._stop:
                    raise _Interrupted()
                self.store.update_session(sid, busy=1, error=None)
                self._step(sid, kind, value)
            except _Interrupted:
                interrupted = True
                if not self._stop:                    # при остановке событие уже записал shutdown()
                    self.store.event(sid, "system", "interrupted",
                                     {"reason": "остановка сервиса во время шага — будет продолжено после запуска"})
            except Exception as exc:  # noqa: BLE001
                transient = is_transient(exc)
                log.exception("graph step failed (transient=%s)", transient)
                self.store.update_session(sid, error=f"{exc.__class__.__name__}: {exc}"[:600])
                self.store.event(sid, "system", "error", {"error": f"{exc.__class__.__name__}: {exc}"[:600],
                                                          "tb": traceback.format_exc()[-4000:], "transient": transient,
                                                          "staff": staff_error("x", transient)})
            if interrupted:
                continue                              # busy=1 остаётся: после запуска шаг продолжится сам
            try:
                self.sync(sid)
            except Exception:  # noqa: BLE001
                log.exception("sync failed for %s", sid)
            finally:
                if q.empty():
                    self.store.update_session(sid, busy=0)

    def _step(self, sid: str, kind: str, value) -> None:
        """Один шаг графа с автоповтором временных сбоев: повтор идёт с последнего чекпоинта, а не с начала."""
        inp = self._input_for(sid, kind, value)
        attempt = 0
        while True:
            try:
                with self.run_lock:
                    if self._stop:
                        raise _Interrupted()
                    self._run(sid, inp)
                return
            except _Interrupted:
                raise
            except Exception as exc:  # noqa: BLE001
                if self._stop:
                    raise _Interrupted() from exc
                if attempt >= STEP_RETRIES or not is_transient(exc):
                    raise
                attempt += 1
                delay = STEP_BACKOFF_S * attempt
                log.warning("transient error in %s (attempt %s/%s, retry in %.0fs): %r", sid, attempt, STEP_RETRIES,
                            delay, exc)
                self.store.event(sid, "system", "auto_retry", {"attempt": attempt, "of": STEP_RETRIES, "delay_s": delay,
                                                               "error": f"{exc.__class__.__name__}: {exc}"[:400]})
                self.tts_executor()                   # самовосстановление общих ресурсов перед повтором
                time.sleep(delay)
                inp = self._input_for(sid, "retry", None)

    def _run(self, sid: str, inp) -> None:
        telemost_link.CURRENT_SID = sid
        G.LLM_LOG.clear()
        t0 = time.perf_counter()
        route = []
        closed_msg = None
        for ns, upd in self.graph.stream(inp, self.cfg(sid), stream_mode="updates", subgraphs=True):
            if not isinstance(upd, dict):
                continue
            for node, val in upd.items():
                if node == "__interrupt__":
                    continue
                path = "/".join([p.split(":")[0] for p in ns] + [node])
                route.append(path)
                self.store.update_session(sid, stage=path)
                val = val if isinstance(val, dict) else {}
                if node == "limit_warning" and val.get("call_closed_message"):
                    closed_msg = val["call_closed_message"]
                if node == "end_call":
                    # cp_end_call's bot_message is not a CompletionState channel, so the update may drop it:
                    # fall back to the same texts the notebook node uses.
                    farewell = (val.get("bot_message") or val.get("call_closed_message") or closed_msg
                                or "Спасибо за уделённое время! Первичное собеседование завершено, до свидания.")
                    self._bot_say(sid, farewell, kind="farewell")
                    self.store.update_session(sid, interview_ended=time.time())
                if node == "start_recording":
                    self.store.update_session(sid, interview_started=time.time())
                    self.store.event(sid, "AI-HR", "recording_started", {})
        calls = [{"node": c.get("node"), "seconds": round(c.get("seconds", 0), 2),
                  "prompt": (c.get("messages") or [{}])[-1].get("content", "")[:1500], "raw": str(c.get("raw"))[:1500]}
                 for c in G.LLM_LOG]
        self.store.event(sid, "graph", "step", {"route": route, "seconds": round(time.perf_counter() - t0, 1),
                                                 "llm_calls": calls})
        G.LLM_LOG.clear()

    # ---------------------------------------------------------------- state -> app tables
    def sync(self, sid: str) -> None:
        s = self.store.session(sid)
        # принудительное завершение до вопросов (отмена / неявка): не поднимать снова interrupt «идёт / ожидание»
        if s and s.get("ended_at"):
            try:
                if json.loads(s.get("waiting") or "{}").get("kind") == "finished":
                    # но решение менеджера после «без решения» пишется через update_state —
                    # status сессии всё равно нужно подтянуть (иначе вечно «Ожидает решения»)
                    v = self.values(sid) or {}
                    if v:
                        status = self.final_status(v)
                        if status and status != (s.get("status") or ""):
                            self.store.update_session(sid, status=status)
                    return
            except Exception:  # noqa: BLE001
                pass
        snap = self.snapshot(sid)
        v = snap["values"]
        it = snap["interrupt"]
        prev = json.loads(s.get("waiting") or "{}") if s else {}
        if it is not None:
            kind = waiting_kind(it)
            say = it.get("say", "") if isinstance(it, dict) else str(it)
            key = snap["interrupt_id"] or f"{kind}:{len(snap['next'])}:{hash(say)}"
            waiting = {"kind": kind, "say": say, "id": key, "nodes": snap["next"],
                       "events": it.get("events") if isinstance(it, dict) else None}
            if prev.get("id") != key:
                self.store.event(sid, "graph", "interrupt", {"kind": kind, "say": say})
                # ready тоже озвучиваем: иначе «скажите готов» только в UI, а в messages/TTS не попадает
                if kind in ("answer", "consent", "ready") and say and not say.startswith("("):
                    self._bot_say(sid, say, kind="question" if kind in ("answer", "ready") else "notice")
                elif say:
                    self.store.message(sid, "система", say, kind="system")
                if kind == "decision":
                    self._store_ai_reports(sid, v)
            status = WAIT_RU[kind]
        elif snap["next"]:
            # a node raised (e.g. Ollama was down): the checkpoint keeps the step, HR can retry it
            waiting = {"kind": "failed", "say": "", "id": None, "nodes": snap["next"]}
            status = "Шаг графа не выполнен — можно повторить"
        else:
            waiting = {"kind": "finished" if v else "none", "say": "", "id": None}
            status = self.final_status(v)
            if v.get("hr_report") or v.get("manager_report"):
                self._store_ai_reports(sid, v)
        if v.get("hr_notification") and not self.store.one(
                "SELECT id FROM notifications WHERE session_id=? AND to_role='hr'", (sid,)):
            n = v["hr_notification"]
            self.store.notify(sid, "hr", n.get("text", "Отчёты готовы"), n.get("channel", "HireOS (смоделировано)"))
        upd = {"waiting": waiting, "status": status}
        if v.get("invitation") and not (s or {}).get("invitation"):
            upd["invitation"] = v["invitation"]
        if waiting["kind"] == "finished" and not (s or {}).get("ended_at"):
            upd["ended_at"] = now_iso()
        self.store.update_session(sid, **upd)

    @staticmethod
    def final_status(v: dict) -> str:
        if v.get("decision_status"):
            return v["decision_status"].capitalize() if v["decision_status"][0].islower() else v["decision_status"]
        if v.get("stop_reason"):
            return STATUS_RU.get(v["stop_reason"], v["stop_reason"])
        if v.get("prep_status") and v.get("prep_status") != "SCENARIO_SAVED":
            return STATUS_RU.get(v["prep_status"], v["prep_status"])
        return "Подготовка"

    def _store_ai_reports(self, sid: str, v: dict) -> None:
        files = v.get("report_files") or {}
        for kind in ("hr", "manager"):
            content = v.get(f"{kind}_report")
            if not content:
                continue
            if self.store.one("SELECT id FROM reports WHERE session_id=? AND kind=? AND source='AI'", (sid, kind)):
                continue
            pdf = files.get(f"{kind}_pdf", "")
            self.store.x("INSERT INTO reports(session_id, kind, version, source, author, created_at, content, docx, pdf) "
                         "VALUES(?,?,?,?,?,?,?,?,?)",
                         (sid, kind, 1, "AI", "AI-HR", now_iso(), json.dumps(content, ensure_ascii=False),
                          files.get(f"{kind}_docx", ""), pdf if str(pdf).endswith(".pdf") else ""))

    # ---------------------------------------------------------------- bot speech
    def _bot_say(self, sid: str, text: str, kind: str) -> int:
        mid = self.store.message(sid, "AI-HR", text, kind=kind, meta={"tts": "pending"})
        self.submit_bg(self._tts_job, sid, mid, text)
        return mid

    def _tts_job(self, sid: str, mid: int, text: str) -> None:
        try:
            out = self.data_dir / "sessions" / sid / "audio" / f"bot_{mid}.wav"
            out.parent.mkdir(parents=True, exist_ok=True)
            res = voice.synthesize(text, out)
            meta = {"tts": "ready", "tts_seconds": res["seconds"], "tts_text": res["text"]}
            self.store.x("UPDATE messages SET audio=?, duration=?, meta=? WHERE id=?",
                         (str(out), res["duration"], json.dumps(meta, ensure_ascii=False), mid))
        except Exception as exc:  # noqa: BLE001
            log.exception("tts failed")
            self.store.x("UPDATE messages SET meta=? WHERE id=?", (json.dumps({"tts": f"error: {exc}"}), mid))

    # ---------------------------------------------------------------- time limit (FR-030)
    def _timer(self) -> None:
        while not self._stop:
            time.sleep(3)
            try:
                for s in self.store.q("SELECT * FROM sessions WHERE busy=0 AND interview_started IS NOT NULL "
                                      "AND interview_ended IS NULL"):
                    w = json.loads(s.get("waiting") or "{}")
                    inp = json.loads(s.get("input") or "{}")
                    limit = float(inp.get("time_limit_min") or 30) * 60
                    if time.time() - float(s["interview_started"]) < limit:
                        continue
                    if w.get("kind") == "answer":
                        self.submit(s["id"], ("resume", {"kind": "time_limit"}), "таймер", "истёк лимит времени")
                    elif w.get("kind") == "reconnect":
                        self.submit(s["id"], ("resume", {"kind": "limit_expired"}), "таймер", "истёк лимит при обрыве")
            except Exception:  # noqa: BLE001
                log.exception("timer")
