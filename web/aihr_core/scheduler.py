"""Планировщик собеседований AI-HR: приглашение, напоминания кандидату (за 24 ч и за 15 мин), подключение бота
к встрече в Телемосте за 5 минут до начала и проверка неявки. Лёгкий цикл asyncio внутри chat_web опрашивает базу
каждые 20 с; задания хранятся в SQLite (таблица schedule_jobs), поэтому переживают перезапуск контейнера. Каждое задание
сначала «захватывается» атомарным UPDATE … WHERE status='pending', поэтому одно письмо не уходит дважды."""
from __future__ import annotations

import asyncio
import html as H
import json
import logging
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

from . import graphs_nb as G
from . import mail_templates, mailer, telemost_link

log = logging.getLogger("aihr.scheduler")
POLL_S = float(os.environ.get("AIHR_SCHED_POLL_S", "20"))
BOT_LEAD_MIN = float(os.environ.get("AIHR_BOT_LEAD_MIN", "5"))
NO_SHOW_AFTER_MIN = float(os.environ.get("AIHR_NO_SHOW_AFTER_MIN", "20"))
REMINDERS = (("reminder_24h", 24 * 60), ("reminder_15m", 15))
EKB = timezone(timedelta(hours=5))
LABEL = {"invitation": "Приглашение кандидату", "invitation_update": "Обновлённое приглашение (перенос)",
         "reminder_24h": "Напоминание кандидату за 24 часа", "reminder_15m": "Напоминание кандидату за 15 минут",
         "bot_join": "Бот AI-HR входит во встречу", "no_show": "Проверка неявки (бот ждёт до начала + 20 мин)"}
STATUS = {"pending": "запланировано", "running": "выполняется", "done": "выполнено", "skipped": "пропущено",
          "cancelled": "отменено (перенос)", "error": "ошибка", "interrupted": "прервано перезапуском"}
MAIL_KINDS = ("invitation", "invitation_update", "reminder_24h", "reminder_15m")
ACTIVE = ("arrival", "consent", "bot_wait")
SCHEMA = """
CREATE TABLE IF NOT EXISTS schedule_jobs(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, kind TEXT, due REAL,
  status TEXT, plan INTEGER, created REAL, started REAL, done REAL, attempts INTEGER DEFAULT 0, info TEXT,
  UNIQUE(session_id, kind, plan));
CREATE TABLE IF NOT EXISTS mail_log(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, kind TEXT, to_addr TEXT,
  subject TEXT, body TEXT, sent_at REAL, delivery TEXT, error TEXT);
"""
STORE = None
HOOKS: dict = {}          # no_show(sid) — задаёт aihr_app (штатная ветка графа «кандидат не пришёл»)
_ORIG_SEND = G.iv_send_invitation
STOP = threading.Event()
# ---- занятость: один бот / один аккаунт Телемоста / одна локальная LLM — собеседования не пересекаются
SLOT_DEFAULT_MIN = 60     # длительность, если у сессии не задан лимит time_limit_min
SLOT_BUFFER_MIN = 15      # буфер после собеседования  # остановка контейнера: новые задания не захватываются, остаются pending в базе


# ------------------------------------------------------------------ time helpers
def tz_of(name: str | None) -> timezone:
    m = re.search(r"UTC\s*([+-−])\s*(\d{1,2})(?::(\d\d))?", name or "")
    if m:
        sign = -1 if m.group(1) in "-−" else 1
        return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3) or 0)))
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo((name or "").split()[0])  # type: ignore[return-value]
    except Exception:
        return EKB


def start_ts(inp: dict) -> float | None:
    try:
        dt = datetime.strptime(str(inp.get("interview_datetime") or "").strip(), "%Y-%m-%d %H:%M")
    except ValueError:
        return None
    return dt.replace(tzinfo=tz_of(inp.get("timezone"))).timestamp()


def local(ts: float | None) -> str:
    return datetime.fromtimestamp(ts, EKB).strftime("%d.%m.%Y %H:%M") if ts else ""


def local_s(ts: float | None) -> str:
    return datetime.fromtimestamp(ts, EKB).strftime("%d.%m.%Y %H:%M:%S") if ts else ""


# ------------------------------------------------------------------ storage
def _claim(jid: int) -> bool:
    with STORE.lock:
        cur = STORE.conn.execute("UPDATE schedule_jobs SET status='running', started=?, attempts=attempts+1 "
                                 "WHERE id=? AND status='pending'", (time.time(), jid))
        STORE.conn.commit()
        return cur.rowcount == 1


def _finish(jid: int, status: str, info: str = "", retry_in: float | None = None) -> None:
    if retry_in is not None:
        STORE.x("UPDATE schedule_jobs SET status='pending', due=?, info=? WHERE id=?", (time.time() + retry_in, info, jid))
    else:
        STORE.x("UPDATE schedule_jobs SET status=?, done=?, info=? WHERE id=?", (status, time.time(), info, jid))


def _waiting(s: dict) -> str:
    try:
        return json.loads(s.get("waiting") or "{}").get("kind") or ""
    except Exception:
        return ""


def _slot(inp: dict) -> tuple[float, float] | None:
    T = start_ts(inp)
    if not T:
        return None
    dur = int(inp.get("time_limit_min") or SLOT_DEFAULT_MIN)
    return T, T + (dur + SLOT_BUFFER_MIN) * 60


def _occupies(s: dict) -> bool:
    """Активная или запланированная сессия; завершённые, отменённые и упавшие не занимают время."""
    if s.get("retention") == "deleted" or s.get("interview_ended") or s.get("ended_at") or s.get("error"):
        return False
    if _waiting(s) in ("finished", "decision", "failed", "none"):
        return False
    return not re.search(r"Отказ|не пришёл|не создана|не принято|Не хватает", s.get("status") or "")


def find_conflict(start: float, dur_min: int | None, exclude: str | None = None):
    end = start + (int(dur_min or SLOT_DEFAULT_MIN) + SLOT_BUFFER_MIN) * 60
    for s in STORE.q("SELECT * FROM sessions ORDER BY created_at"):
        if s["id"] == exclude or not _occupies(s):
            continue
        sl = _slot(json.loads(s["input"] or "{}"))
        if sl and start < sl[1] and sl[0] < end:
            return s["id"], sl
    return None


def conflict_message(start: float, dur_min: int | None, exclude: str | None = None) -> str | None:
    c = find_conflict(start, dur_min, exclude)
    if not c:
        return None
    sid, (a, b) = c
    t = start
    for _ in range(500):          # ближайшее свободное время (шаг — конец занятого интервала, округление до 5 мин)
        cc = find_conflict(t, dur_min, exclude)
        if not cc:
            break
        t = -(-cc[1][1] // 300) * 300
    return (f"Время занято: собеседование {sid} в {local(a)} (Екб), интервал занят до "
            f"{datetime.fromtimestamp(b, EKB).strftime('%H:%M')} с учётом {SLOT_BUFFER_MIN} мин буфера. "
            f"Ближайшее свободное время: {local(t)} (Екб).")


def plan(sid: str, first: str, actor: str = "AI-HR") -> int:
    """Новый план заданий сессии (старые невыполненные отменяются). first — письмо, которое уходит сразу."""
    s = STORE.session(sid)
    inp = json.loads(s["input"] or "{}")
    T, now = start_ts(inp), time.time()
    p = (STORE.one("SELECT MAX(plan) AS p FROM schedule_jobs WHERE session_id=?", (sid,))["p"] or 0) + 1
    STORE.x("UPDATE schedule_jobs SET status='cancelled', done=? WHERE session_id=? AND status='pending'", (now, sid))
    rows = [(first, now, "pending", "")]
    if T:
        for kind, m in REMINDERS:
            due = T - m * 60
            if due > now + 60:
                rows.append((kind, due, "pending", ""))
            else:
                rows.append((kind, due, "skipped", "до начала меньше этого срока — напоминание не нужно"))
        if telemost_link.room(sid).get("mode") == "telemost":
            due = max(T - BOT_LEAD_MIN * 60, now)
            rows.append(("bot_join", due, "pending", "сразу: до начала меньше 5 минут" if due == now else ""))
        rows.append(("no_show", T + NO_SHOW_AFTER_MIN * 60, "pending", ""))
    for kind, due, st, info in rows:
        STORE.x("INSERT INTO schedule_jobs(session_id, kind, due, status, plan, created, info) VALUES(?,?,?,?,?,?,?)",
                (sid, kind, due, st, p, now, info))
    STORE.event(sid, actor, "schedule_planned", {"plan": p, "start": local(T),
                                                 "jobs": [{"kind": k, "due": local_s(d), "status": st} for k, d, st, _ in rows]})
    return p


def run_now(sid: str, kind: str) -> dict | None:
    """Выполнить немедленное задание текущего плана (приглашение) прямо сейчас, не дожидаясь цикла."""
    j = STORE.one("SELECT * FROM schedule_jobs WHERE session_id=? AND kind=? AND status='pending' ORDER BY plan DESC LIMIT 1",
                  (sid, kind))
    if j and _claim(j["id"]):
        return run_job(j)
    return None


# ------------------------------------------------------------------ letters
def _letter(kind: str, s: dict, inp: dict) -> tuple[str, str, str, str]:
    c = STORE.one("SELECT name, email FROM candidates WHERE id=?", (s["candidate_id"],)) or {}
    inv = json.loads(s.get("invitation") or "{}")
    room = telemost_link.room(s["id"])
    tm = room.get("join_url") if room.get("mode") == "telemost" else ""
    T = start_ts(inp) or time.time()
    vac = inp.get("vacancy", {}) or {}
    name = c.get("name") or ""
    if re.match(r"^Кандидат\s*№", name):
        name = ""
    ctx = {"name": name, "vacancy": vac.get("title", ""), "company": vac.get("company") or "",
           "when": mail_templates.when_text(T), "tz_label": "Екатеринбург, UTC+5", "duration_min": inp.get("time_limit_min"),
           "page_url": f"{telemost_link.PUBLIC_BASE}/interview/{s['token']}", "telemost": tm or inv.get("meeting_link", "") if room.get("mode") != "browser" else "",
           "reply_to": mailer.reply_to()}
    subj, text, html = mail_templates.render(kind, ctx)
    return c.get("email") or inp.get("email") or "", subj, text, html


def _mail(j: dict, s: dict, inp: dict) -> tuple[str, str]:
    to, subj, text, html = _letter(j["kind"], s, inp)
    delivery, err = mailer.send(to, subj, text, html)
    STORE.x("INSERT INTO mail_log(session_id, kind, to_addr, subject, body, sent_at, delivery, error) VALUES(?,?,?,?,?,?,?,?)",
            (s["id"], j["kind"], to, subj, text, time.time(), delivery, err))
    STORE.event(s["id"], "AI-HR", "mail", {"kind": j["kind"], "to": to, "subject": subj, "delivery": delivery, "error": err})
    STORE.message(s["id"], "система", f"{LABEL[j['kind']]}: письмо «{subj}» на {to or '—'} — {delivery}"
                  + (f" ({err})" if err else "") + ".", kind="system")
    return delivery, err or ""


# ------------------------------------------------------------------ jobs
def run_job(j: dict) -> dict:
    sid, kind = j["session_id"], j["kind"]
    try:
        s = STORE.session(sid)
        if not s or s.get("retention") == "deleted":
            _finish(j["id"], "skipped", "сессия удалена"); return {"status": "skipped"}
        inp = json.loads(s["input"] or "{}")
        w = _waiting(s)
        if kind in MAIL_KINDS:
            T0 = start_ts(inp)
            if kind.startswith("reminder") and T0 and time.time() > T0:
                _finish(j["id"], "skipped", "время собеседования уже прошло (сервис был остановлен)"); return {"status": "skipped"}
            if kind.startswith("reminder") and w not in ACTIVE:
                _finish(j["id"], "skipped", "собеседование уже началось или завершено"); return {"status": "skipped"}
            delivery, err = _mail(j, s, inp)
            if err and "SMTP" in delivery and (j["attempts"] or 0) < 3:
                _finish(j["id"], "pending", err, retry_in=120); return {"status": "retry", "delivery": delivery}
            _finish(j["id"], "error" if err else "done", (delivery + (": " + err if err else ""))[:300])
            return {"status": "done", "delivery": delivery, "error": err}
        if kind == "bot_join":
            if w in ("answer", "hr_control", "reconnect") and not s.get("interview_ended") and not STORE.one(
                    "SELECT id FROM messages WHERE session_id=? AND speaker='кандидат' LIMIT 1", (sid,)):
                # вопросы начались до входа бота (старая логика): кандидат ещё ничего не слышал и не отвечал,
                # поэтому бот входит как обычно, а лимит времени считается с момента входа бота
                info = telemost_link.join_bot(sid)
                STORE.update_session(sid, interview_started=time.time())
                STORE.event(sid, "AI-HR", "interview_clock_reset", {"reason": "вопросы начались до входа бота"})
                STORE.message(sid, "система", "Бот AI-HR вошёл во встречу; отсчёт времени собеседования начат заново.", kind="system")
                _finish(j["id"], "done", f"бот в звонке: {info.get('status', '')}")
                return {"status": "done"}
            if w not in ACTIVE:
                _finish(j["id"], "skipped", "собеседование уже не ждёт кандидата"); return {"status": "skipped"}
            info = telemost_link.join_bot(sid)
            STORE.message(sid, "система", "Бот AI-HR вошёл во встречу в Яндекс Телемосте и ждёт кандидата.", kind="system")
            fn = HOOKS.get("bot_joined")
            if fn:
                fn(sid)
            _finish(j["id"], "done", f"бот в звонке: {info.get('status', '')}")
            return {"status": "done"}
        if kind == "no_show":
            if w == "arrival" and not s.get("busy"):
                fn = HOOKS.get("no_show")
                if fn:
                    fn(sid)
                telemost_link.stop_bot(s["token"])
                _finish(j["id"], "done", "кандидат не пришёл — штатная ветка «не пришёл»")
            else:
                _finish(j["id"], "skipped", "кандидат подключился")
            return {"status": "done"}
        _finish(j["id"], "error", "неизвестное задание")
    except Exception as exc:  # noqa: BLE001
        log.exception("job %s failed", j.get("id"))
        if (j.get("attempts") or 0) < 3:
            _finish(j["id"], "pending", f"ошибка, повтор через минуту: {str(exc)[:200]}", retry_in=60)
        else:
            _finish(j["id"], "error", str(exc)[:300])
            STORE.message(sid, "система", f"{LABEL.get(kind, kind)}: ошибка — {str(exc)[:200]}", kind="system")
    return {"status": "error"}


# ------------------------------------------------------------------ public API
def reschedule(sid: str, new_dt: str, actor: str) -> dict:
    s = STORE.session(sid)
    inp = json.loads(s["input"] or "{}")
    inp["interview_datetime"] = new_dt
    STORE.update_session(sid, input=inp)
    joined = STORE.one("SELECT id FROM schedule_jobs WHERE session_id=? AND kind='bot_join' AND status='done' "
                       "AND plan=(SELECT MAX(plan) FROM schedule_jobs WHERE session_id=?)", (sid, sid))
    T = start_ts(inp)
    if joined and T and T - time.time() > BOT_LEAD_MIN * 60:
        telemost_link.stop_bot(s["token"])          # бот войдёт снова за 5 минут до нового времени
        STORE.message(sid, "система", "Бот AI-HR вышел из встречи до нового времени собеседования.", kind="system")
    plan(sid, "invitation_update", actor)
    return run_now(sid, "invitation_update") or {}


def view(sid: str) -> dict:
    s = STORE.session(sid)
    inp = json.loads(s["input"] or "{}")
    p = (STORE.one("SELECT MAX(plan) AS p FROM schedule_jobs WHERE session_id=?", (sid,)) or {}).get("p")
    jobs = STORE.q("SELECT * FROM schedule_jobs WHERE session_id=? AND plan=? ORDER BY due", (sid, p)) if p else []
    return {"start": local(start_ts(inp)), "tz_note": "время — Екатеринбург (UTC+5)", "mail_mode": mailer.mode(),
            "plans": p or 0,
            "cancelled": (STORE.one("SELECT COUNT(*) AS n FROM schedule_jobs WHERE session_id=? AND status='cancelled'", (sid,)) or {}).get("n", 0),
            "jobs": [{"kind": j["kind"], "label": LABEL.get(j["kind"], j["kind"]), "due": local_s(j["due"]),
                      "status": STATUS.get(j["status"], j["status"]), "done": local_s(j["done"]), "info": j["info"] or ""}
                     for j in jobs],
            "mails": mails(sid)}


def mails(sid: str) -> list:
    return [{"kind": m["kind"], "label": LABEL.get(m["kind"], m["kind"]), "sent_at": local_s(m["sent_at"]), "to": m["to_addr"],
             "subject": m["subject"], "delivery": m["delivery"], "error": m["error"]}
            for m in STORE.q("SELECT * FROM mail_log WHERE session_id=? ORDER BY id", (sid,))]


def iv_send_invitation(state) -> dict:
    """Узел «Отправить письмо…»: приглашение уходит сразу (SMTP или смоделировано), план напоминаний и входа бота."""
    out = _ORIG_SEND(state)
    sid = telemost_link.CURRENT_SID
    if not (STORE and sid):
        return out
    try:
        if not STORE.one("SELECT id FROM schedule_jobs WHERE session_id=?", (sid,)):
            plan(sid, "invitation")
            # письму нужна ссылка из состояния графа: сохраняем приглашение до отправки
            STORE.update_session(sid, invitation=out["invitation"])
            res = run_now(sid, "invitation") or {}
            out["invitation"]["delivery"] = res.get("delivery") or out["invitation"].get("delivery")
            out["invitation"]["mail"] = mailer.mode()
            STORE.update_session(sid, invitation=out["invitation"])
        else:
            m = STORE.one("SELECT delivery FROM mail_log WHERE session_id=? AND kind='invitation' ORDER BY id LIMIT 1", (sid,))
            if m:
                out["invitation"]["delivery"] = m["delivery"]
        out["invitation"]["mail"] = mailer.mode()
    except Exception:  # noqa: BLE001
        log.exception("planning failed for %s", sid)
    return out


async def _loop() -> None:
    STORE.x("UPDATE schedule_jobs SET status='pending' WHERE status='running' AND kind='bot_join'")   # бот: безопасно повторить
    # письма, прерванные перезапуском: если запись в mail_log уже есть — письмо ушло (done), иначе — повторить (pending)
    for j in STORE.q("SELECT * FROM schedule_jobs WHERE status='running'"):
        sent = STORE.one("SELECT id FROM mail_log WHERE session_id=? AND kind=? AND sent_at>=?",
                         (j["session_id"], j["kind"], j["started"] or 0))
        if sent:
            _finish(j["id"], "done", "письмо было отправлено до перезапуска")
        else:
            STORE.x("UPDATE schedule_jobs SET status='pending', info=? WHERE id=?",
                    ("прервано перезапуском — повтор", j["id"]))
    mailer.startup_check()
    log.info("scheduler started (poll %ss, %s)", POLL_S, mailer.mode())
    running: set = set()
    while True:
        try:
            for j in ([] if STOP.is_set() else
                      STORE.q("SELECT * FROM schedule_jobs WHERE status='pending' AND due<=? ORDER BY due", (time.time(),))):
                if j["id"] not in running and _claim(j["id"]):
                    j["attempts"] = (j.get("attempts") or 0) + 1
                    running.add(j["id"])
                    t = asyncio.create_task(asyncio.to_thread(run_job, j))
                    t.add_done_callback(lambda _t, i=j["id"]: running.discard(i))
        except Exception:  # noqa: BLE001
            log.exception("scheduler tick")
        await asyncio.sleep(POLL_S)


def install(store) -> None:
    global STORE
    STORE = store
    with store.lock:
        store.conn.executescript(SCHEMA)
        store.conn.commit()
    G.iv_send_invitation = iv_send_invitation


def stop() -> None:
    STOP.set()


def start() -> None:
    STOP.clear()
    threading.Thread(target=lambda: asyncio.run(_loop()), daemon=True, name="aihr-scheduler").start()
