"""Real Yandex Telemost for the AI-HR app (app-level replacement of the notebook's simulated node «Создать встречу»).

The notebook node iv_create_meeting returns a test link; in the app the same node asks the isolated bot container
(service aihr_telemost, headless Chromium) to create a real Telemost meeting. The bot joins it and conducts the voice
interview through /api/app/c/{token}/... exactly like the candidate page does. If Telemost is unavailable, the session
falls back to the reserve voice room in the browser (clearly labelled on the candidate page)."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path

import httpx

from . import graphs_nb as G

log = logging.getLogger("aihr.telemost")
BOT_URL = os.environ.get("AIHR_TELEMOST_URL", "http://aihr_telemost:8790").rstrip("/")
PUBLIC_BASE = os.environ.get("AIHR_PUBLIC_BASE", "https://aihr.159-194-246-47.sslip.io").rstrip("/")
REJOIN_EVERY_S = float(os.environ.get("AIHR_BOT_REJOIN_EVERY_S", "20"))
REJOIN_COOLDOWN_S = float(os.environ.get("AIHR_BOT_REJOIN_COOLDOWN_S", "40"))
REJOIN_MAX = int(os.environ.get("AIHR_BOT_REJOIN_MAX", "5"))
CURRENT_SID: str | None = None      # set by Engine._run (one graph step at a time, see Engine.run_lock)
STORE = None
DATA: Path | None = None
_ORIG = G.iv_create_meeting
_rejoin_meta: dict[str, dict] = {}   # sid -> {n, last}


def room_file(sid: str) -> Path:
    return DATA / "sessions" / sid / "telemost.json"


def room(sid: str) -> dict:
    p = room_file(sid)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def _save(sid: str, info: dict) -> None:
    p = room_file(sid)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")


def iv_create_meeting(state) -> dict:
    """«Создать встречу в Яндекс Телемосте и получить ссылку» — настоящая встреча (бот AI-HR в звонке)."""
    if not state.get("telemost_available", True):
        return {"meeting_created": False, "meeting_link": ""}
    sid = CURRENT_SID
    s = STORE.one("SELECT token, input FROM sessions WHERE id=?", (sid,)) if (STORE and sid) else None
    if not s:
        log.warning("no session for create_meeting; falling back to the notebook node")
        return _ORIG(state)
    mode = (json.loads(s["input"] or "{}").get("video_mode") or "telemost")
    browser_link = f"{PUBLIC_BASE}/interview/{s['token']}"
    if mode == "telemost":
        try:
            # встреча создаётся сразу (ссылка нужна для приглашения), а бот входит в неё по расписанию — за 5 минут до начала
            r = httpx.post(f"{BOT_URL}/meetings", json={"session_id": sid, "token": s["token"],
                                                       "title": f"Собеседование AI-HR · {state['vacancy']['title']}"}, timeout=120)
            r.raise_for_status()
            info = r.json()
            _save(sid, {"mode": "telemost", "join_url": info["join_url"], "fallback": False, "created_at": time.time(),
                        "bot": {"status": "встреча создана; бот войдёт в неё за 5 минут до начала"}})
            STORE.event(sid, "AI-HR", "telemost_meeting", {"join_url": info["join_url"], "bot": "по расписанию"})
            return {"meeting_created": True, "meeting_link": info["join_url"]}
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
            try:
                err = r.json().get("detail", err)  # type: ignore[possibly-undefined]
            except Exception:
                pass
            log.warning("Telemost unavailable: %s", err)
            _save(sid, {"mode": "browser", "join_url": browser_link, "fallback": True, "error": err[:300]})
            STORE.event(sid, "system", "telemost_unavailable", {"error": err[:300]})
            return {"meeting_created": True, "meeting_link": browser_link}
    _save(sid, {"mode": "browser", "join_url": browser_link, "fallback": False})
    return {"meeting_created": True, "meeting_link": browser_link}


def join_bot(sid: str) -> dict:
    """Бот входит в уже созданную встречу (вызывает планировщик за 5 минут до начала)."""
    s = STORE.session(sid)
    r = room(sid)
    if r.get("mode") != "telemost" or not r.get("join_url"):
        raise RuntimeError("для сессии нет встречи в Телемосте")
    title = "Собеседование AI-HR · " + json.loads(s["input"] or "{}").get("vacancy", {}).get("title", "")
    resp = httpx.post(f"{BOT_URL}/sessions", json={"session_id": sid, "token": s["token"], "title": title,
                                                  "join_url": r["join_url"]}, timeout=150)
    if resp.status_code != 200:
        raise RuntimeError(f"бот не вошёл во встречу: {resp.text[:200]}")
    info = resp.json()
    r["bot"], r["joined_at"] = info, time.time()
    _save(sid, r)
    STORE.event(sid, "AI-HR", "telemost_bot_joined", {"join_url": r["join_url"], "media": info.get("media")})
    return info


def bot_status(token: str) -> dict:
    # только для тестов: в telemost.json тестовой сессии можно вручную (docker exec) записать "test_sim_bot" —
    # имитация состояния бота без реального входа в Телемост. Приложение само это поле никогда не пишет.
    row = STORE.one("SELECT id FROM sessions WHERE token=?", (token,)) if STORE else None
    if row:
        sim = room(row["id"]).get("test_sim_bot")
        if isinstance(sim, dict):
            return sim
    try:
        resp = httpx.get(f"{BOT_URL}/sessions/{token}", timeout=1.5)
        if resp.status_code == 404:
            return {"status": "ещё не во встрече — войдёт за 5 минут до начала", "alive": False}
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        return {"status": "нет связи с ботом", "error": str(exc)[:200]}


# ---- бот действительно в звонке? (статус сервиса aihr_telemost, кэш 2 с — страницу кандидата опрашивают раз в секунду)
_LIVE: dict = {}
_REJOIN_WAIT = ("answer", "ready", "hr_control", "reconnect", "bot_wait")


def needs_bot(sid: str) -> bool:
    """Собеседование идёт в Телемосте (не резервная комната в браузере)."""
    r = room(sid)
    return r.get("mode") == "telemost" and not r.get("fallback")


def bot_live(token: str, ttl: float = 2.0) -> dict:
    now = time.time()
    c = _LIVE.get(token)
    if c and now - c[0] < ttl:
        return c[1]
    st = bot_status(token)
    _LIVE[token] = (now, st)
    return st


def in_call(st: dict) -> bool:
    """Бот жив во встрече (любой рабочий статус, не «вышел/ошибка/конец»)."""
    if not st.get("alive"):
        return False
    s = str(st.get("status") or "").lower()
    if any(x in s for x in ("ошибка", "бот вышел", "собеседование завершено", "превышено время",
                            "отказался", "не явил", "отмен")):
        return False
    return True


def _waiting_kind(s: dict) -> str:
    try:
        return json.loads(s.get("waiting") or "{}").get("kind") or ""
    except Exception:
        return ""


def try_rejoin(sid: str) -> bool:
    """Если бот выпал из встречи во время активного собеседования — снова join_bot (FR / УПИИ)."""
    if not STORE:
        return False
    s = STORE.session(sid)
    if not s or not needs_bot(sid):
        return False
    if s.get("interview_ended") or s.get("ended_at"):
        return False
    w = _waiting_kind(s)
    if w not in _REJOIN_WAIT:
        return False
    r = room(sid)
    # до первого успешного входа — только планировщик bot_join
    if not r.get("joined_at") and not s.get("interview_started"):
        return False
    st = bot_status(s["token"])
    if in_call(st):
        _rejoin_meta.pop(sid, None)
        return False
    meta = _rejoin_meta.get(sid) or {"n": 0, "last": 0.0}
    if meta["n"] >= REJOIN_MAX:
        return False
    if time.time() - float(meta["last"] or 0) < REJOIN_COOLDOWN_S:
        return False
    meta = {"n": int(meta["n"]) + 1, "last": time.time()}
    _rejoin_meta[sid] = meta
    r = {**r, "rejoin_attempt": meta["n"], "rejoin_at": meta["last"]}
    _save(sid, r)
    STORE.message(sid, "система",
                  f"AI-HR переподключается к встрече в Телемосте (попытка {meta['n']}/{REJOIN_MAX})…",
                  kind="system")
    try:
        join_bot(sid)
        STORE.event(sid, "AI-HR", "telemost_bot_rejoin", meta)
        _LIVE.pop(s["token"], None)
        return True
    except Exception as exc:  # noqa: BLE001
        log.exception("bot rejoin failed for %s", sid)
        STORE.message(sid, "система", f"Не удалось переподключить AI-HR: {str(exc)[:180]}", kind="system")
        STORE.event(sid, "AI-HR", "telemost_bot_rejoin_fail", {"n": meta["n"], "error": str(exc)[:200]})
        return False


def _rejoin_loop() -> None:
    log.info("bot rejoin watchdog started (every %ss, max %s, cooldown %ss)", REJOIN_EVERY_S, REJOIN_MAX, REJOIN_COOLDOWN_S)
    while True:
        time.sleep(REJOIN_EVERY_S)
        if not STORE:
            continue
        try:
            rows = STORE.q(
                "SELECT id FROM sessions WHERE retention!='deleted' AND interview_ended IS NULL AND ended_at IS NULL")
            for row in rows:
                try:
                    try_rejoin(row["id"])
                except Exception:  # noqa: BLE001
                    log.exception("rejoin tick failed for %s", row.get("id"))
        except Exception:  # noqa: BLE001
            log.exception("rejoin watchdog tick")


_ORIG_SAVE_CONSENT = G.iv_save_consent


def iv_save_consent(state) -> dict:
    """Согласие можно дать заранее. Ждём бота в Телемосте; вопрос «готов?» — как только кандидат в звонке.
    Сценарий стартует по явному «готов» (можно раньше назначенного времени)."""
    out = _ORIG_SAVE_CONSENT(state)
    sid = CURRENT_SID
    if not (sid and STORE):
        return out
    s = STORE.session(sid) or STORE.one("SELECT * FROM sessions WHERE id=?", (sid,))
    # слот больше не блокирует: «готов?» и старт по подтверждению кандидата
    if needs_bot(sid):
        tok = (s or {}).get("token")
        if tok and not in_call(bot_status(tok)):
            G.interrupt({"say": "(согласие получено; AI-HR начнёт, когда подключится к встрече в Телемосте)",
                         "await_bot": True})
    return out


def stop_bot(token: str) -> None:
    try:
        httpx.post(f"{BOT_URL}/sessions/{token}/stop", timeout=5)
    except Exception:
        pass


def install(store, data_dir: Path) -> None:
    global STORE, DATA
    STORE, DATA = store, data_dir
    G.iv_create_meeting = iv_create_meeting
    G.iv_save_consent = iv_save_consent
    threading.Thread(target=_rejoin_loop, daemon=True, name="aihr-bot-rejoin").start()
