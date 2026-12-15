"""SQLite storage of the AI-HR app (vacancies, candidates, sessions, messages, events, reports with versions,
consents, reviews, feedback, settings, deletion log). Graph state itself lives in the LangGraph SQLite checkpointer."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone, timedelta

TZ = timezone(timedelta(hours=5))  # Asia/Yekaterinburg

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(id TEXT PRIMARY KEY, name TEXT, role TEXT, title TEXT);
CREATE TABLE IF NOT EXISTS vacancies(id TEXT PRIMARY KEY, data TEXT, created_by TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS candidates(id TEXT PRIMARY KEY, name TEXT, email TEXT, source TEXT, corpus_id INTEGER,
  resume_name TEXT, resume_format TEXT, resume_text TEXT, resume_path TEXT, created_by TEXT, created_at TEXT, deleted INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, token TEXT UNIQUE, candidate_id TEXT, vacancy_id TEXT, created_by TEXT,
  created_at TEXT, input TEXT, stage TEXT, status TEXT, waiting TEXT, busy INTEGER DEFAULT 0, error TEXT,
  interview_started REAL, interview_ended REAL, invitation TEXT, retention TEXT DEFAULT 'full', ended_at TEXT);
CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, ts REAL, speaker TEXT, text TEXT,
  kind TEXT, audio TEXT, duration REAL, meta TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, ts REAL, actor TEXT, kind TEXT, data TEXT);
CREATE TABLE IF NOT EXISTS reports(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, kind TEXT, version INTEGER, source TEXT,
  author TEXT, created_at TEXT, content TEXT, docx TEXT, pdf TEXT, short INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, accept INTEGER, comment TEXT, author TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, text TEXT, rating INTEGER, author TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS consents(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, candidate_id TEXT, agreed INTEGER,
  text_version TEXT, text TEXT, button TEXT, clicked_at TEXT, event TEXT, actor TEXT, user_agent TEXT, test_only INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT, updated_by TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS deletion_log(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, scope TEXT, items TEXT, actor TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, to_role TEXT, channel TEXT, text TEXT, created_at TEXT, read INTEGER DEFAULT 0);
"""

USERS = [
    ("hr1", "Руденко Евгений", "hr", "HR-специалист"),
    ("mgr1", "Сажин Семён", "manager", "Нанимающий менеджер"),
    ("head1", "Хартьян Денис", "head", "Руководитель"),
    ("admin1", "Тихомиров Алексей", "admin", "Администратор"),
]


def now_iso() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S")


class Store:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        for u in USERS:
            self.conn.execute("INSERT INTO users VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, "
                              "role=excluded.role, title=excluded.title", u)
        self.conn.commit()

    # --- generic helpers ---
    def q(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()) -> dict | None:
        rows = self.q(sql, args)
        return rows[0] if rows else None

    def x(self, sql: str, args=()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur.lastrowid

    # --- settings ---
    def get_settings(self, defaults: dict) -> dict:
        out = dict(defaults)
        for r in self.q("SELECT key, value FROM settings"):
            out[r["key"]] = json.loads(r["value"])
        return out

    def set_setting(self, key: str, value, by: str) -> None:
        self.x("INSERT OR REPLACE INTO settings VALUES(?,?,?,?)", (key, json.dumps(value, ensure_ascii=False), by, now_iso()))

    # --- sessions ---
    def session(self, sid: str) -> dict | None:
        return self.one("SELECT * FROM sessions WHERE id=?", (sid,))

    def session_by_token(self, token: str) -> dict | None:
        return self.one("SELECT * FROM sessions WHERE token=?", (token,))

    def update_session(self, sid: str, **kw) -> None:
        if not kw:
            return
        cols = ", ".join(f"{k}=?" for k in kw)
        vals = [json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for v in kw.values()]
        self.x(f"UPDATE sessions SET {cols} WHERE id=?", (*vals, sid))

    def event(self, sid: str, actor: str, kind: str, data=None) -> None:
        self.x("INSERT INTO events(session_id, ts, actor, kind, data) VALUES(?,?,?,?,?)",
               (sid, time.time(), actor, kind, json.dumps(data or {}, ensure_ascii=False)))

    def message(self, sid: str, speaker: str, text: str, kind: str = "speech", audio: str = "", duration: float = 0.0,
                meta=None, ts: float | None = None) -> int:
        return self.x("INSERT INTO messages(session_id, ts, speaker, text, kind, audio, duration, meta) VALUES(?,?,?,?,?,?,?,?)",
                      (sid, ts or time.time(), speaker, text, kind, audio, duration, json.dumps(meta or {}, ensure_ascii=False)))

    def notify(self, sid: str, to_role: str, text: str, channel: str = "HireOS (смоделировано)") -> None:
        self.x("INSERT INTO notifications(session_id, to_role, channel, text, created_at) VALUES(?,?,?,?,?)",
               (sid, to_role, channel, text, now_iso()))


def new_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(TZ).strftime('%m%d%H%M%S')}-{uuid.uuid4().hex[:4]}"
