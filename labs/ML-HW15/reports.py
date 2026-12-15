"""Экспорт HR- и управленческого отчётов (JSON / Markdown)."""

from __future__ import annotations

import json
from datetime import datetime


def report_markdown(state: dict) -> str:
    hr = state.get("hr_report") or {}
    mgmt = state.get("management_report") or {}
    vacancy = state.get("vacancy") or {}
    lines = [
        f"# Отчёты AI-HR · сессия {state.get('session_id') or '—'}",
        "",
        f"- Кандидат: {state.get('candidate_name') or '—'}",
        f"- Вакансия: {vacancy.get('title') or '—'}" + (f" · {vacancy['company']}" if vacancy.get('company') else ""),
        f"- Статус сессии: {state.get('status')}",
        f"- Сформировано: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## HR-отчёт",
        "",
        "```json",
        json.dumps(hr, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Управленческий отчёт",
        "",
        "```json",
        json.dumps(mgmt, ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    return "\n".join(lines)


def report_json(state: dict) -> str:
    payload = {
        "session_id": state.get("session_id"),
        "status": state.get("status"),
        "candidate_name": state.get("candidate_name"),
        "candidate_id": state.get("candidate_id"),
        "vacancy": state.get("vacancy"),
        "consent_meta": state.get("consent_meta"),
        "questions": state.get("questions"),
        "transcript": state.get("transcript"),
        "rag_qa_log": state.get("rag_qa_log"),
        "hr_report": state.get("hr_report"),
        "management_report": state.get("management_report"),
        "hitl": (state.get("hr_report") or {}).get("hitl_decision"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
