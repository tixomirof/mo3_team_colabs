"""App-level wrappers for the notebook's DOCX/PDF report blocks: the same Russian headings, without technical
fields (session ids, knowledge-base versions, raw dicts of HR interventions). Patched in at import time; the notebook
functions themselves are not changed (cp_deliver_reports looks them up as module globals when it runs)."""
from __future__ import annotations

import re

from . import graphs_nb as G

_ORIG_HR = G.hr_report_blocks
_ORIG_MGR = G.manager_report_blocks


def _intervention(x) -> str:
    if isinstance(x, dict):
        return f"{x.get('event') or 'вмешательство HR-специалиста'} — {x.get('by') or 'HR-специалист'}"
    return f"вмешательство HR-специалиста: {x}"


def _src(s: str) -> str:
    return "ИИ" if str(s).strip() in ("AI-HR", "AI") else ("HR" if str(s).strip() else "")


def hr_report_blocks_ru(hr: dict, st) -> list:
    out = []
    for head, body in _ORIG_HR(hr, st):
        if head == "Кандидат и вакансия":
            body = re.sub(r";\s*сессия\s+\S+\s*$", "", str(body))
        elif head == "Полный сценарий":
            body = [f"{q['n']}. [{q.get('topic', '')}] {q['question']}" + (f" ({_src(q.get('source', ''))})" if q.get("source") else "")
                    for q in hr.get("full_scenario", [])]
        elif head == "Вопросы кандидата и ответы AI-HR":
            body = [f"{q['question']} — {q['answer']}" + (" → передан HR" if q.get("forwarded_to_hr") else "")
                    for q in hr.get("candidate_questions", [])] or ["вопросов не было"]
        elif head == "Технические сбои и вмешательства HR":
            body = [str(x) for x in (hr.get("technical_issues") or [])] + [_intervention(x) for x in hr.get("hr_interventions", [])]
            body = body or ["нет"]
        out.append((head, body))
    return out


def manager_report_blocks_ru(mr: dict) -> list:
    out = []
    for head, body in _ORIG_MGR(mr):
        if head == "Сбои и остановки AI-HR":
            x = mr.get("technical_issues_and_ai_stops") or {}
            body = [str(i) for i in (x.get("technical_issues") or [])] + \
                   [f"остановка AI-HR: {_intervention(i)}" for i in x.get("hr_interventions", [])]
            body = body or ["нет"]
        out.append((head, body))
    return out


G.hr_report_blocks = hr_report_blocks_ru
G.manager_report_blocks = manager_report_blocks_ru
