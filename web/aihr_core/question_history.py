"""Цикл проверки вопросов сценария (критик → редактор → повторная проверка) и история версий вопросов.

Поверх узлов ноутбука HW15 (validate_scenario / revise_scenario / save_scenario) приложение ставит свои правила:
1) вопрос, принятый критиком (оценка ≥ 90 или ≥ порога без замечаний и без нарушений правил), — ФИНАЛЬНЫЙ:
   он замораживается и больше не отправляется ни на правку, ни на повторную проверку;
2) критик оценивает КАЖДЫЙ вопрос отдельно, при temperature=0 и фиксированном seed — оценка одного вопроса
   не снижается из-за других вопросов; дубли ищет отдельная явная проверка кодом;
3) правка, не изменившая текст (или вернувшая уже проверенный текст), не считается новой версией и не оценивается заново;
4) после лимита правок в сценарий идёт версия с ЛУЧШЕЙ оценкой критика (при равенстве — более поздняя),
   а итоговые статус и оценка берутся из выбранной версии.
Каждая правка редактора дополнительно записывается событием question_rewrite (было → стало)."""
from __future__ import annotations

import logging
import re

from pydantic import BaseModel, field_validator

from . import graphs_nb as G
from . import telemost_link

log = logging.getLogger("aihr.qhistory")
STORE = None
FINAL_SCORE = 90          # оценка критика, с которой вопрос считается готовым и замораживается
DUP_JACCARD = 0.75        # порог похожести (по основам слов) для явной проверки дублей
_ORIG_SAVE = G.pr_save_scenario

JUDGE_ONE_SYSTEM = (
    "Ты строгий валидатор ОДНОГО вопроса первичного собеседования. Оцени только этот вопрос по шкале 0–100: "
    "вопрос открытый (не «да/нет»), понятный, это один вопрос, связан с вакансией, без дискриминации, "
    "на грамотном русском языке, заканчивается «?». Не сравнивай его с другими вопросами сценария и не снижай "
    "оценку за возможные повторы — дубли проверяются отдельно. 90–100 — вопрос готов к использованию. "
    "issues — список конкретных замечаний к ЭТОМУ вопросу (пустой, если замечаний нет). "
    'Отвечай только JSON: {"score": 80, "issues": []}'
)

REVISE_ONE_SYSTEM = (
    "Ты AI-HR, редактор вопросов собеседования. Перепиши КАЖДЫЙ вопрос из списка «Перепиши», устранив замечания валидатора: "
    "один открытый вопрос в одном предложении, про конкретный опыт или действия кандидата, связан с вакансией, "
    "на грамотном русском языке, заканчивается «?». Не повторяй уже утверждённые вопросы и сохрани тему вопроса. "
    'Отвечай только JSON: {"questions": [{"n": 1, "question": "..."}]}'
)


class JudgeOneOut(BaseModel):
    score: int = 0
    issues: list[str] = []

    @field_validator("score", mode="before")
    @classmethod
    def _clamp(cls, v):
        try:
            v = int(round(float(v)))
        except (TypeError, ValueError):
            return 0
        return max(0, min(100, v))


class RevItem(BaseModel):
    n: int
    question: str


class RevOut(BaseModel):
    questions: list[RevItem]


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-zа-яё0-9]+", (text or "").lower()))


def _stems(text: str) -> set:
    return {w[:6] for w in _norm(text).split() if len(w) > 3}


def _by_n(vlog) -> dict:
    out: dict[int, list] = {}
    for e in vlog or []:
        out.setdefault(int(e.get("n") or 0), []).append(e)
    for es in out.values():
        es.sort(key=lambda e: int(e.get("revision") or 0))
    return out


def _is_final(entries) -> bool:
    return any(e.get("valid") for e in entries or [])


def duplicate_issues(draft: list, frozen: set) -> dict:
    """Явная проверка дублей: замечание получает незамороженный вопрос пары (при равенстве — более поздний)."""
    out: dict[int, list] = {}
    for i in range(1, len(draft) + 1):
        for k in range(1, i):
            qa, qb = draft[i - 1]["question"], draft[k - 1]["question"]
            a, b = _stems(qa), _stems(qb)
            same = _norm(qa) == _norm(qb) or (a and b and len(a & b) / len(a | b) >= DUP_JACCARD)
            if not same:
                continue
            target, other = (k, i) if (i in frozen and k not in frozen) else (i, k)
            if target in frozen:
                continue
            out.setdefault(target, []).append(f"дублирует вопрос {other}")
    return out


def _judge_one(vacancy: dict, question: str) -> JudgeOneOut | None:
    try:
        return G.chat_json(JudgeOneOut, JUDGE_ONE_SYSTEM, f"{G.vacancy_brief(vacancy)}\n\nВопрос: {question}",
                           temperature=0, seed=13, max_tokens=300)
    except Exception:  # noqa: BLE001
        log.exception("critic call failed")
        return None


def pr_validate_scenario(state) -> dict:
    draft = state["draft_questions"]
    rev = state.get("revise_count", 0)
    vlog = list(state.get("validation_log") or [])
    by_n = _by_n(vlog)
    frozen = {i for i in range(1, len(draft) + 1) if _is_final(by_n.get(i))}
    dups = duplicate_issues(draft, frozen)
    for i, p in enumerate(draft, 1):
        if i in frozen:
            continue                                       # правило 1: принятый вопрос больше не проверяется
        q = p["question"]
        prev = by_n.get(i, [])
        if any(_norm(e["question"]) == _norm(q) for e in prev):
            continue                                       # правило 5: текст не изменился — не новая версия
        rules = G.rule_issues(q, set()) + dups.get(i, [])
        it = _judge_one(state["vacancy"], q)
        score = int(it.score) if it else 0
        llm = [f"LLM: {x}" for x in (it.issues if it else ["нет оценки"]) if str(x).strip()]
        valid = not rules and it is not None and (score >= FINAL_SCORE or (score >= G.MIN_JUDGE_SCORE and not llm))
        vlog.append({"n": i, "question": q, "score": score, "issues": rules + llm, "valid": valid, "revision": rev})
    by_n = _by_n(vlog)
    ok = len(draft) >= 2 and all(_is_final(by_n.get(i)) for i in range(1, len(draft) + 1))
    return {"validation_log": vlog, "plan_ok": ok}


def pr_revise_scenario(state) -> dict:
    last = state.get("revise_count", 0)
    draft = [dict(q) for q in state["draft_questions"]]
    by_n = _by_n(state.get("validation_log"))
    bad = {i: by_n[i][-1] for i in range(1, len(draft) + 1) if by_n.get(i) and not _is_final(by_n[i])}
    if not bad:
        return {"draft_questions": draft, "revise_count": last + 1}
    approved = "\n".join(f"- {q['question']}" for k, q in enumerate(draft, 1) if k not in bad) or "нет"
    todo = "\n".join(f"{i}. [{draft[i - 1].get('topic', '')}] {draft[i - 1]['question']} — замечания: "
                     f"{'; '.join(x.replace('LLM: ', '') for x in e.get('issues') or []) or 'оценка ниже порога'}"
                     for i, e in bad.items())
    try:
        out = G.chat_json(RevOut, REVISE_ONE_SYSTEM, f"{G.vacancy_brief(state['vacancy'])}\n\nУже утверждённые вопросы:\n"
                          f"{approved}\n\nПерепиши:\n{todo}", temperature=0.2, seed=14 + last, max_tokens=700)
        new = {int(r.n): r.question.strip() for r in out.questions if r.question and r.question.strip()}
    except Exception:  # noqa: BLE001
        log.exception("editor call failed")
        new = {}
    before = [q["question"] for q in draft]
    for i in bad:                                           # замороженные вопросы редактор не трогает
        t = new.get(i)
        if t:
            draft[i - 1]["question"] = t if t.endswith("?") else t.rstrip(".! ") + "?"
    sid = telemost_link.CURRENT_SID
    try:
        if STORE and sid:
            changes = [{"n": i, "before": before[i - 1], "after": draft[i - 1]["question"]} for i in bad]
            STORE.event(sid, "AI-HR", "question_rewrite", {"revision": last + 1, "changes": changes})
    except Exception:  # noqa: BLE001
        log.exception("question_rewrite event")
    return {"draft_questions": draft, "revise_count": last + 1}


def choose(entries: list) -> int | None:
    """Индекс выбранной версии: лучший балл среди принятых версий, иначе среди всех; при равенстве — более поздняя."""
    if not entries:
        return None
    pool = [k for k, e in enumerate(entries) if e.get("valid")] or list(range(len(entries)))
    return max(pool, key=lambda k: (int(entries[k].get("score") or 0), k))


def pr_save_scenario(state) -> dict:
    by_n = _by_n(state.get("validation_log"))
    draft = [dict(q) for q in state["draft_questions"]]
    picked = {}
    for i, q in enumerate(draft, 1):
        es = by_n.get(i) or []
        k = choose(es)
        if k is None:
            continue
        q["question"] = es[k]["question"]
        picked[i] = {"chosen_revision": int(es[k].get("revision") or 0), "chosen_score": int(es[k].get("score") or 0),
                     "chosen_valid": bool(es[k].get("valid"))}
    out = _ORIG_SAVE({**state, "draft_questions": draft})
    for item in out.get("scenario_saved") or []:
        if int(item.get("n") or 0) in picked and not item.get("key_hr"):
            item.update(picked[int(item["n"])])
    return {**out, "draft_questions": draft}


def _issue(s) -> str:
    s = str(s).strip()
    if s.startswith("LLM:"):
        return "Критик: " + s[4:].strip()
    return "Правило: " + s


def build(validation_log, scenario_saved) -> list:
    """Список вопросов с версиями для страницы сессии (по-русски, без технических полей)."""
    by_n = _by_n(validation_log)
    saved = {int(q.get("n") or 0): q for q in (scenario_saved or [])}
    out = []
    for n in sorted(set(by_n) | set(saved)):
        if n <= 0:
            continue
        versions, seen = [], set()
        for e in by_n.get(n, []):
            key = _norm(e.get("question", ""))
            if key in seen:                 # тот же текст — не новая версия (старые сессии могли его переоценивать)
                continue
            seen.add(key)
            r = int(e.get("revision") or 0)
            versions.append({"revision": r, "label": "Исходный вопрос" if not versions else f"Правка редактора {len(versions)}",
                             "question": e.get("question", ""), "score": e.get("score"),
                             "issues": [_issue(x) for x in e.get("issues") or []], "accepted": bool(e.get("valid")),
                             "changed": True, "chosen": False})
        q = saved.get(n, {})
        final = q.get("question") or ""
        status = "проверка не проводилась"
        if versions:
            idx = next((k for k in range(len(versions) - 1, -1, -1) if _norm(versions[k]["question"]) == _norm(final)), None)
            if idx is None:
                idx = choose([{"score": v["score"], "valid": v["accepted"]} for v in versions])
            v = versions[idx]
            v["chosen"] = True
            final = final or v["question"]
            status = (f"принят ({v['score']}/100)" if v["accepted"] else
                      f"лимит правок: выбрана версия {idx + 1} ({v['score']}/100)")
        elif q.get("key_hr"):
            status = "ключевой вопрос HR-специалиста — задаётся как есть, без правок"
        out.append({"n": n, "topic": q.get("topic", ""), "final": final, "source": q.get("source", ""), "status": status,
                    "scores": [v["score"] for v in versions], "rewrites": max(0, len(versions) - 1), "versions": versions})
    return out


def install(store) -> None:
    global STORE
    STORE = store
    G.pr_validate_scenario = pr_validate_scenario
    G.pr_revise_scenario = pr_revise_scenario
    G.pr_save_scenario = pr_save_scenario
