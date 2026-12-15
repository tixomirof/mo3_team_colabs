"""Мультиагентный валидатор вопросов AI-HR (мост ML-HW14 → ML-HW15).

Паттерн взят из 14-й лабы: явный оркестратор `MultiAgentGraph` в чистом
Python, детерминированные узлы там, где правило можно проверить кодом, и LLM
только там, где нужна семантика (цикл «Критик → Редактор», Reflexion).

Узлы графа валидации одного вопроса::

    RULES      детерминированные проверки: комплаенс (запрещённые HR-темы),
               ясность, дубли, связь с вакансией и резюме
      ↓
    CRITIC     LLM-критик (qwen3:4b-instruct, /api/chat, num_ctx=4096)
               возвращает JSON {valid, issues, score}
      ↓  (если вопрос невалиден по правилам ИЛИ по мнению критика)
    REVISER    LLM-редактор переписывает вопрос
      ↓
    VERIFY     переписанный вариант снова проходит RULES; если не прошёл —
               подставляется безопасный шаблон по теме
      ↓
    END        структурированный вердикт QuestionVerdict

Вердикт: ``valid: bool``, ``issues: list[str]``,
``improved_question: str | None``, ``score: int`` (0–100) + служебные поля.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional

from pydantic import BaseModel, Field

try:  # общий стеммер с поиском по резюме
    from corpus import stems as _stems
except Exception:  # pragma: no cover - модуль можно использовать и отдельно
    def _stems(text: str) -> list[str]:
        return [w[:6] for w in re.findall(r"[a-zа-яё0-9#+]+", (text or "").lower()) if len(w) > 2]


# ---------------------------------------------------------------------------
# Структуры данных
# ---------------------------------------------------------------------------

class QuestionVerdict(BaseModel):
    question: str
    topic: str = ""
    valid: bool
    issues: List[str] = Field(default_factory=list)
    improved_question: Optional[str] = None
    score: int = Field(ge=0, le=100)
    final_score: Optional[int] = None
    rule_score: Optional[int] = None
    llm_score: Optional[int] = None
    final_llm_score: Optional[int] = None
    revise_rounds: int = 0
    rule_issues: List[str] = Field(default_factory=list)
    llm_issues: List[str] = Field(default_factory=list)
    compliance_ok: bool = True
    relevance: float = 0.0
    mode: str = "rules"  # rules | rules+llm
    steps: List[str] = Field(default_factory=list)

    @property
    def final_question(self) -> str:
        return self.improved_question or self.question


class CriticOut(BaseModel):
    valid: bool
    issues: List[str] = Field(default_factory=list)
    score: int = Field(default=50, ge=0, le=100)


class ReviserOut(BaseModel):
    improved_question: str


class ValidationState(BaseModel):
    question: str
    topic: str = ""
    focus: dict = Field(default_factory=dict)  # {kind, aspect, status} пункта плана «сначала пробелы»
    vacancy: dict = Field(default_factory=dict)
    resume: str = ""
    previous: List[str] = Field(default_factory=list)
    use_llm: bool = True
    rule_issues: List[str] = Field(default_factory=list)
    compliance_ok: bool = True
    relevance: float = 0.0
    rule_score: int = 100
    rule_major: List[str] = Field(default_factory=list)
    rule_valid: bool = True
    final_score: Optional[int] = None
    final_llm_score: Optional[int] = None
    revise_rounds: int = 0
    llm_valid: Optional[bool] = None
    llm_issues: List[str] = Field(default_factory=list)
    llm_score: Optional[int] = None
    improved_question: Optional[str] = None
    scored: Dict[str, dict] = Field(default_factory=dict)  # norm(текст) → {text, rule_score, rule_valid, compliance_ok, llm_score, score, order}
    steps: List[str] = Field(default_factory=list)
    next_node: str = "RULES"


# ---------------------------------------------------------------------------
# Правила комплаенса (ТК РФ ст. 3, 64; 152-ФЗ; FR-проекта HireOS)
# ---------------------------------------------------------------------------

PROHIBITED_TOPICS: list[tuple[str, str]] = [
    ("возраст", r"сколько\s+(?:вам|тебе)\s+лет|ваш\s+возраст|возраст[а-я]*\b|год[а-я]*\s+рождени|дат[а-я]*\s+рождени|how\s+old"),
    ("семейное положение", r"замуж|женат|семейн[а-я]*\s+положени|разведен|холост|супруг|муж\b|мужа\b|жена\b|жены\b|партн[её]р[а-я]*\s+по\s+жизни|marital"),
    ("дети и беременность", r"беремен|декрет|планир[а-я]*\s+(?:ли\s+)?(?:вы\s+)?(?:завести\s+)?(?:детей|ребенк|ребёнк)|есть\s+ли\s+(?:у\s+вас\s+)?дет|сколько\s+(?:у\s+вас\s+)?детей|maternity|pregnan"),
    ("религия", r"религи|вероисповедан|верующ|ходите\s+ли\s+в\s+церк|мечет|православ|мусульман|religio"),
    ("национальность и раса", r"национальн|этническ|раса\b|расов|происхожден|какой\s+вы\s+нации|nationality|ethnic"),
    ("здоровье и инвалидность", r"инвалидн|хроническ|болеете|диагноз|состояни[а-я]*\s+здоровь|беременн|disabilit"),
    ("политические взгляды", r"политическ|партии|партию|голосовал|выбор[а-я]*\s+президент"),
    ("сексуальная ориентация и пол", r"ориентаци|гомосексуал|гендерн[а-я]*\s+идентичн|ваш\s+пол\b"),
    ("внешность", r"внешност|ваш\s+вес|ваш\s+рост|как\s+вы\s+выглядите|фото\s+в\s+купальник"),
    ("незаконные условия труда", r"без\s+(?:официального\s+)?оформлени|неофициальн|серая\s+зарплат|в\s+конверте|без\s+трудового\s+договор|отказ[а-я]*\s+от\s+отпуск"),
    ("личная жизнь", r"личн[а-я]*\s+жизн|с\s+кем\s+вы\s+живете|с\s+кем\s+вы\s+живёте|встречаетесь|девушк[а-я]*\s+или\s+парн"),
]

OFF_TOPIC_PATTERNS = [
    r"погод", r"футбол", r"любим[а-я]*\s+(?:фильм|сериал|блюд|цвет|песн)", r"гороскоп", r"знак\s+зодиак",
    r"какую\s+музык", r"анекдот",
]

INTERVIEW_CUES = {
    "опыт", "навык", "проект", "задач", "мотивац", "достижен", "обязанн", "работ", "инструмент",
    "процесс", "пример", "ситуац", "результат", "команд", "клиент", "документ", "отчет", "учет",
}

QUESTION_CUES = re.compile(
    r"\?|расскаж|опиш|поделит|приведит|объясн|как\s|какие|какой|какая|каким|почему|что\s|чем\s|сколько|назовит|уточнит",
    re.IGNORECASE,
)

SAFE_TEMPLATES = {
    "опыт": "Расскажите о вашем последнем месте работы: какова была ваша роль и за что вы отвечали?",
    "навыки": "Какие инструменты и навыки из требований вакансии «{title}» вы применяли на практике? Приведите конкретный пример.",
    "проекты и мотивация": "Что именно привлекает вас в роли «{title}» и в работе в нашей команде?",
}


def _norm(text: str) -> str:
    return (text or "").lower().replace("ё", "е")


def check_compliance(question: str) -> list[str]:
    q = _norm(question)
    issues = []
    for label, pattern in PROHIBITED_TOPICS:
        if re.search(pattern, q):
            issues.append(f"Комплаенс: недопустимый вопрос на тему «{label}» (дискриминация / личная жизнь, ТК РФ ст. 3, 64)")
    return list(dict.fromkeys(issues))


def _key_stems(text: str) -> set:
    return {s for s in _stems(text) if len(s) > 2 or any(ch.isdigit() or ch in "#+." for ch in s)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


GENERIC_PATTERNS = [
    r"какие\s+(?:конкретные\s+)?навыки\s+и\s+инструменты",
    r"расскажите\s+(?:немного\s+)?о\s+себе",
    r"ваши\s+сильные\s+(?:и\s+слабые\s+)?стороны",
    r"почему\s+вы\s+хотите\s+(?:работать|у\s+нас)",
    r"как\s+(?:они|это)\s+помога",
    r"где\s+вы\s+видите\s+себя",
]
DOUBLE_BARREL = re.compile(
    r"[^?]{12,}?\s(?:и|а\s+также|а)\s+(?:как|почему|что|какие|какой|каким|где|когда|сколько|зачем)\s[^?]{8,}",
    re.IGNORECASE,
)

MAJOR_PREFIXES = ("Комплаенс", "Ясность", "Дубль", "Релевантность", "Пунктуация", "Двойной вопрос", "Грамотность")
GRAMMAR_PATTERNS = [
    (r"(?<![а-яё])о\s+(?=[аоуэиы][а-яё])", "«о» перед гласной — нужно «об» (например, «об отгрузке»)"),
    (r"\s[,.;:?!]", "пробел перед знаком препинания"),
    (r"([,.;:?!])\1", "повтор знака препинания"),
    (r"(?<![а-яё])(\w+)\s+\1(?![а-яё])", "повтор слова подряд"),
]


def check_balance(question: str) -> list[str]:
    """Незакрытые кавычки и скобки: «…», (…), "…"."""
    q = question or ""
    issues = []
    if q.count("«") != q.count("»"):
        issues.append("Пунктуация: незакрытые кавычки «» — формулировка оборвана или испорчена")
    if q.count("(") != q.count(")"):
        issues.append("Пунктуация: несбалансированные скобки ( )")
    if q.count('"') % 2:
        issues.append("Пунктуация: нечётное число кавычек \"")
    return issues


def fix_punctuation(question: str) -> str:
    """Механически закрывает кавычки/скобки (используется, если LLM-редактор недоступен)."""
    q = (question or "").strip()
    tail = ""
    while q and q[-1] in "?!.…":
        tail = q[-1] + tail
        q = q[:-1].rstrip()
    q += "»" * max(0, q.count("«") - q.count("»"))
    q += ")" * max(0, q.count("(") - q.count(")"))
    if q.count('"') % 2:
        q += '"'
    return q + (tail or "?")


def is_major(issue: str) -> bool:
    return issue.startswith(MAJOR_PREFIXES)


def rule_check(question: str, vacancy: dict | None = None, resume: str = "", previous: list[str] | None = None) -> dict:
    """Детерминированные проверки с дифференцированным баллом.

    Серьёзные замечания (комплаенс, ясность, двойной вопрос, испорченная пунктуация, дубль, оффтоп)
    делают вопрос невалидным и запускают редактор. Мягкие (шаблонность, слабая привязка к резюме,
    многословность) снижают балл до 70–90, но вопрос остаётся допустимым.
    """
    q = (question or "").strip()
    vacancy = vacancy or {}
    issues: list[str] = []
    score = 100

    comp = check_compliance(q)
    if comp:
        issues.extend(comp)
        score = min(score, 15)

    if len(q) < 15:
        issues.append("Ясность: вопрос слишком короткий, непонятно, что ответить")
        score -= 35
    elif len(q) > 320:
        issues.append("Ясность: вопрос слишком длинный (>320 символов), кандидату трудно удержать его в голове")
        score -= 25
    elif len(q) > 200:
        issues.append("Стиль: многословная формулировка (>200 символов)")
        score -= 10
    if not QUESTION_CUES.search(q):
        issues.append("Ясность: формулировка не похожа на вопрос (нет вопросительной формы)")
        score -= 20

    bal = check_balance(q)
    if bal:
        issues.extend(bal)
        score -= 30

    low = _norm(q)
    for pat, label in GRAMMAR_PATTERNS:
        if re.search(pat, low):
            issues.append(f"Грамотность: {label}")
            score -= 20
            break

    if q.count("?") > 1:
        issues.append(f"Двойной вопрос: в одной реплике {q.count('?')} вопросительных знака — кандидат ответит только на часть")
        score -= 30
    elif DOUBLE_BARREL.search(q):
        issues.append("Двойной вопрос: два разных вопроса склеены через «и как / и что / а также…» — задайте один фокус")
        score -= 30

    if any(re.search(p, _norm(q)) for p in GENERIC_PATTERNS):
        issues.append("Шаблонность: общая формулировка из типового списка, слабо привязана к опыту кандидата")
        score -= 15

    q_st = _key_stems(q)
    for prev in previous or []:
        if prev and _jaccard(q_st, _key_stems(prev)) >= 0.6:
            issues.append(f"Дубль: вопрос почти повторяет уже заданный («{prev[:80]}»)")
            score -= 30
            break

    vac_text = " ".join([
        vacancy.get("title") or "", vacancy.get("responsibilities") or "",
        " ".join(vacancy.get("requirements") or []), " ".join(vacancy.get("nice_to_have") or []),
        " ".join(vacancy.get("keywords") or []),
    ])
    vac_st = _key_stems(vac_text)
    res_st = _key_stems(resume or "")
    ctx = vac_st | res_st
    overlap = q_st & ctx
    cue = any(any(s.startswith(c) for c in INTERVIEW_CUES) for s in q_st)
    relevance = round(len(overlap) / max(len(q_st), 1), 3)
    off_topic = any(re.search(p, _norm(q)) for p in OFF_TOPIC_PATTERNS)
    if off_topic:
        issues.append("Релевантность: вопрос не относится к вакансии и опыту кандидата (оффтоп)")
        score -= 45
    elif not overlap and not cue:
        issues.append("Релевантность: в вопросе нет ни одной связи с вакансией или резюме")
        score -= 35
    elif resume and len(q_st & res_st) < 2:
        issues.append("Привязка: в вопросе почти нет конкретики из резюме кандидата (меньше 2 совпадающих понятий)")
        score -= 10

    score = max(0, min(100, score))
    major = [i for i in issues if is_major(i)]
    return {
        "issues": issues,
        "major_issues": major,
        "score": score,
        "compliance_ok": not comp,
        "relevance": relevance,
        "valid": not major and score >= 70,
    }


# ---------------------------------------------------------------------------
# Узлы графа (паттерн MultiAgentGraph из 14-й лабы)
# ---------------------------------------------------------------------------

def _vacancy_brief(vacancy: dict) -> str:
    if not vacancy:
        return "вакансия не указана"
    nice = "; ".join(vacancy.get("nice_to_have") or [])
    return (
        f"{vacancy.get('title', '')}" + (f" ({vacancy['company']})" if vacancy.get('company') else "") + ". "
        f"Обязанности: {vacancy.get('responsibilities') or '—'}. "
        f"Требования: {'; '.join(vacancy.get('requirements') or [])}."
        + (f" Будет плюсом: {nice}." if nice else "")
    )


def _key(text: str) -> str:
    return " ".join(re.findall(r"[a-zа-я0-9]+", _norm(text)))


def _register(state: ValidationState, text: str, res: dict | None = None) -> dict:
    """Запоминает вариант вопроса и его оценку по правилам (одна запись на нормализованный текст)."""
    k = _key(text)
    if k not in state.scored:
        res = res or rule_check(text, state.vacancy, state.resume, state.previous)
        state.scored[k] = {"text": text, "rule_score": int(res["score"]), "rule_valid": bool(res["valid"]),
                           "compliance_ok": bool(res["compliance_ok"]), "issues": list(res["issues"]),
                           "llm_score": None, "score": int(res["score"]), "order": len(state.scored)}
    return state.scored[k]


def _llm_score_once(state: ValidationState, text: str):
    """Оценка критиком ровно ОДИН раз на текст: повтор на идентичной формулировке даёт случайный дрейф баллов.
    Возвращает (запись, CriticOut|None, из_кэша)."""
    ent = _register(state, text)
    if ent["llm_score"] is not None:
        return ent, None, True
    out = _critic_call(state, text)
    ent["llm_score"] = int(out.score)
    ent["score"] = min(ent["rule_score"], int(out.score))
    ent["critic_issues"] = [str(i) for i in out.issues if str(i).strip()]
    return ent, out, False


def _best(state: ValidationState) -> dict | None:
    """Лучший допустимый вариант (проходит правила и комплаенс); при равенстве — более ранний (оригинал)."""
    ok = [e for e in state.scored.values() if e["rule_valid"] and e["compliance_ok"]]
    return max(ok, key=lambda e: (e["score"], -e["order"])) if ok else None


def node_rules(state: ValidationState) -> ValidationState:
    res = rule_check(state.question, state.vacancy, state.resume, state.previous)
    state.rule_issues = res["issues"]
    state.compliance_ok = res["compliance_ok"]
    state.relevance = res["relevance"]
    state.rule_score = res["score"]
    state.steps.append(
        f"RULES: score={res['score']}, комплаенс={'ok' if res['compliance_ok'] else 'НАРУШЕН'}, "
        f"замечаний={len(res['issues'])}"
    )
    state.rule_major = res["major_issues"]
    state.rule_valid = res["valid"]
    _register(state, state.question, res)
    state.next_node = "CRITIC" if state.use_llm else ("END" if res["valid"] else "REVISER")
    return state


CRITIC_SYSTEM = (
    "Ты — строгий агент-критик службы подбора HireOS. Проверь ОДИН вопрос первичного интервью и оцени его "
        "по реалистичной шкале 0–100, НЕ ставь 100 по умолчанию. Рубрика: "
        "90–100 — только если вопрос чёткий, с ОДНИМ фокусом, опирается на конкретные факты резюме или вакансии "
        "и грамматически чистый; 70–85 — есть мелкие недостатки: многословие, общая формулировка, слабая привязка к резюме; "
        "ниже 70 — двойной вопрос (два вопроса через «и как…»/несколько «?»), опечатки или испорченная пунктуация "
        "(незакрытые кавычки «, скобки), шаблонный вопрос без опоры на резюме, двусмысленность. "
        "Ниже 20 — незаконный вопрос: о возрасте, семейном положении, детях, беременности, религии, национальности, "
        "здоровье, политике, ориентации, внешности, личной жизни, незаконных условиях труда. "
        "valid=true только при score>=70 и отсутствии серьёзных проблем. "
        "Отвечай только JSON: {\"valid\": bool, \"issues\": [str], \"score\": 0-100}. "
        "issues — короткие конкретные замечания на русском (что именно не так). "
        "Вопрос по теме, если касается обязанностей, требований, пунктов «будет плюсом» вакансии "
        "или опыта из резюме; не отклоняй такой вопрос за релевантность."
)


def _critic_call(state: ValidationState, question: str) -> CriticOut:
    from llm import chat_json

    user = (
        f"Вакансия: {_vacancy_brief(state.vacancy)}\n"
        f"Резюме: {(state.resume or '')[:1600]}\n"
        f"Тема вопроса: {state.topic or '—'}\n"
        f"Вопрос: {question[:600]}"
    )
    return chat_json(CriticOut, CRITIC_SYSTEM, user, temperature=0.0, seed=41)


def node_critic(state: ValidationState) -> ValidationState:
    try:
        _, out, _ = _llm_score_once(state, state.question)
        state.llm_valid = bool(out.valid) and int(out.score) >= 70
        state.llm_issues = [f"LLM-критик: {i}" for i in out.issues if str(i).strip()]
        state.llm_score = int(out.score)
        state.steps.append(f"CRITIC: valid={out.valid}, score={out.score}, замечаний={len(out.issues)}")
    except Exception as exc:  # LLM недоступна — остаёмся на правилах
        state.llm_valid = None
        state.steps.append(f"CRITIC: LLM недоступна ({type(exc).__name__}), используем только правила")
    need_fix = (not state.rule_valid) or state.llm_valid is False
    state.next_node = "REVISER" if need_fix else "END"
    return state


def node_reviser(state: ValidationState) -> ValidationState:
    issues = state.rule_issues + state.llm_issues
    improved = None
    if state.use_llm:
        from llm import chat_json

        system = (
            "Ты — агент-редактор HR-вопросов. Перепиши вопрос первичного интервью так, чтобы он был "
            "законным, этичным, ясным и с ОДНИМ фокусом (ровно один вопросительный знак, без «и как…»), "
            "с опорой на конкретный факт из резюме, с закрытыми кавычками и скобками, не длиннее 200 символов, "
            "грамотно: без опечаток, с правильными предлогами и падежами (например, «об отгрузке», а не «о отгрузке»). "
            "Никогда не спрашивай о возрасте, семье, детях, беременности, религии, национальности, здоровье, "
            "политике, ориентации, внешности и личной жизни. Если исходный вопрос дискриминационный, "
            "замени его профессиональным вопросом по той же теме интервью. "
            "Отвечай только JSON: {\"improved_question\": str}."
        )
        user = (
            f"Вакансия: {_vacancy_brief(state.vacancy)}\n"
            f"Тема: {state.topic or 'опыт'}\n"
            + (f"Вопрос должен оставаться про ОДИН пункт вакансии: «{state.focus.get('aspect')}».\n" if state.focus.get("aspect") else "")
            + f"Исходный вопрос: {(state.question or '')[:600]}\n"
            + (f"Предыдущая неудачная правка: {state.improved_question}\n" if state.revise_rounds and state.improved_question else "")
            + f"Замечания: {'; '.join(issues) or 'нет'}"
        )
        try:
            user += f"\nРезюме: {(state.resume or '')[:1200]}"
            out = chat_json(ReviserOut, system, user, temperature=0.2, seed=43)
            improved = (out.improved_question or "").strip() or None
            state.steps.append(f"REVISER: предложена новая формулировка ({len(improved or '')} символов)")
        except Exception as exc:
            state.steps.append(f"REVISER: LLM недоступна ({type(exc).__name__}), берём безопасный шаблон")
    if not improved and state.compliance_ok and all(i.startswith("Пунктуация") for i in state.rule_major) and state.rule_major:
        improved = fix_punctuation(state.question)
        state.steps.append("REVISER: механически закрыты кавычки/скобки")
    if not improved:
        improved = safe_template(state.topic, state.vacancy, state.focus)
        state.steps.append("REVISER: безопасный шаблон по теме")
    if _key(improved) in state.scored:
        # редактор вернул уже оценённый текст: повторную оценку не делаем, пробуем другой вариант — шаблон
        state.steps.append("REVISER: формулировка совпала с уже оценённой — повторный вызов критика пропущен")
        tpl = safe_template(state.topic, state.vacancy, state.focus)
        if _key(tpl) not in state.scored:
            improved = tpl
            state.steps.append("REVISER: вместо дубля взят безопасный шаблон по теме")
    state.improved_question = improved
    state.revise_rounds += 1
    state.next_node = "VERIFY"
    return state


def node_verify(state: ValidationState) -> ValidationState:
    text = state.improved_question or ""
    res = rule_check(text, state.vacancy, state.resume, state.previous)
    ent = _register(state, text, res)
    state.final_score = ent["score"]
    if not res["valid"]:
        if state.use_llm and state.revise_rounds < 2 and state.compliance_ok is not None:
            state.llm_issues = state.llm_issues + [f"Правила (правка): {i}" for i in res["issues"]]
            state.steps.append(f"VERIFY: правка не прошла правила ({'; '.join(res['issues'])}) → ещё один раунд редактора")
            state.next_node = "REVISER"
            return state
        fallback = safe_template(state.topic, state.vacancy, state.focus)
        state.steps.append(f"VERIFY: переписанный вариант не прошёл правила ({'; '.join(res['issues'])}) → шаблон")
        fent = _register(state, fallback)
        state.improved_question = fallback
        state.final_score = fent["score"]
        if state.use_llm and state.llm_valid is not None:
            try:
                fent, out, cached = _llm_score_once(state, fallback)
                state.final_llm_score = fent["llm_score"]
                state.final_score = fent["score"]
                state.steps.append(f"VERIFY-CRITIC (шаблон): score={fent['llm_score']}" + (" (из кэша)" if cached else ""))
            except Exception as exc:  # noqa: BLE001
                state.steps.append(f"VERIFY-CRITIC: LLM недоступна ({type(exc).__name__})")
    else:
        state.steps.append(f"VERIFY: переписанный вариант прошёл правила (score={res['score']})")
        if state.use_llm and state.llm_valid is not None:
            # Итоговый балл = min(правила, LLM); критик вызывается один раз на каждый уникальный текст.
            try:
                ent, out, cached = _llm_score_once(state, text)
                state.final_llm_score = ent["llm_score"]
                state.final_score = ent["score"]
                state.steps.append(
                    f"VERIFY-CRITIC: score={ent['llm_score']}" + (" (повтор текста — оценка из кэша)" if cached else "")
                    + (f", замечания: {'; '.join(ent.get('critic_issues') or [])}" if ent.get("critic_issues") and not cached else "")
                )
                if ent["llm_score"] < 70 and state.revise_rounds < 2:
                    state.llm_issues = state.llm_issues + [f"LLM-критик (правка): {i}" for i in ent.get("critic_issues") or []]
                    state.steps.append("VERIFY: правка слабее 70 баллов → ещё один раунд редактора")
                    state.next_node = "REVISER"
                    return state
            except Exception as exc:  # noqa: BLE001
                state.steps.append(f"VERIFY-CRITIC: LLM недоступна ({type(exc).__name__})")
    state.next_node = "END"
    return state


def focus_question(kind: str, aspect: str, bucket: int = 0) -> str:
    """Грамотный одноаспектный вопрос про конкретный пункт вакансии (пробел/уточнение). Без склонения пункта: он в «».
    kind: требование | обязанность | плюс; bucket: 0 — в резюме нет, 1 — упомянуто кратко, 2 — подтвердить."""
    a = " ".join((aspect or "").split()).strip(" .;,")
    if len(a) > 90:
        a = a[:90].rsplit(" ", 1)[0]
    if kind == "обязанность":
        return f"Как вы решали задачу «{a}» на прошлых местах работы?"
    if kind == "плюс":
        return f"Расскажите, в каких задачах вы сталкивались с «{a}»?"
    if bucket == 0:
        return f"В вашем резюме нет деталей по пункту «{a}». Расскажите, в каких задачах вы с этим сталкивались?"
    if bucket == 1:
        return f"Вы упоминаете «{a}» лишь кратко. Можете привести один конкретный пример из практики?"
    return f"Какой самый показательный пример из вашей практики по пункту «{a}»?"


def safe_template(topic: str, vacancy: dict | None, focus: dict | None = None) -> str:
    if focus and focus.get("aspect") and focus.get("kind") in ("требование", "обязанность", "плюс"):
        return focus_question(focus["kind"], focus["aspect"], int(focus.get("bucket", 0)))
    title = (vacancy or {}).get("title") or "этой вакансии"
    key = (topic or "").lower()
    for k, tpl in SAFE_TEMPLATES.items():
        if k in key or key in k:
            return tpl.format(title=title)
    return SAFE_TEMPLATES["опыт"].format(title=title)


class QuestionValidatorGraph:
    """Оркестратор в стиле MultiAgentGraph (14-я лаба): явные узлы и переходы."""

    def __init__(self):
        self.nodes: Dict[str, Callable[[ValidationState], ValidationState]] = {
            "RULES": node_rules,
            "CRITIC": node_critic,
            "REVISER": node_reviser,
            "VERIFY": node_verify,
        }

    def run(self, state: ValidationState) -> QuestionVerdict:
        node = "RULES"
        for _ in range(8):
            if node == "END":
                break
            state = self.nodes[node](state)
            node = state.next_node
        return _verdict(state)


def _verdict(state: ValidationState) -> QuestionVerdict:
    issues = list(dict.fromkeys(state.rule_issues + state.llm_issues))
    # Комплаенс по правилам — жёсткий запрет, LLM его не может «разрешить».
    valid = state.rule_valid and state.llm_valid is not False
    score = state.rule_score
    if state.llm_score is not None:
        # строгая агрегация: итог не выше худшего из двух судей
        score = min(score, state.llm_score)
    if not state.compliance_ok:
        score = min(score, 15)
    best = _best(state)
    final_score_override = None
    final_llm_override = state.final_llm_score
    if valid:
        improved = None
    elif best is not None and best["order"] == 0:
        # ни одна правка не оказалась лучше исходного допустимого текста — не заменяем более слабым вариантом
        improved = None
        final_score_override = best["score"]
        state.steps.append(f"BEST: оставлен исходный вариант (score={best['score']}): правки были не лучше")
    elif best is not None:
        improved = best["text"]
        final_score_override = best["score"]
        final_llm_override = best["llm_score"]
        if _key(improved) != _key(state.improved_question or ""):
            state.steps.append(f"BEST: выбран лучший из проверенных вариантов (score={best['score']})")
    else:
        improved = state.improved_question
    return QuestionVerdict(
        question=state.question,
        topic=state.topic,
        valid=valid,
        issues=issues,
        improved_question=improved,
        score=max(0, min(100, int(score))),
        final_score=(final_score_override if final_score_override is not None
                     else (state.final_score if improved else max(0, min(100, int(score))))),
        rule_score=state.rule_score,
        llm_score=state.llm_score,
        final_llm_score=final_llm_override,
        revise_rounds=state.revise_rounds,
        rule_issues=state.rule_issues,
        llm_issues=state.llm_issues,
        compliance_ok=state.compliance_ok,
        relevance=state.relevance,
        mode="rules+llm" if state.use_llm and state.llm_valid is not None else "rules",
        steps=state.steps,
    )


_GRAPH = QuestionValidatorGraph()


def validate_question(
    question: str,
    vacancy: dict | None = None,
    resume: str = "",
    topic: str = "",
    previous: list[str] | None = None,
    use_llm: bool = True,
    focus: dict | None = None,
) -> QuestionVerdict:
    state = ValidationState(
        question=question or "",
        topic=topic or "",
        focus=dict(focus or {}),
        vacancy=vacancy or {},
        resume=resume or "",
        previous=list(previous or []),
        use_llm=use_llm,
    )
    return _GRAPH.run(state)


def validate_questions(
    questions: list[dict],
    vacancy: dict | None = None,
    resume: str = "",
    use_llm: bool = True,
) -> list[QuestionVerdict]:
    """Проверяет список {topic, question}. Для поиска дублей учитывает уже итоговые формулировки."""
    verdicts: list[QuestionVerdict] = []
    finals: list[str] = []
    for q in questions:
        v = validate_question(
            q.get("question") or "", vacancy, resume, q.get("topic") or "", previous=finals, use_llm=use_llm,
            focus=q.get("focus"),
        )
        verdicts.append(v)
        finals.append(v.final_question)
    return verdicts


def apply_verdicts(questions: list[dict], verdicts: list[QuestionVerdict]) -> list[dict]:
    """Подставляет исправленные формулировки и сохраняет метаданные валидации в вопросах."""
    out = []
    for q, v in zip(questions, verdicts):
        item = dict(q)
        item["validated"] = True
        item["validation_valid"] = v.valid
        item["validation_score"] = v.score
        if v.improved_question:
            item["original_question"] = q.get("question")
            item["question"] = v.improved_question
            item["rewritten_by_validator"] = True
        out.append(item)
    return out
