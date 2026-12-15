"""Живой диалог собеседования (app-level поверх узлов ноутбука HW15, сам ноутбук не меняется).

Что добавлено к графу interview:
* намерения repeat (повторить текущий основной вопрос дословно) и clarify (переформулировать проще) — не сохраняются
  как ответ и не считаются уточнением; работают и на вопросах, и на этапе вопросов кандидата;
* nonanswer: приветствие/«алло»/междометие/«третий вопрос»/не по теме — вопрос переспрашивается, ответ не сохраняется;
  после 2 таких реплик на один вопрос — сохраняется «нет ответа» и собеседование идёт дальше;
* уточнение (follow-up) только для настоящего, но неполного ответа и со ссылкой на сказанное кандидатом;
* вопросы кандидата о вакансии отвечаются по «Карточке вакансии» + документам компании;
* устойчивый разбор JSON классификатора (temperature 0) с разумным фолбэком;
* is_noise() — фильтр шумов ASR («.», 1 символ, очень короткое с низкой уверенностью) ДО графа (используется в aihr_app).
"""
from __future__ import annotations

import inspect
import json
import logging
import re
from typing import TypedDict

from . import graphs_nb as G

log = logging.getLogger("aihr.dialogue")
NONANSWER_LIMIT = 2
NOISE_MIN_CONF = 0.85          # 1–2 слова с уверенностью ASR ниже порога считаем шумом

REPEAT_RE = re.compile(r"повтор\w*|ещ[её]\s+раз|как(?:ой|ой\s+был|ой\s+там)\s+(?:был\s+|там\s+)?вопрос|не\s+(?:рас)?слыша\w*|"
                       r"не\s+услыша\w*|что\s+за\s+вопрос|прослушал\w*|можно\s+вопрос\s+ещ", re.I)
CLARIFY2_RE = re.compile(r"(?:сформулируйте|скажите|спросите|объясните)\s+(?:попроще|проще|понятнее)|не\s+понимаю\s+(?:вопрос|вас)|"
                         r"что\s+имеется\s+в\s+виду|в\s+каком\s+смысле|непонятн\w+\s+вопрос", re.I)
ORDINAL_RE = re.compile(r"^(?:перв|втор|трет|четв[её]рт|пят|следующ|друг|нов)\w*\s+вопрос\w*$", re.I)
FILLER = set("алло ало алё але да нет слышно слышу слышите слышно меня вы привет здравствуйте здрасьте добрый день вечер утро "
             "ага угу ну э ээ эээ эм м мм ммм так хорошо давайте ок окей начнем начнём понятно поехали готов готова сейчас "
             "секунду минуту минутку подождите ладно спасибо можно да-да угу-угу а".split())


VACANCY_CUES = ("ваканси", "обязанност")


class ILState2(G.InterviewLoopState, total=False):
    nonanswer_count: int
    meta_route: str


def _words(t: str) -> list:
    return re.findall(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)?", (t or "").lower())


def is_noise(text: str, conf: float | None) -> bool:
    """Шум распознавания: пусто/пунктуация/1 символ; или 1–2 слова с низкой уверенностью ASR."""
    letters = re.sub(r"[^0-9a-zа-яё]", "", (text or "").lower())
    if len(letters) <= 1:
        return True
    return len(_words(text)) <= 2 and conf is not None and float(conf) < NOISE_MIN_CONF


def _strip_topic(q: str) -> str:
    return re.sub(r"^\[тема:[^\]]*\]\s*", "", q or "").strip()


def _main_question(state) -> str:
    q = state.get("current_question") or {}
    if state.get("current_is_followup") and state.get("transcript"):
        return _strip_topic(state["transcript"][-1].get("question", ""))
    return _strip_topic(q.get("question", ""))


def rule_intent2(text: str, cand_phase: bool, after_qa: bool = False):
    t = (text or "").strip()
    w = _words(t)
    if not w:
        return "nonanswer", "rules"
    if REPEAT_RE.search(t) and len(w) <= 12:
        return "repeat", "rules"
    if (G.CLARIFY_RE.search(t) or CLARIFY2_RE.search(t)) and len(w) <= 25:
        return "clarify", "rules"
    if all(x in FILLER for x in w) or ORDINAL_RE.match(re.sub(r"[^\w\s-]", "", t).strip()):
        return "nonanswer", "rules"
    if cand_phase:
        low0 = t.lower().replace("ё", "е")
        if "?" not in t and len(w) <= 8 and not any(c in low0 for c in VACANCY_CUES + tuple(G.COMPANY_CUES)):
            return "nonanswer", "rules"        # «да, есть вопросы», «задавайте» — ещё не сам вопрос
        return "candidate_question", "rules"
    if G.NO_MORE_RE.search(t) and len(w) <= 6:
        return "nonanswer", "rules"            # «вопросов больше нет» во время основных вопросов — не ответ
    if G.OFFTOPIC_RE.search(t) and "?" not in t:
        return "nonanswer", "rules"
    if G.SKIP_RE.search(t) and len(w) <= 8 and "?" not in t:
        return "skip", "rules"
    low = t.lower().replace("ё", "е")
    if "?" not in t:
        if not G.content_words(t) and len(w) <= 3:
            return "nonanswer", "rules"
        if after_qa and any(c in low for c in VACANCY_CUES):
            return None, None                  # «входит в обязанности вакансии…» — вопрос или ответ? решит LLM
        return "answer", "rules"
    if len(w) <= 40 and any(c in low for c in G.COMPANY_CUES):
        return "candidate_question", "rules"
    return None, None


INTENT_SYSTEM2 = (
    "Ты определяешь тип реплики кандидата на голосовом собеседовании. Варианты: "
    "answer — ответ по существу на текущий вопрос (даже короткий или неполный); "
    "candidate_question — кандидат задаёт свой вопрос о компании, вакансии, обязанностях, условиях, оплате, этапах найма; "
    "skip — прямо отказывается отвечать или говорит, что не знает ответа на вопрос; "
    "repeat — просит повторить вопрос / не расслышал / спрашивает, какой был вопрос; "
    "clarify — просит пояснить или переформулировать вопрос; "
    "nonanswer — приветствие, проверка связи, междометие или реплика не по теме, которая не является ответом. "
    'Отвечай только JSON: {"intent": "answer|candidate_question|skip|repeat|clarify|nonanswer"}.'
)
INTENTS = ("candidate_question", "nonanswer", "answer", "skip", "repeat", "clarify")


def parse_intent(raw: str) -> str | None:
    """Устойчивый разбор: сначала JSON, затем значение после «intent», затем любое известное слово в ответе."""
    raw = raw or ""
    try:
        v = json.loads(raw)
        if isinstance(v, dict):
            for val in v.values():
                if isinstance(val, str) and val.strip() in INTENTS:
                    return val.strip()
    except Exception:  # noqa: BLE001
        pass
    m = re.search(r"intent\W{0,6}([a-z_]+)", raw)
    if m and m.group(1) in INTENTS:
        return m.group(1)
    for it in INTENTS:
        if re.search(r"\b" + it + r"\b", raw):
            return it
    return None


def il_classify_reply(state) -> dict:
    """«Кандидат задал вопрос?» + повтор / пояснение / не-ответ."""
    text = state.get("reply_text", "")
    if text == G.UNINTELLIGIBLE:
        return {"intent": "answer", "intent_source": "rules"}
    cand = bool(state.get("candidate_questions_offered"))
    after_qa = (state.get("bot_message") or "").rstrip().endswith("Вернёмся к собеседованию.")
    intent, source = rule_intent2(text, cand, after_qa)
    if intent is None:
        raw = ""
        try:
            raw = G.chat_text([{"role": "system", "content": INTENT_SYSTEM2},
                               {"role": "user", "content": f"Текущий вопрос: {_main_question(state)}\nРеплика кандидата: {text}"}],
                              temperature=0, seed=11, max_tokens=40, fmt="json")
        except Exception:  # noqa: BLE001
            log.exception("intent llm failed")
        intent = parse_intent(raw)
        source = "llm" if intent else "rules (ответ LLM не разобран)"
        if intent is None:
            intent = "candidate_question" if "?" in text else "answer"
    return {"intent": intent, "intent_source": source}


def route_candidate_question(state) -> str:
    it = state.get("intent")
    if state.get("candidate_questions_offered") and G.NO_MORE_RE.search(state.get("reply_text", "")):
        return "candidate_done"
    if it in ("repeat", "clarify", "nonanswer"):
        return "meta_reply"
    if state.get("candidate_questions_offered"):
        return "answer_candidate"
    return "answer_candidate" if it == "candidate_question" else "save_answer"


SIMPLIFY_SYSTEM = ("Ты AI-HR на голосовом собеседовании. Перескажи вопрос проще и короче, своими словами, не меняя смысла. "
                   "Одно предложение, заканчивается «?». Без вступлений.")
SIMPLIFY_ANSWER_SYSTEM = ("Ты AI-HR. Перескажи свой предыдущий ответ кандидату проще и короче, не добавляя новых сведений. "
                          "1–2 коротких предложения. Без вступлений.")


def _simplify(system: str, text: str) -> str:
    try:
        out = G.chat_text([{"role": "system", "content": system}, {"role": "user", "content": text}],
                          temperature=0, seed=17, max_tokens=90).strip().split("\n")[0].strip()
        return out
    except Exception:  # noqa: BLE001
        return ""


def _meta_reply(state) -> dict:
    it = state.get("intent")
    cand = bool(state.get("candidate_questions_offered"))
    last = (state.get("bot_message") or "").strip()
    if cand:
        if it == "repeat":
            return {"bot_message": "Повторю: " + last, "meta_route": "wait_event"}
        if it == "clarify":
            s = _simplify(SIMPLIFY_ANSWER_SYSTEM, last) or last
            return {"bot_message": "Скажу проще: " + s, "meta_route": "wait_event"}
        return {"bot_message": "Пожалуйста, задайте ваш вопрос о компании или вакансии — или скажите «вопросов нет».",
                "meta_route": "wait_event"}
    main = _main_question(state)
    fu = _strip_topic((state.get("current_question") or {}).get("question", "")) if state.get("current_is_followup") else ""
    if it == "repeat":
        msg = "Повторю вопрос: " + main + (f" Уточнение: {fu}" if fu else "")
        return {"bot_message": msg, "meta_route": "wait_event"}
    if it == "clarify":
        s = _simplify(SIMPLIFY_SYSTEM, fu or main)
        if not s.endswith("?") or len(s.split()) < 3:
            s = fu or main
        return {"bot_message": "Сформулирую проще: " + s, "meta_route": "wait_event"}
    n = int(state.get("nonanswer_count") or 0) + 1
    if n >= NONANSWER_LIMIT:
        # второй не-ответ на тот же вопрос: фиксируем «нет ответа» и идём дальше
        return {"reply_text": "нет ответа", "intent": "skip", "nonanswer_count": 0, "meta_route": "save_answer"}
    return {"bot_message": "Я вас слушаю. Вопрос был такой: " + (fu or main), "nonanswer_count": n,
            "meta_route": "wait_event"}


def _route_meta(state) -> str:
    return state.get("meta_route") or "wait_event"


FOLLOWUP2_SYSTEM = (
    "Ты AI-HR на голосовом собеседовании. Кандидат ответил по теме, но неполно. Задай ОДИН короткий уточняющий вопрос, "
    "который явно опирается на сказанное кандидатом: начни с «Вы упомянули …» или «Вы сказали, что …», назови конкретную "
    "деталь из его ответа и спроси, чего не хватает (как именно, каким инструментом, какой был результат). "
    "Не спрашивай, что имеется в виду в вопросе собеседования. Одно предложение, заканчивается «?»."
)


def _stems(t: str) -> set:
    return {w[:5] for w in _words(t) if len(w) > 3}


def il_check_followup(state) -> dict:
    text = state.get("reply_text", "")
    if (state.get("current_is_followup") or state.get("followup_asked") or text == G.UNINTELLIGIBLE
            or state.get("intent") == "skip" or not G.content_words(text)):
        return {"needs_followup": False}
    try:
        ev = G.chat_json(G.EvalOut, G.EVAL_SYSTEM_TZ,
                         f"Вопрос: {_main_question(state)}\nОтвет кандидата: {text}\n"
                         f"Фрагменты резюме:\n{G.resume_snippets(state.get('resume', ''), _main_question(state))}",
                         temperature=0, seed=51, max_tokens=200)
        return {"needs_followup": bool(ev.on_topic and not ev.complete and not ev.covered_earlier)}
    except Exception:  # noqa: BLE001
        return {"needs_followup": False}


def il_ask_followup(state) -> dict:
    ans = state.get("reply_text", "")
    text = ""
    try:
        text = G.chat_text([{"role": "system", "content": FOLLOWUP2_SYSTEM},
                            {"role": "user", "content": f"Вопрос: {_main_question(state)}\nОтвет кандидата: {ans}"}],
                           temperature=0.2, seed=61, max_tokens=90).strip().split("\n")[0].strip()
    except Exception:  # noqa: BLE001
        pass
    if not text or not (_stems(text) & _stems(ans)):
        frag = " ".join(ans.split()[:8]).rstrip(" ,.…")
        text = f"Вы сказали: «{frag}». Расскажите подробнее, как именно вы это делали и какой был результат?"
    if not text.endswith("?"):
        text += "?"
    return {"current_question": {**state["current_question"], "question": text}, "current_is_followup": True,
            "followup_asked": True, "bot_message": text, "answer_saved": False, "nonanswer_count": 0}


def _reset(fn):
    def w(state):
        out = dict(fn(state) or {})
        out["nonanswer_count"] = 0
        return out
    w.__name__ = getattr(fn, "__name__", "node")
    return w


# ---- вопросы кандидата: карточка вакансии + документы компании
QA_RAG_SYSTEM2 = (
    "Ты AI-HR компании. Кандидат задал вопрос (или уточнил свой предыдущий вопрос) о компании или вакансии. "
    "Ответь, используя ТОЛЬКО приведённые документы. Документ «Карточка вакансии» содержит название, обязанности, "
    "требования и то, что будет плюсом; реплика вроде «входит в обязанности вакансии…» — это просьба перечислить обязанности. "
    "1–3 коротких предложения, без выдумок и без обещаний о решении по найму. Закрытые сведения не раскрывай. "
    "source_index=-1 ставь только если ни карточка вакансии, ни документы не содержат ответа. "
    'Отвечай только JSON: {"answer": "...", "source_index": номер документа или -1}.'
)


def vacancy_card(v: dict) -> dict:
    v = v or {}
    parts = [f"Вакансия: {v.get('title', '')}"]
    if v.get("team"):
        parts.append(f"Команда: {v['team']}")
    if v.get("city"):
        parts.append(f"Город: {v['city']}")
    if v.get("responsibilities"):
        parts.append(f"Обязанности: {v['responsibilities']}")
    if v.get("requirements"):
        parts.append("Требования: " + "; ".join(v["requirements"]))
    if v.get("nice_to_have"):
        parts.append("Будет плюсом: " + "; ".join(v["nice_to_have"]))
    if v.get("conditions"):
        parts.append(f"Условия: {v['conditions']}")
    return {"title": "Карточка вакансии", "version": "текущая версия", "text": ". ".join(parts)}


def ac_find_docs(state) -> dict:
    q = state.get("reply_text", "")
    prev = [x.get("question", "") for x in (state.get("qa_log") or [])][-1:]
    docs = G.retrieve_kb(" ".join(prev + [q]), k=2)
    return {"rag_docs": [vacancy_card(state.get("vacancy"))] +
                        [{"title": d["title"], "version": d["version"], "text": d["text"]} for d in docs]}


def build_interview_graph(answer_candidate_graph, checkpointer=None):
    src = inspect.getsource(_ORIG_BUILD)
    src = src.replace("g = StateGraph(InterviewLoopState)", "g = StateGraph(ILState2)")
    a = '{"answer_candidate": "answer_candidate", "save_answer": "save_answer",'
    assert src.count(a) == 1, "interview builder changed"
    src = src.replace(a, a + ' "meta_reply": "meta_reply",')
    b = "    return g.compile(checkpointer=checkpointer)"
    assert src.count(b) == 1
    src = src.replace(b, '    g.add_node("meta_reply", logged_node("meta_reply", _meta_reply, P))\n'
                         '    g.add_conditional_edges("meta_reply", _route_meta, {"save_answer": "save_answer", "wait_event": "wait_event"})\n' + b)
    ns = dict(vars(G))
    ns.update({"ILState2": ILState2, "il_classify_reply": il_classify_reply, "route_candidate_question": route_candidate_question,
               "il_check_followup": il_check_followup, "il_ask_followup": il_ask_followup,
               "il_voice_question": _reset(G.il_voice_question), "il_offer_candidate_questions": _reset(G.il_offer_candidate_questions),
               "_meta_reply": _meta_reply, "_route_meta": _route_meta})
    exec(compile(src, "<interview_graph_app>", "exec"), ns)
    return ns["build_interview_graph"](answer_candidate_graph, checkpointer=checkpointer)


_ORIG_BUILD = G.build_interview_graph


def install() -> None:
    G.ac_find_docs = ac_find_docs
    G.QA_RAG_SYSTEM = QA_RAG_SYSTEM2
    G.answer_candidate_graph = G.build_answer_candidate_graph()     # подграф собирается заново с новым поиском
    G.build_interview_graph = build_interview_graph
