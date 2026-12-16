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
CLARIFY2_RE = re.compile(
    r"(?:сформулируйте|скажите|спросите|объясните)\s+(?:попроще|проще|понятнее)|не\s+понимаю\s+(?:вопрос|вас)|"
    r"не\s+понял\w*(?:\s+(?:суть|сути|вопрос\w*|что\s+вы))?"
    r"|что\s+имеется\s+в\s+виду|в\s+каком\s+смысле|непонятн\w+\s+вопрос",
    re.I,
)
# кандидат говорит, что confirm/вопрос не про то — не принимать как «да»
WRONG_CONFIRM_RE = re.compile(
    r"(?:друг\w*\s+вопрос|не\s+тот\s+вопрос|не\s+относит\w*|не\s+про\s+(?:эт|то|текущ)|"
    r"ответ\s+на\s+друг|это\s+не\s+(?:тот|про\s+эт)|мимо\s+(?:тем|вопрос)|не\s+с\s+тем)",
    re.I,
)
# служебные реплики / обращение к боту / процесс — НЕ ответ на вопрос собеседования
META_PROCESS_RE = re.compile(
    r"(?:^|\b)(?:я\s+)?запутал\w*|"
    r"не\s+понимаю\s+что\s+(?:происход|вы\s+хотите)|"
    r"что\s+вы\s+(?:от\s+меня\s+)?хотите|"
    r"это\s+не\s+(?:ответ|вопрос)|я\s+не\s+про\s+это|"
    r"перейд\w*\s+к\s+(?:следующ|друг)|следующ\w*\s+вопрос|"
    r"повтор\w*\s+пожалуйста|"
    r"вы\s+меня\s+(?:не\s+)?слыш|меня\s+слыш|"
    r"эй\s*,?\s*(?:бот|аи[\-\s]?hr|ai[\-\s]?hr)",
    re.I,
)
END_INTERVIEW_RE = re.compile(
    r"(?:законч\w*|заверш\w*|прекрат\w*|останови\w*|хватит)\s+"
    r"(?:собеседован\w*|интервью|встречу|опрос\w*)|"
    r"(?:собеседован\w*|интервью)\s+(?:законч\w*|заверш\w*)|"
    r"^\s*(?:вс[её]|хватит|стоп|достаточно)\s*[!.…]*$|"
    r"больше\s+не\s+хочу\s+(?:отвечать|продолжать)",
    re.I,
)


def is_meta_process(text: str) -> bool:
    """Служебная реплика / растерянность / обращение — не сохранять как ответ."""
    t = (text or "").strip()
    if not t:
        return True
    if is_hearing_check(t):
        return True
    if META_PROCESS_RE.search(t) and len(_words(t)) <= 12:
        return True
    if WRONG_CONFIRM_RE.search(t) and len(_words(t)) <= 14:
        return True
    return False
ORDINAL_RE = re.compile(r"^(?:перв|втор|трет|четв[её]рт|пят|следующ|друг|нов)\w*\s+вопрос\w*$", re.I)
FILLER = set("алло ало алё але да нет слышно слышу слышите слышно меня вы привет здравствуйте здрасьте добрый день вечер утро "
             "ага угу ну э ээ эээ эм м мм ммм так хорошо давайте ок окей начнем начнём понятно поехали готов готова сейчас "
             "секунду минуту минутку подождите ладно спасибо можно да-да угу-угу а".split())


VACANCY_CUES = ("ваканси", "обязанност")


class ILState2(G.InterviewLoopState, total=False):
    nonanswer_count: int
    meta_route: str
    awaiting_confirm: bool
    pending_answer: str
    answer_confirmed: bool
    confirm_summary: str
    confirm_chat: str


def _words(t: str) -> list:
    return re.findall(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)?", (t or "").lower())


def is_noise(text: str, conf: float | None) -> bool:
    """Шум распознавания: пусто/пунктуация/1 символ; или 1–2 слова с низкой уверенностью ASR.
    Короткие смысловые реплики (готов / да-нет / повтор / проще) не глушим — иначе ready/confirm зависают."""
    letters = re.sub(r"[^0-9a-zа-яё]", "", (text or "").lower())
    if len(letters) <= 1:
        return True
    if not (len(_words(text)) <= 2 and conf is not None and float(conf) < NOISE_MIN_CONF):
        return False
    return not keep_short_utterance(text)


def is_hearing_check(text: str) -> bool:
    """«Алло» / «вы меня слышите?» — проверка связи, не ответ на вопрос интервью."""
    t = re.sub(r"\s+", " ", (text or "").strip().lower().replace("ё", "е"))
    if not t:
        return False
    if re.fullmatch(r"(алло|ало|алом|allo|hello|хей|эй)([!?.,…]*)", t):
        return True
    if re.fullmatch(r"(слышно|слышите|слышишь)([!?.,…]*)", t):
        return True
    if re.search(r"\b(вы\s+меня\s+слыш|меня\s+слыш|слыш(ите|ишь|но)\s+меня|проверка\s+связи|есть\s+связь)\b", t):
        return True
    if re.search(r"\bслыш(ите|ишь|но)\b", t) and re.search(r"\b(меня|вы|вас|вообще|сейчас)\b", t):
        return True
    return False


def keep_short_utterance(text: str) -> bool:
    """Короткие фразы, которые нельзя отбрасывать как ASR-шум."""
    if is_hearing_check(text):
        return True
    if G.is_ready_to_start(text):
        return True
    if parse_yes_no(text) is not None:
        return True
    intent, _ = rule_intent2(text, False)
    return intent in ("repeat", "clarify", "skip")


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
    if is_hearing_check(t):
        return "nonanswer", "rules"
    if END_INTERVIEW_RE.search(t) and len(w) <= 12:
        return "end_interview", "rules"
    if is_meta_process(t):
        return "nonanswer", "rules"
    if REPEAT_RE.search(t) and len(w) <= 12:
        return "repeat", "rules"
    if (G.CLARIFY_RE.search(t) or CLARIFY2_RE.search(t)) and len(w) <= 25:
        return "clarify", "rules"
    if all(x in FILLER or re.fullmatch(r"э{1,}", x) or re.fullmatch(r"м{1,}", x) or re.fullmatch(r"а{1,}", x) for x in w) \
            or ORDINAL_RE.match(re.sub(r"[^\w\s-]", "", t).strip()):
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
INTENTS = ("candidate_question", "nonanswer", "answer", "skip", "repeat", "clarify", "end_interview")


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


# предпочтительно «верно» / «неверно» (ASR ловит лучше, чем да/нет); да/нет тоже принимаем
YES_NO_RE = re.compile(r"^\s*(верно|да|вс[её]\s+так|так\s+и\s+есть|правильно|угу|ага|yes|ок|окей|хорошо)\b", re.I)
NO_RE_CONFIRM = re.compile(
    r"^\s*(не\s*верно|неверно|нет|не\s+так|неправильно|мимо|no)\b", re.I,
)
# чистое подтверждение без хвоста «это не тот вопрос»
YES_NO_PURE_RE = re.compile(
    r"^\s*(верно|не\s*верно|неверно|да|нет|угу|ага|yes|no|ок|окей|хорошо|правильно|"
    r"вс[её]\s+так|так\s+и\s+есть|не\s+так|неправильно|мимо)"
    r"(?:\s*[,.]?\s*(?:верно|неверно|не\s*верно|да|нет))?[\s!.…]*$",
    re.I,
)
# слова-паразиты / заполнители для выжимки подтверждения (не путать с FILLER для nonanswer)
PARASITE_RE = re.compile(
    r"(?:^|\s)(?:э[\-э]*|э+|м+|а+|ну+|типа|короче|как\s+бы|в\s+общем(?:-то)?|в\s+целом|собственно(?:\s+говоря)?|"
    r"получается|значит|вот|это\s+самое|как\s+сказать|блин|слушай(?:те)?|ну\s+вот|"
    r"так\s+сказать|скажем\s+так|в\s+принципе|как\s+бы\s+то\s+ни\s+было|ээ+|эм+|хм+|угу|ага)"
    r"(?=\s|$|[.,!?…])",
    re.I,
)
# ведущие заполнители перед «да/верно» («Э-э, да, всё верно»)
LEADING_FILLER_RE = re.compile(r"^(?:э[\-э]*|м+|а+|ну)(?:\s*[.,…\-]+|\s+)+", re.I)


def strip_parasites(text: str) -> str:
    """Убрать эээ/ну/типа и прочие заполнители, сжав пробелы."""
    t = (text or "").strip()
    if not t:
        return ""
    prev = None
    while prev != t:
        prev = t
        t = PARASITE_RE.sub(" ", t)
    t = re.sub(r"\s+([.,!?…])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" ,.;:—-")
    return t


def parse_yes_no(text: str) -> bool | None:
    """Короткое подтверждение: верно / неверно (и да/нет). Учитывает «Э-э, да, всё верно»."""
    raw = (text or "").strip()
    if not raw:
        return None
    t = strip_parasites(raw)
    t = LEADING_FILLER_RE.sub("", t).strip(" ,.;:—-") or raw
    if WRONG_CONFIRM_RE.search(t) or WRONG_CONFIRM_RE.search(raw):
        # «да, это не тот вопрос» / «неверно, это другой» → отрицание выжимки, не yes
        if NO_RE_CONFIRM.search(t) or YES_NO_RE.search(t) or len(_words(t)) <= 12:
            return False
        return None
    # «неверно» / «не верно» (в т.ч. после заполнителя)
    if re.search(r"(?i)(?<![\w])не\s*верно\b|\bневерно\b", t) and len(_words(t)) <= 8:
        if not re.match(r"(?i)^\s*да\b", t):
            return False
    if NO_RE_CONFIRM.search(t) and not YES_NO_RE.search(t):
        return False
    # «Неверно, нет» — оба отрицания
    if NO_RE_CONFIRM.search(t) and re.search(r"\bнет\b", t, re.I) and not re.match(r"^\s*да\b", t, re.I):
        return False
    # «верно» / «всё верно» / «да, всё верно»
    if re.search(r"(?i)\b(?:вс[её]\s+)?верно\b", t) and len(_words(t)) <= 8:
        if not re.search(r"(?i)не\s*верно|\bневерно\b", t):
            return True
    if YES_NO_RE.search(t) and (YES_NO_PURE_RE.match(t) or len(_words(t)) <= 4):
        return True
    if YES_NO_RE.search(t) and len(_words(t)) <= 6 and not re.search(
            r"\b(не|другой|вопрос|ответ|относит)\b", t, re.I):
        return True
    return None


def summarize_answer(text: str) -> str:
    """Краткая выжимка ответа (≈12–22 слова): факты без паразитов и без додумывания."""
    cleaned = strip_parasites(text)
    words = cleaned.split() if cleaned else (text or "").strip().split()
    if not words:
        return "ответ не распознан"
    if len(words) <= 18:
        s = " ".join(words)
    else:
        s = " ".join(words[:16]).rstrip(" ,.;:") + "…"
    try:
        out = G.chat_text(
            [{"role": "system",
              "content": ("Сжать ответ кандидата до 12–20 слов. Только факты из текста, без додумывания. "
                          "Убери слова-паразиты (эээ, ну, типа, как бы, короче, вот, значит). "
                          "Без кавычек, без вступлений вроде «кандидат сказал». Одно предложение.")},
             {"role": "user", "content": cleaned or text}],
            temperature=0, seed=23, max_tokens=60).strip().split("\n")[0].strip()
        out = strip_parasites(out) or out
        ow = out.split()
        if 6 <= len(ow) <= 28 and not re.search(r"^(кандидат|он[аи]?|вы)\b", out, re.I):
            s = out
    except Exception:  # noqa: BLE001
        pass
    return s


def _looks_like_side_question(text: str, state) -> bool:
    """Вопрос кандидата (уточнение / о компании) во время подтверждения или ответа."""
    t = (text or "").strip()
    if not t or parse_yes_no(t) is not None:
        return False
    cand = bool(state.get("candidate_questions_offered"))
    intent, _ = rule_intent2(t, cand, False)
    if intent == "candidate_question":
        return True
    if "?" in t and len(_words(t)) <= 40:
        low = t.lower().replace("ё", "е")
        if any(c in low for c in G.COMPANY_CUES + VACANCY_CUES):
            return True
        # короткие уточнения к процессу («а что вы имеете в виду?») — clarify, не side Q
        if G.CLARIFY_RE.search(t) or CLARIFY2_RE.search(t):
            return False
        if cand or len(_words(t)) <= 18:
            return True
    return False


def il_classify_reply(state) -> dict:
    """Интенты + фаза подтверждения ответа (T-35): intents обрабатываются до confirm."""
    text = state.get("reply_text", "")
    # --- фаза «верно ли поняла» ---
    if state.get("awaiting_confirm"):
        # «это другой / не тот вопрос» — сброс выжимки, просим ответить на текущий вопрос
        if WRONG_CONFIRM_RE.search(text) and len(_words(text)) <= 14:
            return {"intent": "confirm_reject", "intent_source": "confirm_wrong_topic",
                    "awaiting_confirm": False, "answer_confirmed": False,
                    "pending_answer": "", "confirm_summary": "",
                    "bot_message": "Поняла, это была неверная формулировка. Ответьте, пожалуйста, на текущий вопрос."}
        yn = parse_yes_no(text)
        if yn is True:
            ans = (state.get("pending_answer") or text).strip()
            return {"intent": "answer", "intent_source": "confirm_yes", "reply_text": ans,
                    "pending_answer": "", "confirm_summary": "",
                    "awaiting_confirm": False, "answer_confirmed": True, "nonanswer_count": 0}
        if yn is False:
            return {"intent": "confirm_reject", "intent_source": "confirm_no", "awaiting_confirm": False,
                    "answer_confirmed": False, "pending_answer": "", "confirm_summary": "",
                    "bot_message": "Повторите, пожалуйста, ваш ответ."}
        # уточняющий вопрос кандидата — AI-HR ответит, затем снова попросит подтвердить ответ
        if _looks_like_side_question(text, state):
            return {"intent": "candidate_question", "intent_source": "confirm_side_q",
                    "awaiting_confirm": True, "answer_confirmed": False}
        # длинная реплика вместо да/нет — новый ответ, снова подтверждение
        if len(_words(text)) >= 5 and not is_noise(text, None):
            return {"intent": "confirm_update", "intent_source": "confirm_new", "pending_answer": text,
                    "awaiting_confirm": True, "answer_confirmed": False}
        return {"intent": "confirm_reask", "intent_source": "confirm_unclear", "awaiting_confirm": True}

    if text == G.UNINTELLIGIBLE:
        return {"intent": "answer", "intent_source": "rules", "answer_confirmed": True,
                "pending_answer": ""}  # неразборчиво — без confirm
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
        # LLM не должна записывать служебное как answer
        if intent == "answer" and is_meta_process(text):
            intent, source = "nonanswer", "rules (meta override)"
    # новый ответ на вопрос — не тащим старый pending в ask_confirm
    out = {"intent": intent, "intent_source": source, "answer_confirmed": False,
           "pending_answer": "", "confirm_summary": "", "awaiting_confirm": False}
    if intent in ("clarify", "nonanswer", "repeat", "end_interview", "skip"):
        out["answer_confirmed"] = False
    if intent == "answer":
        out["answer_confirmed"] = False
    return out


def _confirm_lines(summary: str) -> tuple[str, str]:
    # просим «верно» / «неверно» — ASR стабильнее, чем на «да» / «нет»
    chat = f"AI-HR поняла так: {summary}. Верно? (верно / неверно)"
    spoken = f"Правильно ли я поняла: {summary}? Скажите «верно» или «неверно»."
    return chat, spoken


def _ask_confirm(state) -> dict:
    """После ответа — краткая выжимка + подтверждение до следующего вопроса / уточнения (T-35)."""
    reply = (state.get("reply_text") or "").strip()
    pending = (state.get("pending_answer") or "").strip()
    # confirm_update уже положил новый текст в pending; иначе всегда свежий reply_text
    # (старый pending после «верно» больше не должен перебивать следующий ответ)
    if state.get("intent") == "confirm_update" or state.get("intent_source") == "confirm_new":
        text = pending or reply
    else:
        text = reply or pending
    # служебное / «запутался» / «закончить» — никогда не уводить в «правильно ли я поняла»
    if is_meta_process(text) or END_INTERVIEW_RE.search(text) or (
            rule_intent2(text, False)[0] in ("clarify", "nonanswer", "repeat", "end_interview")):
        main = _main_question(state)
        return {"pending_answer": "", "awaiting_confirm": False, "answer_confirmed": False,
                "confirm_summary": "", "bot_message": "Я вас слушаю. Вопрос был такой: " + main,
                "nonanswer_count": int(state.get("nonanswer_count") or 0)}
    if not text:
        text = "ответ не распознан"
    summary = summarize_answer(text)
    # защита: выжимка не должна совпадать со старым confirm_summary при другом reply
    chat, spoken = _confirm_lines(summary)
    # если только что ответили на вопрос кандидата — сначала ответ, затем снова confirm
    prev = (state.get("bot_message") or "").strip()
    if state.get("awaiting_confirm") and prev and "Правильно ли я поняла" not in prev and "верно вас поняла" not in prev.lower():
        prev = re.sub(r"\s*Вернёмся к собеседованию\.?\s*$", "", prev).strip()
        if prev and prev != spoken:
            spoken = f"{prev} А теперь подтвердите ваш ответ. {spoken}"
    return {"pending_answer": text, "awaiting_confirm": True, "answer_confirmed": False,
            "confirm_summary": summary, "confirm_chat": chat,
            "bot_message": spoken, "nonanswer_count": 0}


def _after_candidate_qa(state) -> str:
    """После ответа AI-HR на вопрос кандидата — снова подтверждение, если ждём да/нет по ответу."""
    if state.get("awaiting_confirm") and (state.get("pending_answer") or "").strip():
        return "ask_confirm"
    return "wait_event"


def route_candidate_question(state) -> str:
    it = state.get("intent")
    text = state.get("reply_text", "")
    if state.get("candidate_questions_offered") and G.NO_MORE_RE.search(text):
        return "candidate_done"
    if it == "end_interview" or (END_INTERVIEW_RE.search(text) and len(_words(text)) <= 12):
        return "candidate_done"
    if it in ("repeat", "clarify", "nonanswer", "confirm_reject", "confirm_reask"):
        return "meta_reply"
    if it == "confirm_update":
        # обновление тоже не должно быть служебной фразой
        if is_meta_process(text):
            return "meta_reply"
        return "ask_confirm"
    if state.get("candidate_questions_offered"):
        return "answer_candidate"
    if it == "candidate_question":
        return "answer_candidate"
    # настоящий ответ → сначала подтверждение (кроме уже подтверждённого / skip)
    if it == "answer" and not state.get("answer_confirmed") and not state.get("awaiting_confirm"):
        if is_meta_process(text):
            return "meta_reply"
        return "ask_confirm"
    if it == "skip":
        return "save_answer"
    return "save_answer"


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
    if it == "confirm_reject":
        return {"bot_message": "Повторите, пожалуйста, ваш ответ.", "meta_route": "wait_event",
                "awaiting_confirm": False, "pending_answer": "", "answer_confirmed": False}
    if it == "confirm_reask":
        summary = state.get("confirm_summary") or summarize_answer(state.get("pending_answer") or "")
        chat, spoken = _confirm_lines(summary)
        return {"bot_message": spoken, "confirm_chat": chat, "confirm_summary": summary,
                "meta_route": "wait_event", "awaiting_confirm": True}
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
            "followup_asked": True, "bot_message": text, "answer_saved": False, "nonanswer_count": 0,
            "answer_confirmed": False, "awaiting_confirm": False, "pending_answer": ""}


def _reset(fn):
    """Сброс счётчика nonanswer и confirm-состояния при новом озвученном вопросе."""
    def w(state):
        out = dict(fn(state) or {})
        out["nonanswer_count"] = 0
        out["pending_answer"] = ""
        out["confirm_summary"] = ""
        out["awaiting_confirm"] = False
        out["answer_confirmed"] = False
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
    # candidate_done уже есть в исходном словаре маршрутов — добавляем только meta/confirm
    src = src.replace(a, a + ' "meta_reply": "meta_reply", "ask_confirm": "ask_confirm",')
    edge_ac = '    g.add_edge("answer_candidate", "wait_event")\n'
    assert src.count(edge_ac) == 1, "answer_candidate→wait_event edge missing"
    src = src.replace(
        edge_ac,
        '    g.add_conditional_edges("answer_candidate", _after_candidate_qa,\n'
        '                            {"ask_confirm": "ask_confirm", "wait_event": "wait_event"})\n',
    )
    b = "    return g.compile(checkpointer=checkpointer)"
    assert src.count(b) == 1
    src = src.replace(
        b,
        '    g.add_node("meta_reply", logged_node("meta_reply", _meta_reply, P))\n'
        '    g.add_conditional_edges("meta_reply", _route_meta, {"save_answer": "save_answer", "wait_event": "wait_event"})\n'
        '    g.add_node("ask_confirm", logged_node("ask_confirm", _ask_confirm, P))\n'
        '    g.add_edge("ask_confirm", "wait_event")\n' + b,
    )
    ns = dict(vars(G))
    ns.update({"ILState2": ILState2, "il_classify_reply": il_classify_reply, "route_candidate_question": route_candidate_question,
               "il_check_followup": il_check_followup, "il_ask_followup": il_ask_followup,
               "il_voice_question": _reset(G.il_voice_question), "il_offer_candidate_questions": _reset(G.il_offer_candidate_questions),
               "_meta_reply": _meta_reply, "_route_meta": _route_meta, "_ask_confirm": _ask_confirm,
               "_after_candidate_qa": _after_candidate_qa})
    exec(compile(src, "<interview_graph_app>", "exec"), ns)
    return ns["build_interview_graph"](answer_candidate_graph, checkpointer=checkpointer)


_ORIG_BUILD = G.build_interview_graph


def install() -> None:
    G.ac_find_docs = ac_find_docs
    G.QA_RAG_SYSTEM = QA_RAG_SYSTEM2
    G.answer_candidate_graph = G.build_answer_candidate_graph()     # подграф собирается заново с новым поиском
    G.build_interview_graph = build_interview_graph
