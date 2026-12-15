"""AI-HR · бот Яндекс Телемоста (изолированный контейнер aihr_telemost).

Headless Chromium (Playwright) с сохранённой сессией Яндекса (storage_state.json, только чтение):
  POST /meetings            {session_id, token, title}  → только создаёт встречу в Телемосте (бот в неё не входит);
                                                          ответ: join_url — ссылка уходит кандидату в приглашении
  POST /sessions            {session_id, token, title, join_url?} → бот входит во встречу (по расписанию: за 5 минут
                                                          до начала) и ведёт голосовое собеседование; без join_url —
                                                          создаёт новую встречу и сразу входит (старый режим)
  GET  /sessions/{token}    состояние бота, задержки по репликам
  POST /sessions/{token}/stop  бот выходит из встречи
  GET  /health

Звук (без виртуальных драйверов): в страницу встречи внедряется hook.js — микрофон бота заменяется потоком WebAudio,
в который проигрывается озвучка Silero; звук собеседников снимается с удалённых WebRTC-дорожек, режется VAD на реплики
и уходит WAV-файлом в приложение (POST /api/app/c/{token}/audio → GigaAM → граф LangGraph).
"""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from playwright.async_api import async_playwright

log = logging.getLogger("aihr.telemost")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
APP = os.environ.get("AIHR_APP_BASE", "http://web:8000").rstrip("/")
STATE = os.environ.get("TELEMOST_STORAGE_STATE", "/state/storage_state.json")
SHOTS = Path(os.environ.get("TELEMOST_SHOTS", "/work/shots"))
MAX_MIN = float(os.environ.get("TELEMOST_MAX_MINUTES", "90"))
BOT_NAME = os.environ.get("TELEMOST_BOT_LABEL", "AI-HR · интервьюер")
HOOK = (Path(__file__).with_name("hook.js")).read_text(encoding="utf-8")
ARGS = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=no-user-gesture-required",
        "--disable-blink-features=AutomationControlled", "--no-sandbox", "--disable-dev-shm-usage"]
CREATE_LABELS = [r"^Новый звонок$", r"Создать видеовстречу", r"Создать встречу", r"Начать звонок"]
JOIN_RE = re.compile(r"/(?:j|private-join)/(\d{6,})")

app = FastAPI(title="AI-HR Telemost bot")
_pw = None
_browser = None
_lock = asyncio.Lock()
SESSIONS: dict[str, "BotSession"] = {}


async def browser():
    global _pw, _browser
    async with _lock:
        if _browser is None or not _browser.is_connected():
            _pw = _pw or await async_playwright().start()
            _browser = await _pw.chromium.launch(headless=True, args=ARGS)
        return _browser


def user_agent(ver: str) -> str:
    return f"Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{ver} Safari/537.36"


async def new_context(storage: bool, on_utterance=None):
    br = await browser()
    kw = dict(locale="ru-RU", user_agent=user_agent(br.version), viewport={"width": 1280, "height": 800},
              timezone_id="Asia/Yekaterinburg")
    if storage:
        if not Path(STATE).exists():
            raise RuntimeError(f"Нет файла сессии Яндекса {STATE}: войдите в Яндекс и экспортируйте storage_state")
        kw["storage_state"] = STATE
    ctx = await br.new_context(**kw)
    await ctx.grant_permissions(["microphone", "camera"], origin="https://telemost.yandex.ru")
    await ctx.expose_binding("__aihrMode", lambda src: True)
    await ctx.expose_binding("__aihrUtterance", lambda src, b64, ts: on_utterance and on_utterance(b64, ts))
    await ctx.add_init_script(HOOK)
    return ctx


def call_frame(page):
    for f in page.frames:
        if "private-join" in (f.url or ""):
            return f
    return None


async def click_visible(root, labels, timeout=3000) -> str | None:
    for lab in labels:
        pat = re.compile(lab, re.I)
        for loc in (root.get_by_role("button", name=pat), root.get_by_text(pat)):
            try:
                n = await loc.count()
            except Exception:
                continue
            for i in range(min(n, 6)):
                el = loc.nth(i)
                try:
                    if await el.is_visible():
                        await el.click(timeout=timeout)
                        return lab
                except Exception:
                    continue
    return None


async def controls(fr) -> list[str]:
    try:
        return await fr.eval_on_selector_all(
            "button", "els=>els.filter(e=>e.offsetParent).map(e=>(e.innerText||e.getAttribute('aria-label')||'').trim()).filter(Boolean)")
    except Exception:
        return []


async def ensure_media_on(fr) -> dict:
    out = {}
    for _ in range(3):
        c = await controls(fr)
        if "Включить микрофон" in c:
            out["mic"] = await click_visible(fr, [r"^Включить микрофон$"])
        if "Включить камеру" in c:
            out["cam"] = await click_visible(fr, [r"^Включить камеру$"])
        await asyncio.sleep(0.8)
        c = await controls(fr)
        if "Включить микрофон" not in c and "Включить камеру" not in c:
            break
    c = await controls(fr)
    out["microphone"] = "off" if "Включить микрофон" in c else "on"
    out["camera"] = "off" if "Включить камеру" in c else "on"
    return out


async def create_meeting(ctx, join: bool = True) -> tuple[object, str]:
    page = await ctx.new_page()
    await page.goto("https://telemost.yandex.ru/", wait_until="domcontentloaded")
    for _ in range(20):
        if "Новый звонок" in await controls(page):
            break
        await page.wait_for_timeout(500)
    if "Войти" in await controls(page) and "Новый звонок" not in await controls(page):
        await shot(page, "not_logged_in")
        raise RuntimeError("Сессия Яндекса недействительна (кнопка «Войти»): нужен повторный экспорт storage_state")
    if not await click_visible(page, CREATE_LABELS):
        await shot(page, "no_create_button")
        raise RuntimeError("Не найдена кнопка «Новый звонок» в Телемосте")
    join = None
    for _ in range(60):
        await page.wait_for_timeout(500)
        for f in page.frames:
            m = JOIN_RE.search(f.url or "")
            if m:
                join = f"https://telemost.yandex.ru/j/{m.group(1)}"
        if join and call_frame(page):
            break
    if not join or not call_frame(page):
        await shot(page, "no_join_url")
        raise RuntimeError("Встреча не создалась: нет ссылки /j/…")
    if not join:
        await page.close()
        return None, join
    await enter_call(page)
    return page, join


async def join_meeting(ctx, url: str):
    """Войти по ссылке /j/… в уже созданную встречу (организатор — та же учётная запись Яндекса)."""
    page = await ctx.new_page()
    await page.goto(url, wait_until="domcontentloaded")
    for _ in range(60):
        fr = call_frame(page)
        if fr:
            c = await controls(fr)
            if "Подключиться" in c or "Выйти из встречи" in c:
                break
        else:
            await click_visible(page, [r"^Продолжить в браузере$"], timeout=1500)
        await page.wait_for_timeout(500)
    if not call_frame(page):
        await shot(page, "join_no_frame")
        raise RuntimeError("Не открылось окно встречи по ссылке " + url)
    await enter_call(page)
    c = await controls(call_frame(page))
    if "Выйти из встречи" not in c:
        await shot(page, "join_failed")
        raise RuntimeError("Бот не смог войти во встречу")
    return page


async def enter_call(page) -> None:
    fr = call_frame(page)
    for _ in range(10):
        c = await controls(fr)
        if "Выйти из встречи" in c and "Подключиться" not in c:
            break
        await click_visible(fr, [r"^Подключиться$"])
        await page.wait_for_timeout(700)


async def shot(page, name: str) -> str | None:
    try:
        SHOTS.mkdir(parents=True, exist_ok=True)
        p = SHOTS / f"{time.strftime('%Y%m%d_%H%M%S')}_{name}.png"
        await page.screenshot(path=str(p))
        return str(p)
    except Exception:
        return None


class BotSession:
    def __init__(self, session_id: str, token: str, title: str, join_url: str = ""):
        self.session_id, self.token, self.title = session_id, token, title
        self.planned_url = join_url
        self.ctx = self.page = None
        self.join_url = ""
        self.status = "создаётся"
        self.error = ""
        self.created = time.time()
        self.utt: asyncio.Queue = asyncio.Queue()
        self.loop = asyncio.get_running_loop()
        self.played: set[int] = set()
        self.turns: list[dict] = []
        self.media: dict = {}
        self.task: asyncio.Task | None = None
        self.stop_flag = False
        self.last_utt_end = None
        self.listen = None

    def on_utterance(self, b64: str, ts: float):
        self.loop.call_soon_threadsafe(self.utt.put_nowait, (b64, float(ts or 0), time.time()))

    async def start(self):
        self.ctx = await new_context(True, self.on_utterance)
        if self.planned_url:
            self.page, self.join_url = await join_meeting(self.ctx, self.planned_url), self.planned_url
        else:
            self.page, self.join_url = await create_meeting(self.ctx)
        self.joined_at = time.time()
        fr = call_frame(self.page)
        try:
            await fr.evaluate("s=>window.__aihr.setLabel(s)", BOT_NAME)
        except Exception:
            pass
        self.media = await ensure_media_on(fr)
        self.status = "в звонке, ждёт кандидата"
        await shot(self.page, f"{self.token}_joined")
        self.task = asyncio.create_task(self.run())

    async def frame_eval(self, js, arg=None):
        fr = call_frame(self.page)
        if fr is None:
            raise RuntimeError("окно встречи закрыто")
        return await fr.evaluate(js, arg)

    async def set_listen(self, on: bool):
        if on != self.listen:
            await self.frame_eval("v=>{window.__aihr.listen=v}", on)
            self.listen = on

    async def run(self):
        api = f"{APP}/api/app/c/{self.token}"
        async with httpx.AsyncClient(timeout=120) as http:
            while not self.stop_flag:
                try:
                    st = (await http.get(api)).json()
                except Exception as exc:  # noqa: BLE001
                    self.error = f"приложение недоступно: {exc}"
                    await asyncio.sleep(2)
                    continue
                # 1) speak every new AI-HR reply in order
                for m in st.get("messages", []):
                    if m.get("speaker") != "AI-HR" or m["id"] in self.played:
                        continue
                    tts = m.get("tts") or ""
                    if tts == "ready":
                        await self.set_listen(False)
                        wav = (await http.get(f"{api}/tts/{m['id']}")).content
                        t_play = time.time()
                        dur = float(await self.frame_eval("b=>window.__aihr.play(b)", base64.b64encode(wav).decode()))
                        self.played.add(m["id"])
                        try:
                            await http.post(f"{api}/played/{m['id']}")
                        except Exception:
                            pass
                        if self.last_utt_end:
                            self.turns.append({"message_id": m["id"], "latency_s": round(t_play - self.last_utt_end, 2),
                                               "speech_s": round(dur, 1)})
                            self.last_utt_end = None
                        self.status = "говорит"
                        await asyncio.sleep(dur + 0.4)
                    elif tts.startswith("error"):
                        self.played.add(m["id"])
                    else:
                        break      # wait for TTS of this message before later ones
                pending = any(m.get("speaker") == "AI-HR" and m["id"] not in self.played and not str(m.get("tts") or "").startswith("error")
                              for m in st.get("messages", []))
                if st.get("ended") and not pending:
                    self.status = "собеседование завершено"
                    await asyncio.sleep(3)
                    break
                if st.get("status") and re.search(r"Отказ|не пришёл", st["status"]):
                    self.status = "кандидат отказался / не пришёл"
                    break
                listen = st.get("waiting") == "answer" and not st.get("busy") and not pending
                await self.set_listen(listen)
                if listen:
                    self.status = "слушает кандидата"
                elif st.get("waiting") in ("arrival", "consent"):
                    self.status = "в звонке, ждёт кандидата"
                # 2) send candidate utterances to the app (GigaAM → граф)
                while not self.utt.empty():
                    b64, ts, got = self.utt.get_nowait()
                    if not listen:
                        continue
                    r = await http.post(f"{api}/audio", files={"file": ("telemost.wav", base64.b64decode(b64), "audio/wav")},
                                        data={"spoken_at": str(ts)})
                    if r.status_code == 200 and r.json().get("speech"):
                        self.last_utt_end = got
                        await self.set_listen(False)
                        log.info("%s: распознано «%s»", self.token, r.json().get("text", "")[:80])
                        break
                if time.time() - self.created > MAX_MIN * 60:
                    self.status = "превышено время ожидания"
                    break
                await asyncio.sleep(0.4)
        await self.close()

    async def close(self):
        self.stop_flag = True
        try:
            fr = call_frame(self.page) if self.page else None
            if fr:
                await click_visible(fr, [r"^Выйти из встречи$"], timeout=2000)
                await asyncio.sleep(1)
        except Exception:
            pass
        try:
            if self.ctx:
                await self.ctx.close()
        except Exception:
            pass
        self.ctx = None
        if not self.status.startswith(("собеседование", "кандидат", "превышено", "ошибка")):
            self.status = "бот вышел из встречи"

    def info(self) -> dict:
        return {"session_id": self.session_id, "token": self.token, "join_url": self.join_url, "status": self.status,
                "joined_at": getattr(self, "joined_at", None),
                "error": self.error, "media": self.media, "turns": self.turns, "alive": self.ctx is not None}


class SessionIn(BaseModel):
    session_id: str
    token: str
    title: str = "Собеседование AI-HR"
    join_url: str = ""


@app.get("/health")
async def health():
    return {"status": "ok", "storage_state": Path(STATE).exists(), "sessions": len([s for s in SESSIONS.values() if s.ctx])}


@app.post("/sessions")
async def create(body: SessionIn):
    old = SESSIONS.get(body.token)
    if old and old.ctx is not None:
        return old.info()
    s = BotSession(body.session_id, body.token, body.title, body.join_url)
    SESSIONS[body.token] = s
    try:
        await asyncio.wait_for(s.start(), timeout=90)
    except Exception as exc:  # noqa: BLE001
        s.status, s.error = "ошибка", str(exc)
        log.exception("telemost start failed")
        await s.close()
        raise HTTPException(502, f"Телемост недоступен: {exc}")
    return s.info()


@app.post("/meetings")
async def create_only(body: SessionIn):
    """Только создать встречу (ссылка для приглашения); бот войдёт в неё позже — POST /sessions с join_url."""
    ctx = await new_context(True)
    try:
        _, url = await asyncio.wait_for(create_meeting(ctx, join=False), timeout=90)
    except Exception as exc:  # noqa: BLE001
        log.exception("telemost create failed")
        raise HTTPException(502, f"Телемост недоступен: {exc}")
    finally:
        try:
            await ctx.close()
        except Exception:
            pass
    log.info("%s: встреча создана %s (бот войдёт по расписанию)", body.token, url)
    return {"join_url": url, "created_at": time.time()}


@app.get("/sessions/{token}")
async def get(token: str):
    s = SESSIONS.get(token)
    if not s:
        raise HTTPException(404, "нет такой сессии")
    return s.info()


@app.post("/sessions/{token}/stop")
async def stop(token: str):
    s = SESSIONS.get(token)
    if not s:
        raise HTTPException(404, "нет такой сессии")
    if s.task:
        s.stop_flag = True
    else:
        await s.close()
    return {"ok": True}
