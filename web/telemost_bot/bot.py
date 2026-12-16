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
# FR-012: сколько секунд без remoteTracks после того, как кандидат уже был → disconnect
PEER_GONE_S = float(os.environ.get("TELEMOST_PEER_GONE_S", "8"))
HOOK = (Path(__file__).with_name("hook.js")).read_text(encoding="utf-8")
# fake-ui — чтобы не было диалога прав; fake-device оставляем как запасной путь ОС,
# но hook.js обязан подменить GUM на тишину+canvas (иначе зелёный testsrc и писк микрофона).
_SILENCE_WAV = Path(__file__).with_name("silence.wav")
ARGS = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
        "--autoplay-policy=no-user-gesture-required",
        "--disable-blink-features=AutomationControlled", "--no-sandbox", "--disable-dev-shm-usage"]
if _SILENCE_WAV.is_file():
    ARGS.append(f"--use-file-for-fake-audio-capture={_SILENCE_WAV}")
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
        self.peer_seen = False          # кандидат хоть раз был (T-35: не говорить в пустой звонок)
        self.peer_live = False          # сейчас есть remoteTracks
        self.peer_lost_since: float | None = None
        self.disconnect_sent = False    # FR-012: уже сообщили графу об обрыве
        self.reconnect_sent = False     # FR-012: уже отправили reconnect после возврата peer
        self.recent_chat: list[str] = []

    def on_utterance(self, b64: str, ts: float):
        self.loop.call_soon_threadsafe(self.utt.put_nowait, (b64, float(ts or 0), time.time()))
        self.peer_seen = True           # первая фраза кандидата = запасной сигнал присутствия
        self.peer_live = True
        self.peer_lost_since = None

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

    async def _refresh_peer(self) -> bool:
        """Живой peer по remoteTracks (не «навсегда» после первого появления)."""
        live = False
        try:
            st = await self.frame_eval("()=>window.__aihr && window.__aihr.state()")
            if isinstance(st, dict):
                live = int(st.get("remoteTracks") or 0) > 0 or bool(st.get("hasPeer"))
        except Exception:
            live = False
        if live:
            self.peer_seen = True
            self.peer_live = True
            self.peer_lost_since = None
            return True
        if self.peer_live or (self.peer_seen and self.peer_lost_since is None):
            self.peer_lost_since = time.time()
        self.peer_live = False
        return False

    async def _post_event(self, http: httpx.AsyncClient, api: str, kind: str) -> bool:
        try:
            r = await http.post(f"{api}/event", data={"kind": kind})
            if r.status_code == 200:
                log.info("%s: event %s ok", self.token, kind)
                return True
            log.info("%s: event %s → %s %s", self.token, kind, r.status_code, r.text[:120])
        except Exception as exc:  # noqa: BLE001
            log.info("%s: event %s failed: %s", self.token, kind, exc)
        return False

    async def _send_chat(self, text: str) -> None:
        """Дублировать реплику в чат Телемоста (мягкий fail, если UI недоступен)."""
        parts, buf = [], (text or "").strip()
        while buf:
            parts.append(buf[:420])
            buf = buf[420:]
        for p in parts:
            try:
                ok = await self.frame_eval("t=>window.__aihr && window.__aihr.sendChat ? window.__aihr.sendChat(t) : false", p)
                if ok:
                    self.recent_chat.append(p)
                    if len(self.recent_chat) > 30:
                        self.recent_chat = self.recent_chat[-20:]
            except Exception as exc:  # noqa: BLE001
                log.info("chat send skipped: %s", exc)
                break

    async def frame_eval(self, js, arg=None):
        fr = call_frame(self.page)
        if fr is None:
            raise RuntimeError("окно встречи закрыто")
        return await fr.evaluate(js, arg)

    async def set_listen(self, on: bool):
        if on != self.listen:
            await self.frame_eval("v=>{window.__aihr.listen=v}", on)
            self.listen = on

    async def flush_remote_dump(self, http: "httpx.AsyncClient", api: str) -> None:
        """Слить накопленный remote PCM кандидата в приложение (для interview recording)."""
        try:
            dump = await self.frame_eval("()=>window.__aihr && window.__aihr.takeRemoteDump && window.__aihr.takeRemoteDump()")
        except Exception:
            return
        if not dump or not dump.get("b64") or not dump.get("samples"):
            return
        try:
            pcm = base64.b64decode(dump["b64"])
            files = {"file": ("remote.pcm", pcm, "application/octet-stream")}
            data = {"started_at": str(dump.get("started_at") or 0), "rate": str(dump.get("rate") or 16000), "append": "1"}
            r = await http.post(f"{api}/remote_dump", files=files, data=data)
            if r.status_code == 200:
                log.info("%s: remote_dump +%s samples", self.token, dump.get("samples"))
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: remote_dump failed: %s", self.token, exc)

    async def run(self):
        api = f"{APP}/api/app/c/{self.token}"
        last_dump = 0.0
        async with httpx.AsyncClient(timeout=120) as http:
            while not self.stop_flag:
                try:
                    st = (await http.get(api)).json()
                except Exception as exc:  # noqa: BLE001
                    self.error = f"приложение недоступно: {exc}"
                    await asyncio.sleep(2)
                    continue
                peer = await self._refresh_peer()
                try:
                    self.aihr_snap = await self.frame_eval("()=>window.__aihr && window.__aihr.state()")
                except Exception:
                    self.aihr_snap = None
                w = st.get("waiting") or ""
                # FR-012: кандидат пропал из звонка → disconnect; вернулся на reconnect → reconnect
                if w in ("answer", "ready") and self.peer_seen and not peer:
                    gone = self.peer_lost_since is not None and (time.time() - self.peer_lost_since) >= PEER_GONE_S
                    if gone and not self.disconnect_sent:
                        if await self._post_event(http, api, "disconnect"):
                            self.disconnect_sent = True
                            self.status = "обрыв связи кандидата"
                elif w == "reconnect" and peer and not self.reconnect_sent:
                    if await self._post_event(http, api, "reconnect"):
                        self.reconnect_sent = True
                        self.disconnect_sent = False
                        self.status = "кандидат переподключился"
                elif w != "reconnect":
                    self.reconnect_sent = False
                    if peer:
                        self.disconnect_sent = False

                # 1) speak — только когда кандидат на связи (T-35); после обрыва не говорим в пустоту
                can_speak = bool(peer) and not self.disconnect_sent and w != "reconnect"
                if not self.peer_seen:
                    self.status = "в звонке, ждёт кандидата"
                # rejoin: уже озвученные (played_at) не повторять — иначе спам «готов?»
                for m in st.get("messages", []):
                    if m.get("speaker") == "AI-HR" and m.get("played_at"):
                        self.played.add(m["id"])
                # но текущий вопрос на answer/ready после входа бота — сказать ещё раз
                # (после падения Docker пользователь иначе слышит тишину)
                if not getattr(self, "_reask_current", False) and w in ("answer", "ready"):
                    last_ai = None
                    for m in st.get("messages", []):
                        if m.get("speaker") == "AI-HR" and (m.get("tts") == "ready" or m.get("played_at")):
                            last_ai = m["id"]
                    if last_ai is not None:
                        self.played.discard(last_ai)
                        self._reask_current = True
                        log.info("%s: re-ask current question %s after join", self.token, last_ai)
                for m in st.get("messages", []):
                    if m.get("speaker") != "AI-HR" or m["id"] in self.played:
                        continue
                    if not can_speak:
                        break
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
                        # чат — один раз на текст, без дублей при rejoin
                        txt = (m.get("text") or "").strip()
                        if txt and txt not in self.recent_chat:
                            await self._send_chat(txt)
                        if self.last_utt_end:
                            self.turns.append({"message_id": m["id"], "latency_s": round(t_play - self.last_utt_end, 2),
                                               "speech_s": round(dur, 1)})
                            self.last_utt_end = None
                        self.status = "говорит"
                        await asyncio.sleep(dur + 0.4)
                    elif tts.startswith("error"):
                        self.played.add(m["id"])
                    else:
                        break  # pending TTS — ждём, не блокируя уже готовые ниже? только break
                pending = any(m.get("speaker") == "AI-HR" and m["id"] not in self.played
                              and not m.get("played_at")
                              and not str(m.get("tts") or "").startswith("error")
                              for m in st.get("messages", []))
                if st.get("ended") and not pending:
                    self.status = "собеседование завершено"
                    await asyncio.sleep(3)
                    break
                if st.get("status") and re.search(r"Отказ|не пришёл|не явил|отмен", st["status"], re.I):
                    self.status = "кандидат отказался / не явился / отмена"
                    break
                # слушать всегда в живом звонке (кроме озвучки / обрыва / конца) — иначе пропускаем «готов»
                ended = bool(st.get("ended")) or w in ("finished", "decision", "failed", "none")
                listen = (not pending and not st.get("busy") and not ended
                          and not self.disconnect_sent and w != "reconnect")
                await self.set_listen(listen)
                if self.disconnect_sent or w == "reconnect":
                    self.status = "обрыв связи — ждёт переподключения кандидата"
                elif listen:
                    self.status = ("слушает кандидата" if w == "answer"
                                   else "ждёт готовности кандидата" if w == "ready"
                                   else "в звонке, слушает")
                elif w in ("arrival", "consent", "slot_wait", "bot_wait") and not pending:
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
                    if r.status_code == 200 and not r.json().get("speech"):
                        continue  # шум / не тот этап — слушаем дальше
                if time.time() - self.created > MAX_MIN * 60:
                    self.status = "превышено время ожидания"
                    break
                # периодически сливаем remote PCM кандидата на сервер (запись интервью)
                if time.time() - last_dump >= 20:
                    await self.flush_remote_dump(http, api)
                    last_dump = time.time()
                await asyncio.sleep(0.4)
            # финальный слив remote перед выходом
            try:
                await self.flush_remote_dump(http, api)
            except Exception:
                pass
        await self.close()

    async def close(self):
        self.stop_flag = True
        # ещё раз попытаться слить dump, если страница ещё жива
        try:
            api = f"{APP}/api/app/c/{self.token}"
            async with httpx.AsyncClient(timeout=60) as http:
                await self.flush_remote_dump(http, api)
        except Exception:
            pass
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
                "error": self.error, "media": self.media, "turns": self.turns, "alive": self.ctx is not None,
                "listen": self.listen, "peer_seen": self.peer_seen, "peer_live": self.peer_live,
                "aihr": getattr(self, "aihr_snap", None)}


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
    # повторный вход (watchdog rejoin): старая сессия уже мертва — убираем
    if old:
        old.stop_flag = True
        try:
            await old.close()
        except Exception:  # noqa: BLE001
            pass
        SESSIONS.pop(body.token, None)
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
    s = SESSIONS.pop(token, None)
    if not s:
        raise HTTPException(404, "нет такой сессии")
    s.stop_flag = True
    try:
        if s.task and not s.task.done():
            s.task.cancel()
            try:
                await s.task
            except (asyncio.CancelledError, Exception):
                pass
    except Exception:  # noqa: BLE001
        pass
    await s.close()
    return {"ok": True}
