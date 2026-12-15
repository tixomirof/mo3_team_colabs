"""Real two-way audio test through Yandex Telemost (runs inside the aihr_telemost container, headless):
HR creates a session (video_mode=telemost) → the bot creates a real meeting and joins → a headless guest «candidate»
joins by the link with a WebAudio microphone and speaks Russian WAVs (Silero 'aidar') → the bot transcribes them via
the app (GigaAM) and answers aloud (Silero 'xenia') → the guest records what it hears for an ASR check."""
import asyncio, base64, json, sys, time
from pathlib import Path
import httpx
sys.path.insert(0, "/bot")
import bot as B
import logging; logging.getLogger("httpx").setLevel(logging.WARNING)

APP = "http://web:8000"
OUT = Path("/work/test"); OUT.mkdir(parents=True, exist_ok=True)
T0 = time.time()
def log(*a): print(f"[{time.time()-T0:6.1f}]", *a, flush=True)
ANSWERS = ["cand1.wav", "cand2.wav"]

async def main():
    hr = httpx.Client(base_url=APP, timeout=120)
    hr.post("/api/app/login", json={"user_id": "hr1", "password": "23082003"}).raise_for_status()
    body = {"vacancy_id": "uchet-1c", "email": "telemost-test@example.com", "corpus_id": 3051, "interview_datetime": "2026-12-15 21:30",
            "time_limit_min": 15, "video_mode": "telemost",
            "scenario": ["Расскажите о вашем опыте работы в учёте.", "Почему вам интересна эта вакансия?"]}
    r = hr.post("/api/app/sessions", json=body); r.raise_for_status()
    sid = r.json()["session_id"]; token = r.json()["candidate_link"].split("/")[-1]
    log("session", sid, token)
    class _C:
        base = f"{APP}/api/app/c/{token}"; cl = httpx.Client(timeout=60)
        def get(self, p=""): return self.cl.get(self.base + p)
        def post(self, p, **kw): return self.cl.post(self.base + p, **kw)
    c = _C()
    while True:
        st = c.get("").json()
        if st.get("waiting") == "arrival" and st.get("room"): break
        if time.time() - T0 > 400: raise SystemExit("preparation timeout " + json.dumps(st, ensure_ascii=False)[:300])
        await asyncio.sleep(2)
    room = st["room"]; log("room", room, "invitation link:", st["invitation"].get("meeting_link"))
    assert room["mode"] == "telemost", room
    heard = []
    def on_utt(b64, ts): heard.append((time.time(), base64.b64decode(b64)))
    g = await B.new_context(False, on_utt)
    page = await g.new_page()
    await page.goto(room["join_url"], wait_until="domcontentloaded")
    fr = None
    for _ in range(40):
        fr = B.call_frame(page)
        if fr and "Подключиться" in await B.controls(fr): break
        await page.wait_for_timeout(500)
    try:
        await fr.locator("input").first.fill("Кандидат (тест)")
    except Exception: pass
    log("guest join:", await B.click_visible(fr, [r"^Подключиться$"]))
    await page.wait_for_timeout(4000)
    log("guest media:", await B.ensure_media_on(fr))
    c.post("/join").raise_for_status()
    while c.get().json().get("waiting") != "consent": await asyncio.sleep(0.5)
    c.post("/consent", json={"agree": True}).raise_for_status()
    log("candidate joined + consent")
    await fr.evaluate("()=>{window.__aihr.listen=true}")
    answers = list(ANSWERS); said = []; last_ai = 0
    bot = httpx.Client(timeout=5)
    while time.time() - T0 < 900:
        st = c.get("").json()
        bs = bot.get(f"http://127.0.0.1:8790/sessions/{token}").json()
        if st.get("ended") and bs.get("status") != "говорит": break
        n_ai = sum(1 for m in st["messages"] if m["speaker"] == "AI-HR")
        if bs.get("status") == "слушает кандидата" and answers and n_ai > last_ai:
            await asyncio.sleep(1.5)
            if bot.get(f"http://127.0.0.1:8790/sessions/{token}").json().get("status") != "слушает кандидата": continue
            last_ai = n_ai
            wav = (OUT / answers.pop(0)).read_bytes()
            dur = await fr.evaluate("b=>window.__aihr.play(b)", base64.b64encode(wav).decode())
            said.append(time.time()); log(f"guest speaks answer ({dur:.1f}s)")
            await asyncio.sleep(dur + 3)
            continue
        if bs.get("status") == "слушает кандидата" and not answers and n_ai > last_ai and not said[-1:] == [-1]:
            log("answers done → HR ends the call")
            hr.post(f"/api/app/sessions/{sid}/control", json={"action": "end_call"})
            said.append(-1)
        await page.wait_for_timeout(700)
    await page.screenshot(path=str(OUT / "guest_call.png"))
    await asyncio.sleep(3)
    await g.close()
    for i, (t, wav) in enumerate(heard, 1):
        (OUT / f"guest_heard_{i}.wav").write_bytes(wav)
    bs = bot.get(f"http://127.0.0.1:8790/sessions/{token}").json()
    msgs = c.get("").json()["messages"]
    res = {"session": sid, "token": token, "join_url": room["join_url"], "bot": bs,
           "messages": [{"speaker": m["speaker"], "text": m["text"][:200], "confidence": m.get("confidence")} for m in msgs],
           "guest_heard": len(heard)}
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log("DONE", json.dumps({k: res[k] for k in ("guest_heard",)}), "turns:", bs.get("turns"))

asyncio.run(main())
