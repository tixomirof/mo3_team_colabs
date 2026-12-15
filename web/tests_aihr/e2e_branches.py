"""Branch tests: consent refusal (FR-005/006) and time-limit ending (FR-030, NFR-003). Run inside chat_web."""
import json, sys, time
sys.path.insert(0, "/app/tests_aihr")
from e2e_test import client, check, wait, say_audio, cand_wait_bot, REPORT, OUT

BODY = {"video_mode": "browser", "vacancy_id": "uchet-1c", "email": "branch@example.com", "corpus_id": 3051, "interview_datetime": "2026-12-19 10:00",
        "timezone": "Asia/Yekaterinburg (UTC+5)", "key_questions": [], "time_limit_min": 30}

def new_session(hr):
    r = hr.post("/api/app/sessions", json=BODY).json(); sid = r["session_id"]; token = r["candidate_link"].split("/")[-1]
    wait(hr, sid, lambda d: d["waiting"].get("kind") == "arrival", 900, "arrival")
    return sid, token

def main():
    hr = client("hr1")
    # --- consent refusal
    sid, token = new_session(hr); cc = client()
    cc.post(f"/api/app/c/{token}/join").raise_for_status()
    wait(hr, sid, lambda d: d["waiting"].get("kind") == "consent", 300, "consent")
    cc.post(f"/api/app/c/{token}/consent", json={"agree": False}).raise_for_status()
    d = wait(hr, sid, lambda d: d["waiting"].get("kind") in ("finished", "decision", "failed") or "Отказ" in d["card"]["status"], 300, "refusal")
    q = [m for m in d["messages"] if m["speaker"] == "AI-HR" and m["text"].startswith("[тема:")]
    check("Отказ от согласия: вопросы не задавались (FR-006)", not q, d["card"]["status"])
    check("Отказ от согласия: оценённого отчёта нет (FR-006)", not d.get("reports"), [r.get("kind") for r in d.get("reports") or []])
    check("Отказ от согласия: отказ зафиксирован (FR-025)", any(c["agreed"] == 0 for c in d["consents"]), d["consents"][:1])
    st = cc.get(f"/api/app/c/{token}").json()
    check("Кандидат видит, что собеседование не состоится", "Отказ" in (st.get("status") or "") or st.get("ended"), st.get("status"))
    # --- time limit
    sid, token = new_session(hr); cc = client()
    cc.post(f"/api/app/c/{token}/join").raise_for_status()
    wait(hr, sid, lambda d: d["waiting"].get("kind") == "consent", 300, "consent")
    cc.post(f"/api/app/c/{token}/consent", json={"agree": True}).raise_for_status()
    st, bots, _ = cand_wait_bot(cc, token, 0, 600)
    webm, _ = say_audio("Последние четыре года работаю специалистом по учёту в торговой компании и веду первичные документы в 1С.", "branch_a1")
    last = max(m["id"] for m in st["messages"])
    with open(webm, "rb") as f:
        cc.post(f"/api/app/c/{token}/audio", files={"file": ("a.webm", f, "audio/webm")}).raise_for_status()
    st, bots, _ = cand_wait_bot(cc, token, last, 600)
    r = hr.post(f"/api/app/sessions/{sid}/control", json={"action": "time_limit"})
    check("Лимит времени: событие принято", r.status_code == 200, r.text[:120])
    d = wait(hr, sid, lambda d: d["waiting"].get("kind") in ("decision", "finished"), 900, "limit end")
    txt = " ".join(m["text"] for m in d["messages"] if m["speaker"] == "AI-HR")
    check("Лимит: предупреждение и прощание (FR-030, NFR-003)", "подходит к концу" in txt and "до свидания" in txt.lower(), txt[-200:])
    dump = json.dumps(d, ensure_ascii=False)
    check("Лимит: статус «Неполная» и непройденные темы зафиксированы (FR-030)", "Неполная" in dump and ("missed_topics" in dump or "Непройденные" in dump))
    json.dump(REPORT, open(OUT / "branches_report.json", "w"), ensure_ascii=False, indent=1)
    print("SUMMARY", sum(c["ok"] for c in REPORT["checks"]), "/", len(REPORT["checks"]), flush=True)

if __name__ == "__main__":
    main()
