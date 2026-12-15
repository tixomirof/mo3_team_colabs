"""Экспорт входа в Яндекс для бота aihr_telemost (запускать на ПК, окно не открывается):
    python web/telemost_bot/export_telemost_session.py
Берёт уже авторизованный профиль Chrome из ML-HW13 (.chrome_profile) и сохраняет cookies/localStorage Телемоста в
W:\aihr_data\telemost\storage_state.json (монтируется в контейнер только для чтения). Значения cookies не печатаются.
Если вход в профиле истёк: запустите MCP ML-HW13 (start.ps1), войдите в Яндекс в его окне Chrome и повторите экспорт."""
import json
import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "labs" / "ML-HW13" / ".chrome_profile"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else r"W:\aihr_data\telemost\storage_state.json")
OUT.parent.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(str(PROFILE), channel="chrome", headless=True,
                                               args=["--disable-blink-features=AutomationControlled"])
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    page.goto("https://telemost.yandex.ru/", wait_until="domcontentloaded")
    page.wait_for_timeout(4000)
    ctx.storage_state(path=str(OUT))
    ctx.close()
names = {c["name"] for c in json.load(open(OUT, encoding="utf-8"))["cookies"]}
ok = {"Session_id", "sessionid2"} <= names
print(f"Сохранено: {OUT} · cookies: {len(names)} · вход в Яндекс: {'есть' if ok else 'НЕТ — войдите в профиль ML-HW13 и повторите'}")
sys.exit(0 if ok else 1)
