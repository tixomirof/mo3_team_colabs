#!/usr/bin/env python3
"""MCP-сервер Яндекс Телемоста (ML-HW13).

В пакете mcp 2.x FastMCP переименован в MCPServer; декоратор @tool() и
транспорты stdio / SSE / streamable-http те же.

Запуск:
    python telemost_mcp_server.py                  # stdio (стандарт для MCP-клиентов)
    python telemost_mcp_server.py --transport http --port 8713
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer as FastMCP

ROOT = Path(__file__).resolve().parent
PROFILE_DIR = ROOT / ".chrome_profile"
RECORDINGS_DIR = ROOT / "recordings"
# Playwright/Chrome write their own temp download files (GUID names, CRX
# component updates) into downloads_path. Keep them out of recordings/.
DOWNLOAD_TMP_DIR = RECORDINGS_DIR / "_tmp"
WEBM_MAGIC = b"\x1a\x45\xdf\xa3"
DEBUG_DIR = ROOT / "debug"
USER_DOWNLOADS = Path.home() / "Downloads"
TELEMOST_URL = "https://telemost.yandex.ru"
JOIN_RE = re.compile(
    r"https://(?:telemost(?:\.360)?\.yandex\.ru)/j/[A-Za-z0-9_-]+",
    re.I,
)
PUBLIC_JOIN_RE = re.compile(r"https://telemost(?:\.360)?\.yandex\.ru/j/[A-Za-z0-9_-]+", re.I)

CREATE_LABELS = [
    r"Новый звонок",
    r"Начать звонок",
    r"Новый вызов",
    r"Создать видеовстречу",
    r"Создать встречу",
    r"Начать встречу",
    r"Новая встреча",
    r"New call",
    r"Start call",
    r"Create meeting",
    r"Start meeting",
]
JOIN_LOBBY_LABELS = [
    r"^Подключиться$",
    r"^Присоединиться$",
    r"Войти на встречу",
    r"^Join$",
]
# Only for the messenger home card, never on a /j/ lobby.
HOME_JOIN_CARD_LABELS = [
    r"Подключиться к звонку",
]
RETURN_TO_CALL_LABELS = [
    r"^На встрече$",
    r"На встрече",
    r"Вернуться к звонку",
    r"Вернуться на встречу",
    r"Открыть звонок",
]
# Visible when the device is currently ON — click to turn it off before/on join.
MIC_ON_LABELS = [
    r"Выключить микрофон",
    r"Отключить микрофон",
    r"Выключить звук",
    r"Mute microphone",
    r"^Mute$",
]
MIC_OFF_LABELS = [
    r"Включить микрофон",
    r"Микрофон выключен",
    r"Unmute microphone",
    r"^Unmute$",
]
CAMERA_ON_LABELS = [
    r"Выключить камеру",
    r"Отключить камеру",
    r"Выключить видео",
    r"Отключить видео",
    r"Turn off camera",
    r"Turn off video",
]
CAMERA_OFF_LABELS = [
    r"Включить камеру",
    r"Камера выключена",
    r"Turn on camera",
]
MORE_LABELS = [r"^Ещё$", r"^Еще$", r"^More$", r"Другие действия", r"Дополнительно"]
RECORD_MENU_LABELS = [
    r"Записать на компьютер",
    r"Record to computer",
    r"Записать звонок",
    r"Записать встречу",
    r"Начать запись",
    r"^Записать$",
    r"^Record$",
]
# Only explicit recording confirmations — never bare «Начать»/«Start»
# (those can match «Начать демонстрацию экрана» / «Start screen share»).
START_CONFIRM_LABELS = [r"Начать запись", r"Start recording"]
STOP_LABELS = [
    r"Остановить запись на компьютер",
    r"Остановить запись",
    r"Stop recording",
    r"Завершить запись",
]
LEAVE_LABELS = [
    r"Покинуть встречу",
    r"Покинуть звонок",
    r"Выйти из встречи",
    r"Завершить звонок",
    r"Завершить встречу",
    r"Покинуть",
    r"Leave meeting",
    r"Leave call",
    r"Leave",
    r"Hang up",
]


def _ensure_dirs() -> None:
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# Detection-only. Never passed to click_label / never clicked.
SCREEN_SHARE_RE = re.compile(
    r"демонстрац|показать экран|share screen|screen share|present screen|share your screen",
    re.I,
)


def _looks_like_screen_share(text: str | None) -> bool:
    return bool(text and SCREEN_SHARE_RE.search(str(text)))


def recording_url(filename: str) -> str:
    return f"/api/hw13/recordings/{filename}"


def probe_media(path: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"size_bytes": path.stat().st_size if path.exists() else 0, "duration_sec": None}
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration,size",
                "-of",
                "json",
                str(path),
            ],
            text=True,
            timeout=30,
        )
        fmt = (json.loads(out) or {}).get("format") or {}
        if fmt.get("duration") is not None:
            info["duration_sec"] = round(float(fmt["duration"]), 2)
        if fmt.get("size"):
            info["size_bytes"] = int(fmt["size"])
    except Exception as exc:  # noqa: BLE001
        info["probe_error"] = str(exc)
    return info


def _unique_recording_path(name: str) -> Path:
    """recordings/<name>.webm without overwriting an existing file."""
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    base = Path(name).name or f"Запись встречи {datetime.now():%d.%m.%Y %H_%M_%S}.webm"
    stem = Path(base).stem
    suffix = Path(base).suffix or ".webm"
    candidate = RECORDINGS_DIR / f"{stem}{suffix}"
    n = 2
    while candidate.exists():
        candidate = RECORDINGS_DIR / f"{stem} ({n}){suffix}"
        n += 1
    return candidate


def list_webm_files() -> list[Path]:
    files: list[Path] = []
    seen: set[str] = set()
    for folder in (RECORDINGS_DIR, USER_DOWNLOADS):
        if not folder.is_dir():
            continue
        for path in folder.glob("*.webm"):
            key = path.name.lower()
            if key in seen:
                continue
            seen.add(key)
            files.append(path)
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


def describe_recording(path: Path) -> dict[str, Any]:
    probe = probe_media(path)
    mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).astimezone()
    dest = path
    if path.parent.resolve() != RECORDINGS_DIR.resolve():
        # leftover in Downloads: copy into the lab folder when needed
        dest = path
    return {
        "filename": dest.name,
        "path": str(dest),
        "size_bytes": probe.get("size_bytes"),
        "duration_sec": probe.get("duration_sec"),
        "modified": mtime.strftime("%Y-%m-%d %H:%M:%S %z"),
        "download_url": recording_url(dest.name),
        **({"probe_error": probe["probe_error"]} if probe.get("probe_error") else {}),
    }


def _ok(**kwargs: Any) -> str:
    payload = {"status": "ok", **kwargs}
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _err(message: str, **kwargs: Any) -> str:
    payload = {"status": "error", "message": message, **kwargs}
    return json.dumps(payload, ensure_ascii=False, indent=2)


class BrowserWorker:
    """Playwright sync API живёт в одном потоке (иначе context/page падают)."""

    def __init__(self) -> None:
        self._q: queue.Queue[Any] = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="telemost-pw", daemon=True)
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._pw = None
        self.context = None
        self.page = None
        self.join_url: str | None = None
        self.recording = False
        self._download_lock = threading.Lock()
        self._downloads: list[Path] = []
        # Recordings captured in the current meeting session (any trigger:
        # MCP stop, Telemost «Завершить встречу для всех», manual stop, hangup).
        self.session_recordings: list[dict[str, Any]] = []
        self._unreported_recordings: list[dict[str, Any]] = []
        self._pending_downloads = 0
        self._thread.start()
        if not self._ready.wait(timeout=30):
            raise RuntimeError("Не удалось запустить поток Playwright")
        if self._error:
            raise RuntimeError(f"Playwright init failed: {self._error}") from self._error

    def _loop(self) -> None:
        try:
            from playwright.sync_api import sync_playwright

            self._pw_cm = sync_playwright()
            self._pw = self._pw_cm.__enter__()
            self._ready.set()
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._ready.set()
            return
        try:
            while True:
                try:
                    item = self._q.get(timeout=1.0)
                except queue.Empty:
                    # Sync Playwright only dispatches events while we call into it.
                    # Pump them when idle so a Telemost download (meeting ended
                    # for everyone, manual stop) is saved immediately.
                    self._idle_pump()
                    continue
                if item is None:
                    break
                func, args, kwargs, event, box = item
                try:
                    box["result"] = func(*args, **kwargs)
                except BaseException as exc:  # noqa: BLE001
                    box["error"] = exc
                finally:
                    event.set()
        finally:
            try:
                if self.context is not None:
                    self.context.close()
            except Exception:
                pass
            try:
                self._pw_cm.__exit__(None, None, None)
            except Exception:
                pass

    def call(self, func, *args, **kwargs):
        event = threading.Event()
        box: dict[str, Any] = {}
        self._q.put((func, args, kwargs, event, box))
        if not event.wait(timeout=180):
            raise TimeoutError(f"Playwright-операция превысила 180 с: {getattr(func, '__name__', func)}")
        if "error" in box:
            raise box["error"]
        return box.get("result")

    def shutdown(self) -> None:
        self._q.put(None)

    def _idle_pump(self) -> None:
        context = self.context
        if context is None:
            return
        try:
            pages = [p for p in context.pages if not p.is_closed()]
        except Exception:
            return
        if not pages:
            return
        try:
            pages[0].wait_for_timeout(50)
        except Exception:
            pass

    def _pump_events(self, seconds: float = 0.25) -> None:
        context = self.context
        page = None
        if context is not None:
            try:
                page = next((p for p in context.pages if not p.is_closed()), None)
            except Exception:
                page = None
        if page is None:
            time.sleep(seconds)
            return
        try:
            page.wait_for_timeout(max(1, int(seconds * 1000)))
        except Exception:
            time.sleep(seconds)

    def _drain_downloads(self, timeout: float = 2.0, *, want_new_since: int | None = None) -> bool:
        """Let pending download events finish. True if a (new) recording was captured."""
        start = time.time()
        deadline = start + max(0.3, timeout)
        min_until = start + min(0.6, timeout)
        while True:
            self._pump_events(0.25)
            with self._download_lock:
                pending = self._pending_downloads
                count = len(self.session_recordings)
            now = time.time()
            if pending == 0:
                if want_new_since is not None:
                    if count > want_new_since:
                        return True
                elif now >= min_until:
                    return count > 0
            if now >= deadline:
                return want_new_since is not None and count > want_new_since

    def _take_unreported(self) -> list[dict[str, Any]]:
        with self._download_lock:
            items = list(self._unreported_recordings)
            self._unreported_recordings.clear()
        return items

    def _has_unreported(self) -> bool:
        with self._download_lock:
            return bool(self._unreported_recordings)

    def _on_download(self, download) -> None:
        """Save ANY Telemost recording download at once (validated WebM, unique name)."""
        with self._download_lock:
            self._pending_downloads += 1
        tmp: Path | None = None
        suggested = ""
        try:
            suggested = Path(download.suggested_filename or "").name
            DOWNLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
            tmp = DOWNLOAD_TMP_DIR / f"incoming_{int(time.time() * 1000)}_{id(download)}.part"
            download.save_as(str(tmp))
            try:
                download.delete()  # drop Playwright's GUID temp copy
            except Exception:
                pass
            size = tmp.stat().st_size if tmp.exists() else 0
            head = b""
            if size:
                with tmp.open("rb") as fh:
                    head = fh.read(4)
            if size < 1024 or head != WEBM_MAGIC:
                self._nav_log(f"download ignored (not a WebM recording): {suggested!r} size={size} head={head.hex()}")
                return
            name = suggested if suggested.lower().endswith(".webm") else (
                f"Запись встречи {datetime.now():%d.%m.%Y %H_%M_%S}.webm"
            )
            dest = _unique_recording_path(name)
            os.replace(tmp, dest)
            tmp = None
            info = describe_recording(dest)
            with self._download_lock:
                self._downloads.append(dest)
                self.session_recordings.append(info)
                self._unreported_recordings.append(info)
            self.recording = False
            self._nav_log(
                f"captured recording download {dest.name} "
                f"({info.get('size_bytes')} bytes, {info.get('duration_sec')} s)"
            )
        except Exception as exc:  # noqa: BLE001
            self._nav_log(f"download capture failed for {suggested!r}: {exc}")
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass
            with self._download_lock:
                self._pending_downloads -= 1

    def _cleanup_download_tmp(self) -> None:
        DOWNLOAD_TMP_DIR.mkdir(parents=True, exist_ok=True)
        for item in DOWNLOAD_TMP_DIR.iterdir():
            try:
                if item.is_file():
                    item.unlink()
            except Exception:
                continue

    def ensure_browser(self) -> None:
        from playwright.sync_api import sync_playwright  # noqa: F401

        if self.context is not None:
            # drop closed pages
            pages = [p for p in self.context.pages if not p.is_closed()]
            if pages:
                if self.page is None or self.page.is_closed():
                    self.page = pages[0]
                return
            try:
                self.context.close()
            except Exception:
                pass
            self.context = None
        _ensure_dirs()
        self._cleanup_download_tmp()
        self.context = self._pw.chromium.launch_persistent_context(
            user_data_dir=str(PROFILE_DIR),
            channel="chrome",
            headless=False,
            accept_downloads=True,
            downloads_path=str(DOWNLOAD_TMP_DIR),
            viewport={"width": 1280, "height": 800},
            locale="ru-RU",
            args=[
                "--use-fake-ui-for-media-stream",
                "--autoplay-policy=no-user-gesture-required",
                "--disable-blink-features=AutomationControlled",
            ],
            ignore_default_args=["--enable-automation"],
        )
        try:
            self.context.grant_permissions(
                ["microphone", "camera", "clipboard-read", "clipboard-write"],
                origin="https://telemost.yandex.ru",
            )
            self.context.grant_permissions(
                ["microphone", "camera"],
                origin="https://telemost.360.yandex.ru",
            )
        except Exception:
            pass
        try:
            self.context.on("dialog", lambda dialog: dialog.accept())
        except Exception:
            pass
        self.context.on("download", self._on_download)
        pages = [p for p in self.context.pages if not p.is_closed()]
        self.page = pages[0] if pages else self.context.new_page()

    def screenshot(self, name: str) -> str | None:
        try:
            _ensure_dirs()
            path = DEBUG_DIR / f"{name}_{_now_stamp()}.png"
            page = self.page
            if page is None or page.is_closed():
                return None
            page.screenshot(path=str(path), full_page=True)
            return str(path)
        except Exception:
            return None

    def _visible(self, locator) -> bool:
        try:
            return locator.count() > 0 and locator.first.is_visible()
        except Exception:
            return False

    def _locator_roots(self):
        """Main pages plus iframes — the call toolbar lives in a child frame."""
        roots = []
        seen: set[int] = set()
        for page in self._open_pages():
            try:
                for frame in page.frames:
                    ident = id(frame)
                    if ident in seen:
                        continue
                    seen.add(ident)
                    roots.append(frame)
            except Exception:
                if id(page) not in seen:
                    seen.add(id(page))
                    roots.append(page)
        return roots

    def _is_telemost_url(self, url: str | None) -> bool:
        u = (url or "").lower()
        return "telemost.yandex.ru" in u or "telemost.360.yandex.ru" in u

    def _visible_button_texts(self) -> list[str]:
        texts: list[str] = []
        for root in self._locator_roots():
            try:
                chunk = root.eval_on_selector_all(
                    "button, a, [role='button'], [role='menuitem']",
                    "els => els.map(e => (e.innerText || e.getAttribute('aria-label') || '').trim())"
                    ".filter(Boolean).slice(0, 40)",
                )
                for t in chunk or []:
                    if t and t not in texts:
                        texts.append(t)
            except Exception:
                continue
        return texts

    def _label_locators(self, labels: list[str], root=None):
        root = root if root is not None else self.page
        assert root is not None
        for raw in labels:
            pat = re.compile(raw, re.I)
            safe = raw.replace("\\", "\\\\").replace("\'", "\\\'")
            yield raw, root.get_by_role("button", name=pat)
            yield raw, root.get_by_role("menuitem", name=pat)
            yield raw, root.get_by_role("link", name=pat)
            yield raw, root.get_by_text(pat, exact=False)
            yield raw, root.locator(f"[aria-label*='{safe}' i], [title*='{safe}' i]")

    def _control_caption(self, node) -> str:
        parts: list[str] = []
        for getter in (
            lambda: node.inner_text(timeout=400),
            lambda: node.get_attribute("aria-label"),
            lambda: node.get_attribute("title"),
            lambda: node.get_attribute("aria-description"),
        ):
            try:
                value = (getter() or "").strip()
            except Exception:
                value = ""
            if value and value not in parts:
                parts.append(value)
        return " ".join(parts)

    def click_label(self, labels: list[str], timeout_ms: int = 2500, roots=None) -> str | None:
        """Click the first visible matching control across the page and iframes.

        Never clicks screen sharing / «демонстрация экрана» controls, even if a
        short pattern such as «Начать» would otherwise match them.
        """
        safe_labels = [raw for raw in labels if not _looks_like_screen_share(raw)]
        if not safe_labels:
            return None
        deadline = time.time() + max(timeout_ms, 0) / 1000.0
        last_error: BaseException | None = None
        while True:
            for root in (roots if roots is not None else self._locator_roots()):
                for raw, loc in self._label_locators(safe_labels, root=root):
                    try:
                        total = loc.count()
                        if total == 0:
                            continue
                        for i in range(total):
                            node = loc.nth(i)
                            try:
                                if not node.is_visible():
                                    continue
                                caption = self._control_caption(node)
                                if _looks_like_screen_share(caption) or _looks_like_screen_share(raw):
                                    continue
                                node.click(timeout=1200)
                                try:
                                    text = (node.inner_text(timeout=500) or "").strip()
                                except Exception:
                                    text = ""
                                return text or raw or "clicked"
                            except Exception as exc:  # noqa: BLE001
                                last_error = exc
                                continue
                    except Exception as exc:  # noqa: BLE001
                        last_error = exc
                        continue
            if time.time() >= deadline:
                break
            page = self.page
            if page is not None and not page.is_closed():
                page.wait_for_timeout(150)
            else:
                time.sleep(0.15)
        _ = last_error
        return None

    def _open_pages(self):
        if self.context is None:
            return []
        pages = []
        for page in list(self.context.pages):
            try:
                if not page.is_closed():
                    pages.append(page)
            except Exception:
                continue
        def _rank(page) -> tuple[int, str]:
            try:
                url = page.url or ""
            except Exception:
                url = ""
            if JOIN_RE.search(url) or "/j/" in url:
                return (0, url)
            if "telemost" in url.lower():
                return (1, url)
            return (2, url)
        return sorted(pages, key=_rank)

    def _page_urls(self) -> list[str]:
        urls: list[str] = []
        for page in self._open_pages():
            try:
                urls.append(page.url or "")
            except Exception:
                continue
        return urls

    def _call_stage_is_open_or_collapsed(self) -> bool:
        """True if a live call exists — do not press Escape or generic close."""
        try:
            if self._has_compact_call_bar():
                return True
        except Exception:
            pass
        page = self.page
        if page is None or page.is_closed():
            return False
        try:
            return self._page_has_visible_name(page, r"На встрече", allow_text=True)
        except Exception:
            return False

    def _dismiss_popovers(self) -> None:
        page = self.page
        if page is None or page.is_closed():
            return
        # Escape / generic «Закрыть» would collapse the in-call stage or
        # close the «На встрече» tab (it has its own ×).
        if not self._call_stage_is_open_or_collapsed():
            try:
                page.keyboard.press("Escape")
            except Exception:
                pass
            self._dismiss_blocking_dialogs()
        self._dismiss_invite_link_popup()
        self._dismiss_status_menu()
        # Onboarding tooltip «А что ещё?» / column-width hint must not steal «Ещё» clicks.
        self.click_label([r"^А что ещё\?$", r"^Понятно$", r"^Хорошо$", r"^Закрыть$", r"^OK$"], timeout_ms=400)
        for sel in (
            "[role='dialog'] button[aria-label*='Закрыть']",
            "[role='dialog'] button:has-text('×')",
            "button:has-text('А что ещё?')",
        ):
            try:
                loc = page.locator(sel).first
                if loc.count() > 0 and loc.is_visible():
                    loc.click(timeout=600)
            except Exception:
                continue

    def _dismiss_status_menu(self) -> bool:
        """Close the presence/status dropdown («Не беспокоить», «В сети», …)."""
        page = self.page
        if page is None or page.is_closed():
            return False
        visible = False
        try:
            loc = page.get_by_text(re.compile(r"^Создать статус$", re.I)).first
            visible = loc.count() > 0 and loc.is_visible()
        except Exception:
            visible = False
        if not visible:
            return False
        self._nav_log("dismiss status/presence menu")
        try:
            page.keyboard.press("Escape")
            time.sleep(0.25)
        except Exception:
            pass
        if not visible:
            return True
        try:
            loc = page.get_by_text(re.compile(r"^Создать статус$", re.I)).first
            if loc.count() == 0 or not loc.is_visible():
                return True
        except Exception:
            return True
        # Click the already-open status chip to toggle the menu shut, or press Escape again.
        try:
            page.keyboard.press("Escape")
            time.sleep(0.2)
        except Exception:
            pass
        return True

    def _invite_link_popup_visible(self) -> bool:

        page = self.page
        if page is None or page.is_closed():
            return False
        try:
            loc = page.get_by_text(re.compile(r"Ссылка-приглашение в Телемост", re.I)).first
            return loc.count() > 0 and loc.is_visible()
        except Exception:
            return False

    def _dismiss_invite_link_popup(self) -> bool:
        """Close the home «Ссылка-приглашение в Телемост» modal (not a meeting /j/ link)."""
        if not self._invite_link_popup_visible():
            return False
        page = self.page
        assert page is not None
        self._nav_log("dismiss invite-link popup")
        try:
            page.keyboard.press("Escape")
            time.sleep(0.25)
        except Exception:
            pass
        if not self._invite_link_popup_visible():
            return True
        for factory in (
            lambda: page.get_by_role("button", name=re.compile(r"^(Закрыть|Close|×|✕)$", re.I)),
            lambda: page.locator("[role='dialog'] button[aria-label*='Закрыть' i]"),
            lambda: page.locator("[role='dialog'] button[aria-label*='Close' i]"),
            lambda: page.locator("[role='dialog'] button").filter(has_text=re.compile(r"^[×✕]$")),
        ):
            try:
                loc = factory().first
                if loc.count() == 0 or not loc.is_visible():
                    continue
                caption = ""
                try:
                    caption = (loc.inner_text(timeout=300) or "") + " " + (loc.get_attribute("aria-label") or "")
                except Exception:
                    caption = ""
                # Never click «Скопировать ссылку» in this personal-invite dialog.
                if re.search(r"Скопировать|Copy link", caption, re.I):
                    continue
                loc.click(timeout=800)
                time.sleep(0.25)
                break
            except Exception:
                continue
        return not self._invite_link_popup_visible()

    def _hangup_compact_call(self) -> bool:
        """Hang up a leftover compact-bar call so a new meeting can be created."""
        if not self._has_compact_call_bar():
            return False
        page = self.page
        if page is None or page.is_closed():
            return False
        for factory in (
            lambda: page.get_by_role("button", name=re.compile(r"Завершить звонок|Завершить встречу|Покинуть звонок|Hang up", re.I)),
            lambda: page.locator("[aria-label*='Завершить звонок' i], [title*='Завершить звонок' i]"),
            lambda: page.locator("[aria-label*='Покинуть' i], [title*='Покинуть' i]"),
        ):
            try:
                loc = factory().first
                if loc.count() == 0 or not loc.is_visible():
                    continue
                loc.click(timeout=1500)
                self._nav_log("hung up leftover compact call")
                time.sleep(0.8)
                return True
            except Exception:
                continue
        return False

    def _shutdown_browser(self) -> dict[str, Any]:
        """Close the Playwright Chrome window completely; keep .chrome_profile on disk."""
        pages_before = []
        try:
            pages_before = self._page_urls()
        except Exception:
            pages_before = []
        context = self.context
        self.page = None
        self.context = None
        self.join_url = None
        self.recording = False
        if context is not None:
            try:
                context.close()
                self._nav_log("closed Chrome persistent context")
            except Exception as exc:  # noqa: BLE001
                self._nav_log(f"context.close failed: {exc}")
                try:
                    for page in list(getattr(context, "pages", []) or []):
                        try:
                            if not page.is_closed():
                                page.close()
                        except Exception:
                            continue
                    context.close()
                except Exception:
                    pass
        # Leave self._pw running so ensure_browser() can launch Chrome again
        # from PROFILE_DIR (.chrome_profile) with the saved Yandex login.
        return {"browser_closed": True, "pages_before_close": pages_before}

    def _switch_to_meeting_page(self) -> bool:

        pages = self._open_pages()
        for page in pages:
            try:
                url = page.url or ""
            except Exception:
                continue
            if JOIN_RE.search(url) or "/j/" in url:
                self.page = page
                try:
                    page.bring_to_front()
                except Exception:
                    pass
                return True
        return False

    def _frame_has_visible_name(self, root, pattern: str, *, allow_text: bool = False) -> bool:
        factories = [
            lambda: root.get_by_role("button", name=re.compile(pattern, re.I)),
            lambda: root.get_by_role("menuitem", name=re.compile(pattern, re.I)),
            lambda: root.get_by_role("link", name=re.compile(pattern, re.I)),
            lambda: root.locator(f"[aria-label]").filter(has_text=re.compile(pattern, re.I)) if False else root.locator("[aria-label]").filter(
                has=root.locator(f"[aria-label]")
            ),
        ]
        # Direct aria-label match without relying on inner text.
        factories = [
            lambda: root.get_by_role("button", name=re.compile(pattern, re.I)),
            lambda: root.get_by_role("menuitem", name=re.compile(pattern, re.I)),
            lambda: root.get_by_role("link", name=re.compile(pattern, re.I)),
        ]
        if allow_text:
            factories.append(lambda: root.get_by_text(re.compile(pattern, re.I)))
        for factory in factories:
            try:
                loc = factory()
                for i in range(min(loc.count(), 12)):
                    try:
                        node = loc.nth(i)
                        if node.is_visible():
                            box = node.bounding_box()
                            if box and box.get("width", 0) >= 2 and box.get("height", 0) >= 2:
                                return True
                    except Exception:
                        continue
            except Exception:
                continue
        try:
            loc = root.locator("[aria-label], [title]")
            pat = re.compile(pattern, re.I)
            for i in range(min(loc.count(), 40)):
                try:
                    node = loc.nth(i)
                    if not node.is_visible():
                        continue
                    label = (node.get_attribute("aria-label") or "") + " " + (node.get_attribute("title") or "")
                    if pat.search(label):
                        box = node.bounding_box()
                        if box and box.get("width", 0) >= 2 and box.get("height", 0) >= 2:
                            return True
                except Exception:
                    continue
        except Exception:
            pass
        return False

    def _page_roots(self, page):
        try:
            return list(page.frames)
        except Exception:
            return [page]

    def _page_has_visible_name(self, page, pattern: str, *, allow_text: bool = False) -> bool:
        for root in self._page_roots(page):
            if self._frame_has_visible_name(root, pattern, allow_text=allow_text):
                return True
        return False

    def _has_visible_name(self, pattern: str, *, allow_text: bool = False) -> bool:
        """True if a matching control is visible on any open page/frame."""
        for page in self._open_pages():
            if self._page_has_visible_name(page, pattern, allow_text=allow_text):
                return True
        return False

    def _page_has_compact_call_bar(self, page) -> bool:
        """Mini 'Групповой звонок' bar on the messenger home (not the full stage).

        The Telemost home also lists past calls as «Групповой звонок» a few
        seconds after a call ends, so the caption alone is not proof: a live
        mini-bar always carries its own hangup control.
        """
        if page is None:
            return False
        caption = self._page_has_visible_name(page, r"Групповой звонок", allow_text=True)
        if not caption:
            try:
                loc = page.get_by_text(re.compile(r"Групповой звонок", re.I)).first
                caption = loc.count() > 0 and loc.is_visible()
            except Exception:
                caption = False
        if not caption:
            return False
        return bool(self._page_has_live_hangup(page))

    def _page_has_live_hangup(self, page) -> bool:
        for pat in (r"^Завершить звонок$", r"^Выйти из встречи$", r"^Покинуть встречу$", r"^Положить трубку$"):
            try:
                if self._page_has_visible_name(page, pat, allow_text=False):
                    return True
            except Exception:
                continue
        return False

    def _has_compact_call_bar(self) -> bool:
        """True if any open tab still shows the collapsed sidebar call bar."""
        for page in self._open_pages():
            if self._page_has_compact_call_bar(page):
                return True
        page = self.page
        if page is None or page.is_closed():
            return False
        return self._page_has_compact_call_bar(page)

    def _in_call_ui(self) -> bool:
        """True when the full in-call stage is open (toolbar with record / leave / hand).

        The compact sidebar bar on the messenger home is not enough.
        Share-button captions and preloaded «Поднять руку» on /chats are
        visibility probes only — never enough to skip expanding the bar,
        and share controls are never clicked.
        """
        full_stage_only = [
            r"Демонстрация экрана",
            r"Начать демонстрацию экрана",
            r"Показать экран",
            r"Share screen",
            r"Записать на компьютер",
            r"Остановить запись на компьютер",
            r"Остановить запись",
            r"Record to computer",
            r"Поднять руку",
            r"Выйти из встречи",
            r"Покинуть встречу",
            r"Участники",
            r"^Демонстрация$",
            r"^Чат$",
        ]
        # On messenger home (/chats) a11y strings for share and «Поднять руку»
        # stay in the tree even while the call is collapsed to the mini-bar.
        # The full stage often stays next to that mini-bar; toolbar captions
        # «Участники» / «Демонстрация» / «Чат» prove it is open (never clicked).
        strong = (
            r"Записать на компьютер",
            r"Остановить запись на компьютер",
            r"Остановить запись",
            r"Record to computer",
            r"Выйти из встречи",
            r"Покинуть встречу",
            r"Участники",
            r"^Демонстрация$",
            r"^Чат$",
        )
        for page in self._open_pages():
            compact = self._page_has_compact_call_bar(page)
            for pat in full_stage_only:
                if not self._page_has_visible_name(page, pat, allow_text=False):
                    continue
                url = ""
                try:
                    url = page.url or ""
                except Exception:
                    url = ""
                # The compact hangup is often labelled «Выйти из встречи».
                # The mini-bar can stay in the sidebar after the stage expands;
                # accept only labels that live on the full toolbar, not hangup.
                stage_toolbar = (
                    r"Записать на компьютер",
                    r"Остановить запись на компьютер",
                    r"Остановить запись",
                    r"Record to computer",
                    r"Участники",
                    r"^Демонстрация$",
                    r"^Чат$",
                )
                if compact and pat not in stage_toolbar:
                    continue
                if "/j/" not in url and not JOIN_RE.search(url or ""):
                    if pat not in strong:
                        continue
                self.page = page
                try:
                    page.bring_to_front()
                except Exception:
                    pass
                self._nav_log(f"in_call_ui via {pat} url={url}")
                return True
        return False

    def _media_is_off(self, off_labels: list[str], on_labels: list[str]) -> str:
        for pat in off_labels:
            if self._has_visible_name(pat):
                return "off"
        for pat in on_labels:
            if self._has_visible_name(pat):
                return "on"
        return "unknown"

    def ensure_mic_and_camera_off(self) -> dict[str, str]:
        """Mute microphone and disable camera in the lobby or in-call toolbar."""
        result = {"microphone": "unknown", "camera": "unknown"}
        if self.page is None or self.page.is_closed():
            return result
        pairs = (
            ("microphone", MIC_ON_LABELS, MIC_OFF_LABELS, ["микрофон", "microphone"]),
            ("camera", CAMERA_ON_LABELS, CAMERA_OFF_LABELS, ["камер", "camera"]),
        )
        for kind, on_labels, off_labels, aria_keys in pairs:
            state = self._media_is_off(off_labels, on_labels)
            if state == "on":
                self.click_label(on_labels, timeout_ms=800)
                time.sleep(0.2)
                state = self._media_is_off(off_labels, on_labels)
            if state != "off":
                # Icon-only toggles: aria-pressed=true means the device is enabled.
                found = False
                for root in self._locator_roots():
                    if found:
                        break
                    for key in aria_keys:
                        try:
                            loc = root.locator(
                                f"button[aria-pressed='true'][aria-label*='{key}' i], "
                                f"[role='button'][aria-pressed='true'][aria-label*='{key}' i]"
                            ).first
                            if loc.count() > 0 and loc.is_visible():
                                loc.click(timeout=800)
                                time.sleep(0.2)
                                state = self._media_is_off(off_labels, on_labels)
                                if state == "unknown":
                                    state = "off"
                                found = True
                                break
                        except Exception:
                            continue
            # No "turn off" control visible — device is not transmitting.
            if state == "unknown":
                state = "off"
            result[kind] = state
        self._nav_log(f"media: mic={result['microphone']} camera={result['camera']}")
        return result

    def _join_dialog_visible(self) -> bool:
        page = self.page
        if page is None or page.is_closed():
            return False
        try:
            loc = page.get_by_text(re.compile(r"Номер звонка или ссылка", re.I)).first
            return loc.count() > 0 and loc.is_visible()
        except Exception:
            return False

    def _dismiss_join_code_dialog(self) -> None:
        """Close the 'join by code' modal if we are already in a live call."""
        if not self._join_dialog_visible():
            return
        page = self.page
        try:
            page.keyboard.press("Escape")
            time.sleep(0.2)
        except Exception:
            pass
        if not self._join_dialog_visible():
            self._nav_log("dismissed join-code dialog with Escape")
            return
        for factory in (
            lambda: page.get_by_role("button", name=re.compile(r"^Закрыть$", re.I)),
            lambda: page.locator("[role='dialog'] button[aria-label*='Закрыть' i]"),
            lambda: page.locator("[role='dialog'] button").first,
        ):
            try:
                loc = factory()
                node = loc.first if hasattr(loc, "first") else loc
                if node.count() > 0 and node.is_visible():
                    # Do not click the green «Подключиться» in this dialog.
                    try:
                        label = (node.inner_text(timeout=400) or "") + " " + (node.get_attribute("aria-label") or "")
                    except Exception:
                        label = ""
                    if re.search(r"Подключ", label, re.I):
                        continue
                    node.click(timeout=800)
                    self._nav_log("dismissed join-code dialog")
                    time.sleep(0.2)
                    break
            except Exception:
                continue

    def _click_compact_call_widget(self) -> bool:
        """Click the dark mini-call bar (title / timer), never the red hangup or mic."""
        page = self.page
        if page is None or page.is_closed():
            return False
        candidates = []
        for factory in (
            lambda: page.locator("div,button,a,section").filter(has_text=re.compile(r"Групповой звонок", re.I)).filter(has_text=re.compile(r"участник", re.I)),
            lambda: page.get_by_text(re.compile(r"Групповой звонок", re.I)),
            lambda: page.get_by_text(re.compile(r"\d+\s+участник", re.I)),
            lambda: page.get_by_text(re.compile(r"\d{1,2}:\d{2}")),
        ):
            try:
                loc = factory()
                count = min(loc.count(), 6)
            except Exception:
                continue
            for i in range(count):
                candidates.append(loc.nth(i))
        for node in candidates:
            try:
                if not node.is_visible():
                    continue
                caption = ""
                try:
                    caption = (node.inner_text(timeout=400) or "") + " " + (node.get_attribute("aria-label") or "")
                except Exception:
                    caption = ""
                if re.search(r"Завершить|Покинуть|Hang up", caption, re.I):
                    continue
                if _looks_like_screen_share(caption):
                    continue
                box = node.bounding_box()
                if box and box.get("width", 0) > 80:
                    # Hangup is on the right edge of the dark bar — click left-center.
                    node.click(timeout=1500, position={"x": min(110, max(24, box["width"] * 0.35)), "y": max(8, box["height"] / 2)})
                else:
                    node.click(timeout=1500)
                self._nav_log("clicked compact call widget to expand")
                return True
            except Exception:
                continue
        return False

    def _continue_in_browser(self) -> bool:
        """Dismiss the 'open in app' interstitial so the lobby «Подключиться» can appear."""
        page = self.page
        if page is None or page.is_closed():
            return False
        labels = [
            r"Продолжить в браузере",
            r"Продолжить в браузере\.",
            r"Continue in browser",
            r"Open in browser",
            r"Открыть в браузере",
        ]
        try:
            roots = list(page.frames)
        except Exception:
            roots = [page]
        clicked = self.click_label(labels, timeout_ms=1800, roots=roots)
        if clicked:
            self._nav_log(f"clicked continue in browser: {clicked}")
            time.sleep(0.8)
            return True
        return False

    def click_lobby_join(self) -> bool:

        """Click the green «Подключиться» on the current /j/ lobby only, not the home card."""
        page = self.page
        if page is None or page.is_closed():
            return False
        try:
            page.bring_to_front()
        except Exception:
            pass
        self._continue_in_browser()
        # The lobby button's accessible name may include extra words, so do not
        # require a strict ^...$ match via click_label. Never click «Подключиться к звонку».
        skip = re.compile(r"к звонку|демонстрац|показать экран|share screen", re.I)
        want = re.compile(r"^\s*(Подключиться|Присоединиться|Join|Войти на встречу)\s*$", re.I)
        deadline = time.time() + 5.0
        last_seen: list[str] = []
        while time.time() < deadline:
            try:
                roots = list(page.frames)
            except Exception:
                roots = [page]
            for root in roots:
                locators = []
                for sel in (
                    "button",
                    "[role='button']",
                    "a",
                    "[type='button']",
                ):
                    try:
                        locators.append(root.locator(sel))
                    except Exception:
                        continue
                try:
                    locators.append(root.get_by_role("button"))
                except Exception:
                    pass
                for loc in locators:
                    try:
                        total = min(loc.count(), 20)
                    except Exception:
                        continue
                    for i in range(total):
                        node = loc.nth(i)
                        try:
                            if not node.is_visible():
                                continue
                            caption = self._control_caption(node)
                            last_seen.append(caption)
                            if not want.search((caption or "").strip()) and not want.search((node.inner_text(timeout=400) or "").strip()):
                                continue
                            if skip.search(caption or ""):
                                continue
                            if _looks_like_screen_share(caption):
                                continue
                            try:
                                node.click(timeout=1500)
                            except Exception:
                                node.click(timeout=1500, force=True)
                            self._nav_log(f"clicked lobby join: {caption or 'Подключиться'}")
                            return True
                        except Exception:
                            continue
            # JS fallback on the main document and frames.
            try:
                clicked = page.evaluate(
                    """() => {
                        const want = /^\\s*(Подключиться|Присоединиться|Join|Войти на встречу)\\s*$/i;
                        const skip = /к звонку|демонстрац|показать экран|share screen/i;
                        const nodes = Array.from(document.querySelectorAll('button, [role="button"], a, [type="button"]'));
                        const el = nodes.find((e) => {
                            const t = ((e.innerText || e.getAttribute('aria-label') || '') + '').trim();
                            return want.test(t) && !skip.test(t);
                        });
                        if (!el) return false;
                        el.click();
                        return true;
                    }"""
                )
                if clicked:
                    self._nav_log("clicked lobby join via JS")
                    return True
            except Exception:
                pass
            page.wait_for_timeout(200)
        unique = []
        for item in last_seen:
            if item and item not in unique:
                unique.append(item)
        self._nav_log("lobby join button not clicked; visible=" + ", ".join(unique[:12]))
        return False

    def _already_participating(self) -> bool:
        """True if this Chrome profile is already in a live call (do not join again)."""
        if self._in_call_ui():
            return True
        for page in self._open_pages():
            if self._page_has_compact_call_bar(page):
                return True
        return False

    def _close_duplicate_join_tabs(self) -> list[str]:
        """Close extra /j/ lobby tabs so the bot cannot join the same call twice."""
        closed: list[str] = []
        if self.context is None:
            return closed
        if not self._already_participating():
            return closed
        keep = self.page
        for page in list(self._open_pages()):
            if keep is not None and page is keep:
                continue
            try:
                url = page.url or ""
            except Exception:
                url = ""
            if not (JOIN_RE.search(url) or "/j/" in url):
                continue
            # A lobby tab with «Подключиться» would add a second bot participant.
            is_lobby = False
            try:
                if self._page_has_visible_name(page, r"^Подключиться$", allow_text=True) or self._page_has_visible_name(
                    page, r"Продолжить в браузере", allow_text=True
                ):
                    is_lobby = True
            except Exception:
                is_lobby = True
            if is_lobby or self._page_has_compact_call_bar(keep) if keep is not None else is_lobby:
                try:
                    page.close()
                    closed.append(url)
                    self._nav_log(f"closed duplicate join tab {url}")
                except Exception as exc:  # noqa: BLE001
                    self._nav_log(f"failed to close duplicate join tab {url}: {exc}")
        return closed

    def _participant_count_hint(self) -> str | None:
        page = self.page
        if page is None or page.is_closed():
            return None
        try:
            body = page.inner_text("body", timeout=1500) or ""
        except Exception:
            body = ""
        m = re.search(r"(\d+)\s+участник\w*", body, re.I)
        return m.group(0) if m else None

    def _open_join_url_stage(self) -> bool:
        """Deprecated: never open a second /j/ tab — that double-joins the same bot.

        Expand the call UI in the existing tab instead.
        """
        if self._already_participating():
            self._nav_log("already in the created call; will not open a second /j/ tab")
            self._close_duplicate_join_tabs()
            if self._has_compact_call_bar():
                self._expand_compact_call()
            return self._in_call_ui()
        # First join only when we are not already a participant (e.g. OAuth link
        # opened in this same tab). Never create a new page.
        return False

    def _click_return_to_call_tab(self) -> bool:
        """Click the messenger header tab «На встрече», never its close ×."""
        page = self.page
        if page is None or page.is_closed():
            return False
        factories = (
            lambda: page.get_by_role("button", name=re.compile(r"^На встрече$", re.I)),
            lambda: page.get_by_role("tab", name=re.compile(r"^На встрече$", re.I)),
            lambda: page.get_by_text(re.compile(r"^На встрече$", re.I)),
            lambda: page.locator("[aria-label='На встрече'], [title='На встрече']"),
        )
        for factory in factories:
            try:
                loc = factory()
                count = min(loc.count(), 6)
            except Exception:
                continue
            for i in range(count):
                try:
                    node = loc.nth(i)
                    if not node.is_visible():
                        continue
                    caption = ""
                    try:
                        caption = (node.inner_text(timeout=400) or "") + " " + (node.get_attribute("aria-label") or "")
                    except Exception:
                        caption = ""
                    if re.search(r"^[×✕]$|Закрыть|Close", caption.strip(), re.I) and "На встрече" not in caption:
                        continue
                    box = node.bounding_box()
                    if not box:
                        continue
                    # Header chip sits in the top bar next to «Все».
                    # The status dropdown also has an item «На встрече» lower down
                    # — clicking that opens «Создать статус», not the call stage.
                    if box.get("y", 999) > 90:
                        continue
                    if box.get("width", 0) > 40:
                        # The tab has a close × on the right — click the title.
                        node.click(
                            timeout=1500,
                            position={"x": min(36, max(12, box["width"] * 0.3)), "y": max(6, box["height"] / 2)},
                        )
                    else:
                        node.click(timeout=1500)
                    self._nav_log("clicked На встрече header tab")
                    return True
                except Exception:
                    continue
        return False

    def _expand_compact_call(self) -> bool:
        """Expand the compact 'Групповой звонок' bar into the full meeting UI.

        Click once only — the mini-bar toggles the stage open/closed.
        Never open a second /j/ tab.
        """
        self._dismiss_join_code_dialog()
        for page in self._open_pages():
            if self._page_has_compact_call_bar(page):
                self.page = page
                try:
                    page.bring_to_front()
                except Exception:
                    pass
                break
        page = self.page
        if page is None or page.is_closed():
            return False
        if self._in_call_ui():
            self._nav_log("compact call already expanded")
            return True
        # Close a leftover status dropdown first — it covers the mini-bar
        # and also contains a «На встрече» item we must not click.
        self._dismiss_status_menu()
        # Header tab «На встрече» opens the meeting in the main pane.
        self._click_return_to_call_tab()
        time.sleep(1.0)
        self._dismiss_status_menu()
        if self._in_call_ui():
            self._nav_log("expanded via На встрече tab")
            return True
        if not self._click_compact_call_widget():
            self._nav_log("could not click compact call widget to expand")
        else:
            time.sleep(1.8)
        self._dismiss_status_menu()
        ok = self._in_call_ui()
        self._nav_log("expanded compact call" if ok else "expanded compact call but full stage not confirmed")
        return ok

    def _meeting_locator_roots(self):
        """Iframes/pages of the live meeting tab only — not the messenger home."""
        roots = []
        seen: set[int] = set()
        pages = []
        current = self.page
        if current is not None and not getattr(current, "is_closed", lambda: False)():
            try:
                if not current.is_closed():
                    pages.append(current)
            except Exception:
                pass
        for page in self._open_pages():
            if page is current:
                continue
            try:
                url = page.url or ""
            except Exception:
                url = ""
            if JOIN_RE.search(url) or "/j/" in url:
                pages.append(page)
        for page in pages:
            try:
                for frame in page.frames:
                    ident = id(frame)
                    if ident in seen:
                        continue
                    seen.add(ident)
                    roots.append(frame)
            except Exception:
                if id(page) not in seen:
                    seen.add(id(page))
                    roots.append(page)
        return roots or self._locator_roots()

    def click_more_menu(self) -> bool:
        """Open the in-call ⋯ / «Ещё» menu without matching the «А что ещё?» tooltip."""
        for root in self._meeting_locator_roots():
            factories = [
                lambda r=root: r.get_by_role("button", name=re.compile(r"^(Ещё|Еще|More)$", re.I)),
                lambda r=root: r.locator("[aria-label='Ещё'], [aria-label='Еще'], [aria-label='More']"),
                lambda r=root: r.get_by_role("button", name=re.compile(r"^(⋯|…|\.\.\.)$")),
                lambda r=root: r.locator("button:has-text('⋯'), button:has-text('…')"),
                lambda r=root: r.locator("[data-testid*='more' i], [class*='MoreButton']"),
            ]
            for factory in factories:
                try:
                    loc = factory().first
                    if loc.count() == 0 or not loc.is_visible():
                        continue
                    loc.click(timeout=1500)
                    return True
                except Exception:
                    continue
        return bool(self.click_label(MORE_LABELS, timeout_ms=800))

    def enter_active_call(self, timeout_sec: float = 18.0) -> dict:
        """Bring Chrome into the live call stage (toolbar), not the messenger home.

        Microphone and camera are turned off before joining and again once in the call.
        """
        self.ensure_browser()
        assert self.page is not None
        self._dismiss_popovers()
        self._switch_to_meeting_page()
        media = self.ensure_mic_and_camera_off()
        if self._in_call_ui():
            media = self.ensure_mic_and_camera_off()
            self._nav_log("enter_active_call already in full stage")
            return {"ok": True, "url": self.page.url, "via": "already_in_call", "media": media}

        def _finish(ok: bool, via: str) -> dict:
            media_state = self.ensure_mic_and_camera_off()
            payload = {
                "ok": ok,
                "url": self.page.url if self.page else None,
                "via": via,
                "media": media_state,
                "pages": self._page_urls(),
            }
            if not ok:
                payload["visible_controls"] = self._visible_button_texts()
            return payload

        expanded = False
        if self._has_compact_call_bar() or self._already_participating():
            # Already in the call (mini bar or stage). Mute, expand in THIS tab.
            # Never open a second /j/ tab — that joins the same bot twice.
            media = self.ensure_mic_and_camera_off()
            self._close_duplicate_join_tabs()
            expanded = self._expand_compact_call()
            if self._in_call_ui():
                return _finish(True, "expanded_compact")

        if not self._already_participating():
            for page in self._open_pages():
                self.page = page
                self._dismiss_popovers()
                self.ensure_mic_and_camera_off()
                if self._expand_compact_call():
                    self._nav_log("clicked compact call bar")
                    time.sleep(0.7)
                    self.ensure_mic_and_camera_off()
                    if self._in_call_ui():
                        return _finish(True, "expanded_compact")

        if not self._already_participating():
            self._dismiss_popovers()
        self._dismiss_join_code_dialog()
        self.ensure_mic_and_camera_off()
        # First-time join only: a /j/ lobby and we are not already in the call.
        url = (self.page.url or "") if self.page else ""
        if ("/j/" in url) and not self._already_participating() and not self._has_compact_call_bar():
            self.ensure_mic_and_camera_off()
            self.click_lobby_join()
            time.sleep(1.0)
            self.ensure_mic_and_camera_off()

        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            self.ensure_mic_and_camera_off()
            if self._in_call_ui():
                self._close_duplicate_join_tabs()
                return _finish(True, "wait")
            if (self._has_compact_call_bar() or self._already_participating()) and not expanded:
                self._close_duplicate_join_tabs()
                expanded = self._expand_compact_call()
            url = (self.page.url or "") if self.page else ""
            if (
                "/j/" in url
                and not self._already_participating()
                and not self._has_compact_call_bar()
                and not self._join_dialog_visible()
            ):
                self.ensure_mic_and_camera_off()
                self.click_lobby_join()
            else:
                self._dismiss_join_code_dialog()
            time.sleep(0.4)
        # Stay in this single session (never open a second /j/ tab), but do not
        # pretend the full toolbar is open if expand failed — recording needs it.
        if self._already_participating():
            self._close_duplicate_join_tabs()
            if self._in_call_ui():
                self._nav_log("enter_active_call staying in the single existing call session")
                return _finish(True, "already_participating")
            self._nav_log("enter_active_call in the call but full stage did not open")
            return _finish(False, "compact_only")
        return _finish(False, "timeout")

    def extract_join_url(self) -> str | None:
        for page in ([self.page] if self.page is not None else []) + self._open_pages():
            try:
                if page is None or page.is_closed():
                    continue
                m = JOIN_RE.search(page.url or "")
            except Exception:
                continue
            if m:
                if page is not self.page:
                    self.page = page
                return m.group(0)
        page = self.page
        if page is None or page.is_closed():
            return None
        try:
            for href in page.eval_on_selector_all(
                "a[href*='/j/'], input, textarea",
                """els => els.map(e => e.href || e.value || e.getAttribute('href') || '')""",
            ):
                m = JOIN_RE.search(href or "")
                if m:
                    return m.group(0)
        except Exception:
            pass
        try:
            html = page.content()
        except Exception:
            html = ""
        m = JOIN_RE.search(html)
        return m.group(0) if m else None

    def cookies_logged_in(self) -> bool:
        if self.context is None:
            return False
        try:
            names = {c.get("name") for c in self.context.cookies()}
        except Exception:
            return False
        return bool(names & {"Session_id", "sessionid2", "yandex_login", "Session_id2"})

    def is_logged_in(self) -> tuple[bool, str]:
        page = self.page
        url = page.url if page and not page.is_closed() else ""
        if any(s in (url or "") for s in ("passport.yandex", "id.yandex.ru", "passport.yandex.ru")):
            return False, "Открыта страница авторизации Яндекса."
        if self.extract_join_url():
            return True, "Открыта страница встречи."
        if page is not None:
            for label in CREATE_LABELS:
                try:
                    if page.get_by_role("button", name=re.compile(label, re.I)).count() > 0:
                        return True, "На странице есть кнопка создания встречи."
                except Exception:
                    pass
        if self.cookies_logged_in():
            return True, "В профиле Chrome есть сессионные cookie Яндекса."
        if page is not None:
            try:
                if page.get_by_role("button", name=re.compile(r"Войти", re.I)).count() > 0:
                    return False, "Видна кнопка «Войти» — в этот профиль ещё не вошли."
            except Exception:
                pass
        return False, "Признаки входа в Яндекс не найдены."

    def _nav_log(self, message: str) -> None:
        try:
            _ensure_dirs()
            path = DEBUG_DIR / "nav.log"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(f"{_now_stamp()} {message}\n")
        except Exception:
            pass

    def _dismiss_blocking_dialogs(self) -> None:
        page = self.page
        if page is None or page.is_closed():
            return
        selectors = [
            "[aria-label='Закрыть']",
            "[aria-label='Close']",
            "button[aria-label*='Закрыть']",
            "button[class*='close' i]",
            "[data-testid*='close' i]",
        ]
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0 and loc.is_visible():
                    loc.click(timeout=800)
                    page.wait_for_timeout(200)
                    return
            except Exception:
                continue
        try:
            loc = page.get_by_role("button", name=re.compile(r"^(×|✕|Закрыть)$", re.I)).first
            if loc.count() > 0 and loc.is_visible():
                loc.click(timeout=800)
        except Exception:
            pass

    def _url_ok_for_auth(self, url: str | None) -> bool:
        u = url or ""
        return self._is_telemost_url(u) or "passport.yandex" in u or "id.yandex.ru" in u

    def _is_360_interstitial(self, url: str | None) -> bool:
        u = (url or "").lower()
        if self._is_telemost_url(u):
            return False
        return any(
            h in u
            for h in (
                "docs.360.yandex.ru",
                "disk.360.yandex.ru",
                "disk.yandex.ru",
                "360.yandex.ru/docs",
                "360.yandex.ru/disk",
            )
        )

    def _click_telemost_app_link(self) -> bool:
        page = self.page
        if page is None or page.is_closed():
            return False
        selectors = [
            "a[href*='telemost']",
            "[href*='telemost.yandex']",
            "[aria-label*='Телемост']",
            "[title*='Телемост']",
            "[aria-label*='Telemost']",
            "[title*='Telemost']",
        ]
        for sel in selectors:
            try:
                loc = page.locator(sel).first
                if loc.count() > 0 and loc.is_visible():
                    loc.click(timeout=1500)
                    page.wait_for_timeout(600)
                    self._nav_log(f"clicked app link {sel}, url={page.url}")
                    return self._is_telemost_url(page.url)
            except Exception as exc:  # noqa: BLE001
                self._nav_log(f"app link {sel} failed: {exc}")
        return False

    def _settle_on_telemost(self, timeout_sec: float = 8.0) -> str:
        """Stay on Telemost even if Yandex 360 hijacks the tab with a Disk/Docs interstitial."""
        page = self.page
        assert page is not None
        deadline = time.time() + timeout_sec
        attempt = 0
        while time.time() < deadline:
            url = page.url or ""
            if self._url_ok_for_auth(url) and not self._is_360_interstitial(url):
                page.wait_for_timeout(400)
                url2 = page.url or ""
                if self._url_ok_for_auth(url2) and not self._is_360_interstitial(url2):
                    return url2
                url = url2
            self._nav_log(f"settle hijack url={url} attempt={attempt}")
            try:
                page.keyboard.press("Escape")
            except Exception:
                pass
            self._dismiss_blocking_dialogs()
            page.wait_for_timeout(250)
            url = page.url or ""
            if self._is_telemost_url(url):
                attempt += 1
                continue
            if self._click_telemost_app_link():
                attempt += 1
                continue
            try:
                target = TELEMOST_URL if attempt % 2 == 0 else "https://telemost.360.yandex.ru/"
                self._nav_log(f"settle re-goto {target}")
                page.goto(target, wait_until="domcontentloaded", timeout=20000)
            except Exception as exc:  # noqa: BLE001
                self._nav_log(f"settle re-goto failed: {exc}")
            attempt += 1
        return page.url or ""

    def open_telemost_home(self) -> None:
        self.ensure_browser()
        assert self.page is not None
        assert self.context is not None
        # Persistent Chrome may restore Яндекс Документы / Disk-quota modal,
        # which can swallow navigation on that tab. Prefer a Telemost tab or a fresh one.
        chosen = None
        for candidate in list(self.context.pages):
            try:
                if not candidate.is_closed() and self._is_telemost_url(candidate.url):
                    chosen = candidate
                    break
            except Exception:
                continue
        if chosen is None:
            try:
                chosen = self.context.new_page()
            except Exception as exc:  # noqa: BLE001
                self._nav_log(f"new_page failed: {exc}")
                chosen = self.page
        self.page = chosen
        last_error: BaseException | None = None
        for attempt in range(3):
            try:
                if not self._url_ok_for_auth(self.page.url) or attempt > 0:
                    self._nav_log(f"goto {TELEMOST_URL} from {self.page.url} attempt={attempt}")
                    self.page.goto(TELEMOST_URL, wait_until="domcontentloaded", timeout=45000)
                url = self._settle_on_telemost(timeout_sec=8.0)
                self._nav_log(f"after settle url={url}")
                if self._url_ok_for_auth(url):
                    break
                if attempt < 2:
                    try:
                        self.page = self.context.new_page()
                    except Exception:
                        pass
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self._nav_log(f"goto exception: {exc!r}")
                try:
                    self.page = self.context.new_page()
                except Exception:
                    pass
        if not self._url_ok_for_auth(self.page.url or ""):
            note = f" last_error={last_error}" if last_error else ""
            self._nav_log(f"FAILED open_telemost_home url={self.page.url}{note}")
        self.click_label([r"Понятно", r"Хорошо", r"Принять", r"Согласен", r"OK", r"Ок"], timeout_ms=800)

    def auth_status(self, open_if_needed: bool = True) -> dict[str, Any]:
        self.ensure_browser()
        self.open_telemost_home()
        logged, reason = self.is_logged_in()
        shot = None
        if not logged and open_if_needed:
            try:
                self.page.bring_to_front()
            except Exception:
                pass
            shot = self.screenshot("auth_login_needed")
            return {
                "logged_in": False,
                "message": (
                    "Вы не вошли в Яндекс в профиле Chrome лаборатории. "
                    "В открывшемся окне нажмите «Войти» и авторизуйтесь, затем вызовите "
                    "telemost_auth_status или create_meeting ещё раз."
                ),
                "reason": reason,
                "url": self.page.url if self.page else None,
                "debug_screenshot": shot,
            }
        if not logged:
            shot = self.screenshot("auth_not_logged_in")
        return {
            "logged_in": logged,
            "message": "Вход в Яндекс выполнен." if logged else "Вход в Яндекс не выполнен.",
            "reason": reason,
            "url": self.page.url if self.page else None,
            "debug_screenshot": shot,
        }

    def create_via_oauth(self, token: str, title: str) -> dict[str, Any] | None:
        payload = json.dumps({"waiting_room_level": "PUBLIC"}).encode("utf-8")
        req = urllib.request.Request(
            "https://cloud-api.yandex.net/v1/telemost-api/conferences",
            data=payload,
            headers={
                "Authorization": f"OAuth {token}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            return {"oauth_error": f"HTTP {exc.code}: {body}"}
        except Exception as exc:  # noqa: BLE001
            return {"oauth_error": str(exc)}
        join = data.get("join_url")
        if not join:
            return {"oauth_error": f"Нет join_url в ответе API: {data}"}
        self.ensure_browser()
        assert self.page is not None
        self.page.goto(join, wait_until="domcontentloaded", timeout=45000)
        self.page.wait_for_timeout(1000)
        self.click_label(JOIN_LOBBY_LABELS, timeout_ms=2500)
        self.join_url = self.extract_join_url() or join
        return {
            "join_url": self.join_url,
            "id": data.get("id"),
            "source": "oauth_api",
            "title": title,
        }

    def _finalize_created_meeting(
        self,
        join: str,
        title: str,
        *,
        source: str,
        auto_record: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Mute devices, enter the call, and start Telemost call recording (no screen share)."""
        self.join_url = join
        time.sleep(0.6)
        self._switch_to_meeting_page()
        entered = self.enter_active_call(timeout_sec=18.0)
        media = entered.get("media") or self.ensure_mic_and_camera_off()
        if not isinstance(media, dict):
            media = {"microphone": "unknown", "camera": "unknown"}
        self._close_duplicate_join_tabs()
        result: dict[str, Any] = {
            "join_url": join,
            "status": "ok",
            "source": source,
            "title": title,
            "in_call": bool(entered.get("ok")),
            "call_url": entered.get("url"),
            "microphone": media.get("microphone"),
            "camera": media.get("camera"),
            "recording_started": False,
            "pages": self._page_urls(),
            "join_tabs": [u for u in self._page_urls() if "/j/" in (u or "")],
            "participants": self._participant_count_hint(),
            **(extra or {}),
        }
        if auto_record:
            rec = self.start_recording()
            started = rec.get("status") == "ok" or bool(rec.get("already_recording"))
            result["recording_started"] = bool(started)
            result["recording"] = {
                k: rec.get(k)
                for k in ("status", "message", "already_recording", "debug_screenshot")
                if k in rec
            }
            if started:
                result["recording_warning"] = "Внимание: встреча записывается."
                result["message"] = (
                    f"Встреча «{title}» создана. Внимание: встреча записывается. "
                    "Микрофон и камера выключены. Запись идёт средствами Телемоста "
                    "(меню «Ещё» → «Записать на компьютер») и фиксирует только сам звонок, "
                    "без демонстрации экрана. "
                    f"Ссылка для подключения: {join}"
                )
            else:
                result["recording_error"] = rec.get("message")
                result["recording_warning"] = (
                    "Автоматическая запись встречи не началась. "
                    + str(rec.get("message") or "")
                ).strip()
                result["message"] = (
                    f"Встреча «{title}» создана. Ссылка: {join} "
                    f"Микрофон: {result.get('microphone')}, камера: {result.get('camera')}. "
                    + result["recording_warning"]
                )
        else:
            result["message"] = (
                f"Встреча «{title}» создана. Ссылка: {join} "
                f"Микрофон: {result.get('microphone')}, камера: {result.get('camera')}."
            )
        if not entered.get("ok") and not result.get("recording_started"):
            result["message"] = (
                str(result.get("message") or "")
                + " Вход в звонок нужно подтвердить: откройте ссылку или нажмите «На встрече»."
            ).strip()
        return result

    def create_meeting(self, title: str, auto_record: bool = True) -> dict[str, Any]:
        previous: list[dict[str, Any]] = []
        if self._browser_session_alive():
            try:
                self._drain_downloads(1.5)
                busy = self._active_call_session()
            except Exception:  # noqa: BLE001
                busy = False
            if busy:
                url = self.join_url or self.extract_join_url() or ""
                where = f" {url}" if url else ""
                return {
                    "status": "error",
                    "code": "meeting_already_active",
                    "active_join_url": url,
                    "message": (
                        f"Сейчас уже идёт встреча{where}. "
                        "Чтобы создать новую, сначала завершите текущую («покинь встречу») — "
                        "её запись будет сохранена."
                    ),
                }
            previous = self._take_unreported()
        with self._download_lock:
            self.session_recordings = []
        self.recording = False
        result = self._create_meeting_impl(title, auto_record=auto_record)
        if previous and isinstance(result, dict):
            result["saved_recordings"] = previous
            names = ", ".join(str(item.get("filename")) for item in previous)
            links = " ".join(str(item.get("download_url")) for item in previous)
            result["message"] = (
                f"{result.get('message') or ''} Запись предыдущей встречи сохранена: {names}. Ссылка: {links}"
            ).strip()
        return result

    def _create_meeting_impl(self, title: str, auto_record: bool = True) -> dict[str, Any]:
        token = (os.getenv("YANDEX_TELEMOST_OAUTH_TOKEN") or "").strip()
        if token:
            oauth = self.create_via_oauth(token, title)
            if oauth and oauth.get("join_url") and not oauth.get("oauth_error"):
                extra = {k: v for k, v in oauth.items() if k not in {"join_url", "title", "source", "message"}}
                extra["oauth_error"] = None
                return self._finalize_created_meeting(
                    str(oauth["join_url"]),
                    title,
                    source=str(oauth.get("source") or "oauth_api"),
                    auto_record=auto_record,
                    extra=extra,
                )
            oauth_note = (oauth or {}).get("oauth_error")
        else:
            oauth_note = None

        self.ensure_browser()
        self.open_telemost_home()
        logged, reason = self.is_logged_in()
        if not logged:
            shot = self.screenshot("create_not_logged_in")
            return {
                "status": "error",
                "logged_in": False,
                "message": (
                    "Нельзя создать встречу: нет входа в Яндекс. "
                    "Войдите в открывшемся окне Chrome и повторите create_meeting."
                ),
                "reason": reason,
                "debug_screenshot": shot,
                "oauth_error": oauth_note,
            }
        self._settle_on_telemost(timeout_sec=6.0)
        self._dismiss_invite_link_popup()
        self._dismiss_status_menu()
        if self._has_compact_call_bar():
            self._hangup_compact_call()
            time.sleep(0.5)
            self._dismiss_invite_link_popup()
            self._dismiss_status_menu()
        if not self._is_telemost_url(self.page.url if self.page else ""):
            shot = self.screenshot("create_not_on_telemost")
            return {
                "status": "error",
                "logged_in": logged,
                "message": (
                    "Не удалось открыть https://telemost.yandex.ru — браузер остался на "
                    f"{self.page.url if self.page else 'неизвестной странице'}. "
                    "Войдите в Яндекс в окне Chrome на сервере и повторите создание встречи."
                ),
                "reason": reason,
                "debug_screenshot": shot,
                "visible_controls": self._visible_button_texts(),
                "oauth_error": oauth_note,
            }
        # New messenger-style home: wait for the «Новый звонок» card to render.
        try:
            self.page.get_by_text(re.compile(r"Новый звонок|Создать видеовстречу|New call", re.I)).first.wait_for(
                state="visible", timeout=6000
            )
        except Exception:
            self.page.wait_for_timeout(800)
        self._dismiss_status_menu()
        clicked = self.click_label(CREATE_LABELS, timeout_ms=5000)
        if not clicked:
            self._dismiss_status_menu()
            extra = self.click_label([r"Новый звонок", r"Начать звонок", r"New call"], timeout_ms=2500)
            clicked = extra
        if not clicked:
            # Green «+» in the messenger header.
            for factory in (
                lambda: self.page.get_by_role("button", name=re.compile(r"^\+$")),
                lambda: self.page.locator("[aria-label='+'], [aria-label*='Создать'], [title*='Новый звонок']"),
            ):
                try:
                    loc = factory().first
                    if loc.count() > 0 and loc.is_visible():
                        loc.click(timeout=1500)
                        clicked = "+"
                        break
                except Exception:
                    continue
        if not clicked:
            shot = self.screenshot("create_button_missing")
            return {
                "status": "error",
                "message": "Не нашёл кнопку «Создать видеовстречу» / «Создать встречу». См. скриншот.",
                "debug_screenshot": shot,
                "url": self.page.url if self.page else None,
                "visible_controls": self._visible_button_texts(),
                "oauth_error": oauth_note,
            }
        time.sleep(0.8)
        self._switch_to_meeting_page()
        deadline = time.time() + 35
        join = None
        while time.time() < deadline:
            self._switch_to_meeting_page()
            join = self.extract_join_url()
            if not join:
                # Look for a /j/ URL on any open tab, not only the current page.
                for page in self._open_pages():
                    try:
                        m = JOIN_RE.search(page.url or "")
                    except Exception:
                        continue
                    if m:
                        self.page = page
                        join = m.group(0)
                        break
            if join:
                break
            self._dismiss_invite_link_popup()
            # «Новый звонок» already put us in the meeting. Never open /j/ and
            # click «Подключиться» — that would add a second bot participant.
            if self._has_compact_call_bar():
                self._expand_compact_call()
            time.sleep(0.4)
        if not join:
            # Only copy a *meeting* link, never the home «Ссылка-приглашение в Телемост» card.
            if self._invite_link_popup_visible():
                self._dismiss_invite_link_popup()
            else:
                self.click_label([r"Скопировать ссылку на встречу"], timeout_ms=1200)
                time.sleep(0.4)
                join = self.extract_join_url()
                if not join:
                    try:
                        clip = self.page.evaluate("() => navigator.clipboard.readText()") if self.page else ""
                        m = JOIN_RE.search(clip or "")
                        if m:
                            join = m.group(0)
                    except Exception:
                        pass
        if not join:
            shot = self.screenshot("create_no_join_url")
            return {
                "status": "error",
                "message": "Встреча, похоже, создалась, но ссылка вида https://telemost.yandex.ru/j/... не появилась.",
                "debug_screenshot": shot,
                "url": self.page.url if self.page else None,
                "visible_controls": self._visible_button_texts(),
                "oauth_error": oauth_note,
            }
        return self._finalize_created_meeting(
            join,
            title,
            source="ui",
            auto_record=auto_record,
            extra={"oauth_error": oauth_note},
        )

    def _browser_session_alive(self) -> bool:
        """True if Chrome is already open in this worker. Never launches a window.

        If the user closed the Chrome window, reset the session state cleanly
        (keeping already captured recordings for reporting).
        """
        context = self.context
        if context is None:
            return False
        try:
            pages = [p for p in context.pages if not p.is_closed()]
        except Exception:
            pages = []
        if not pages:
            self._nav_log("Chrome window is closed; resetting browser state")
            try:
                context.close()
            except Exception:
                pass
            self.context = None
            self.page = None
            self.join_url = None
            self.recording = False
            return False
        if self.page is None or self.page.is_closed():
            self.page = pages[0]
        return True

    def _active_call_session(self) -> bool:
        """True if an already-open Chrome has a live Telemost call. Never launches Chrome."""
        if not self._browser_session_alive():
            return False
        try:
            if self._already_participating() or self._has_compact_call_bar() or self._in_call_ui():
                return True
            # «На встрече» is also a presence status that outlives the call:
            # only trust it on a /j/ meeting tab with a live hangup control.
            page = self.page
            if page is not None and not page.is_closed() and "/j/" in (page.url or ""):
                if self._page_has_visible_name(page, r"На встрече", allow_text=True) and self._page_has_live_hangup(page):
                    return True
        except Exception:
            return False
        return False

    def _recording_is_active_in_ui(self) -> bool:
        """Visible in-call recording indicator. No clicks, no Chrome launch."""
        if not self._browser_session_alive():
            return False
        try:
            if self._has_visible_name(r"Остановить запись на компьютер") or self._has_visible_name(
                r"Остановить запись"
            ):
                return True
        except Exception:
            return False
        return False

    def start_recording(self) -> dict[str, Any]:
        if not self._active_call_session():
            return {
                "status": "error",
                "code": "no_active_call",
                "message": "Активного звонка сейчас нет — сначала создайте встречу, чтобы начать запись.",
            }
        self._drain_downloads(1.0)
        if self._recording_is_active_in_ui():
            self.recording = True
            return {
                "status": "ok",
                "code": "already_recording",
                "already_recording": True,
                "message": "В текущем звонке запись уже идёт — повторно включать её не нужно.",
                "join_url": self.extract_join_url() or self.join_url,
            }
        # A stale flag (meeting ended / recording stopped inside Telemost) must
        # not block a real start in the current call.
        self.recording = False
        entered = self.enter_active_call(timeout_sec=18.0)
        media = entered.get("media") or self.ensure_mic_and_camera_off()
        if not entered.get("ok"):
            shot = self.screenshot("record_not_in_call")
            return {
                "status": "error",
                "message": (
                    "Для записи нужно сначала войти в активный звонок. "
                    "Сейчас открыт не интерфейс встречи (часто главная Телемоста с плашкой «На встрече»). "
                    "Нажмите «На встрече» или откройте ссылку встречи и подключитесь, затем повторите start_recording."
                ),
                "debug_screenshot": shot,
                "url": entered.get("url"),
                "pages": entered.get("pages"),
                "visible_controls": self._visible_button_texts(),
                "microphone": (media or {}).get("microphone"),
                "camera": (media or {}).get("camera"),
            }
        media = self.ensure_mic_and_camera_off()
        self._dismiss_invite_link_popup()
        self._dismiss_status_menu()
        if self._has_visible_name(r"Остановить запись на компьютер") or self._has_visible_name(r"Остановить запись"):
            self.recording = True
            with self._download_lock:
                self._downloads.clear()
            return {
                "status": "ok",
                "code": "already_recording",
                "message": (
                    "В текущем звонке запись уже идёт — повторно включать её не нужно."
                ),
                "join_url": self.extract_join_url() or self.join_url,
                "microphone": media.get("microphone") if isinstance(media, dict) else None,
                "camera": media.get("camera") if isinstance(media, dict) else None,
                "already_recording": True,
            }
        # Official path: bottom toolbar «⋯» / «Ещё» → «Записать на компьютер».
        self.click_more_menu()
        time.sleep(0.35)
        clicked = self.click_label([r"Записать на компьютер", r"Record to computer"], timeout_ms=2500)
        if not clicked:
            self.click_more_menu()
            time.sleep(0.3)
            clicked = self.click_label(RECORD_MENU_LABELS, timeout_ms=2500)
        if clicked:
            self.click_label(START_CONFIRM_LABELS, timeout_ms=1200)
        if not clicked:
            shot = self.screenshot("record_button_missing")
            return {
                "status": "error",
                "message": (
                    "Вошёл в звонок, но не нашёл пункт «Записать на компьютер» в меню «Ещё» (⋯). "
                    "Скриншот сохранён."
                ),
                "debug_screenshot": shot,
                "url": self.page.url if self.page else None,
                "pages": self._page_urls(),
                "visible_controls": self._visible_button_texts(),
            }
        self.recording = True
        with self._download_lock:
            self._downloads.clear()
        return {
            "status": "ok",
            "message": (
                "Локальная запись Телемоста запущена средствами сервиса "
                "(меню «Ещё» → «Записать на компьютер»): записывается только сам звонок, "
                "без демонстрации экрана. "
                "После короткого фрагмента речи вызовите stop_recording; "
                "готовый файл .webm будет сохранён и доступен для скачивания."
            ),
            "join_url": self.extract_join_url() or self.join_url,
            "microphone": media.get("microphone") if isinstance(media, dict) else None,
            "camera": media.get("camera") if isinstance(media, dict) else None,
        }

    def _wait_for_new_webm(self, before: set[str], timeout: float = 90.0) -> Path | None:
        deadline = time.time() + timeout
        last_seen: dict[str, tuple[int, float]] = {}
        while time.time() < deadline:
            with self._download_lock:
                for path in list(self._downloads):
                    if path.exists() and path.suffix.lower() == ".webm":
                        return path
            for path in list_webm_files():
                key = str(path.resolve())
                if path.name in before and path.parent.resolve() == USER_DOWNLOADS.resolve():
                    # only skip files that existed before, identified by name+mtime snapshot
                    pass
                if key in before:
                    continue
                if not path.exists():
                    continue
                size = path.stat().st_size
                prev = last_seen.get(key)
                now = time.time()
                if prev and prev[0] == size and size > 0 and now - prev[1] >= 1.5:
                    return path
                if not prev or prev[0] != size:
                    last_seen[key] = (size, now)
            time.sleep(0.4)
        return None

    def _snapshot_webm(self) -> set[str]:
        return {str(p.resolve()) for p in list_webm_files()}

    def import_to_recordings(self, path: Path) -> Path:
        _ensure_dirs()
        if path.parent.resolve() == RECORDINGS_DIR.resolve():
            return path
        dest = RECORDINGS_DIR / path.name
        if dest.exists():
            dest = RECORDINGS_DIR / f"{path.stem}_{_now_stamp()}{path.suffix}"
        try:
            shutil.copy2(path, dest)
            return dest
        except Exception:
            return path

    def _recording_result(self, info: dict[str, Any], note: str = "") -> dict[str, Any]:
        result: dict[str, Any] = {
            key: info.get(key)
            for key in ("filename", "path", "size_bytes", "duration_sec", "download_url", "modified")
            if info.get(key) is not None
        }
        result["status"] = "ok"
        result["recording_saved"] = True
        saved = (
            f"Запись сохранена: {info.get('filename')} "
            f"({info.get('size_bytes')} байт, {info.get('duration_sec')} с). "
            f"Ссылка: {info.get('download_url')}"
        )
        result["message"] = f"{note} {saved}".strip()
        return result

    def stop_recording(self) -> dict[str, Any]:
        alive = self._browser_session_alive()
        if alive:
            self._drain_downloads(1.5)
        captured = self._take_unreported()
        if not alive:
            self.recording = False
            if captured:
                return self._recording_result(captured[-1], "Окно Chrome уже закрыто, но запись успела сохраниться.")
            return {
                "status": "error",
                "code": "no_active_call",
                "message": "Активного звонка сейчас нет — останавливать нечего.",
            }
        try:
            active_call = self._active_call_session()
            ui_recording = bool(active_call and self._recording_is_active_in_ui())
        except Exception:  # noqa: BLE001
            active_call, ui_recording = False, False
        if captured and not ui_recording:
            self.recording = False
            return self._recording_result(captured[-1], "Запись уже остановлена в Телемосте и сохранена.")
        if not active_call:
            if self.recording:
                # Meeting ended outside MCP: give Telemost a moment to hand over the file.
                with self._download_lock:
                    since = len(self.session_recordings)
                self._drain_downloads(8.0, want_new_since=since)
                late = self._take_unreported()
                self.recording = False
                if late:
                    return self._recording_result(late[-1], "Звонок уже завершён, запись сохранена.")
                return {
                    "status": "error",
                    "code": "call_ended_no_file",
                    "message": "Звонок уже завершён, а файл записи от Телемоста не поступил — сохранять нечего.",
                }
            return {
                "status": "error",
                "code": "no_active_call",
                "message": "Активного звонка сейчас нет — останавливать нечего.",
            }
        if not ui_recording and not self.recording:
            return {
                "status": "error",
                "code": "recording_not_active",
                "message": "В текущем звонке запись сейчас не включена — останавливать нечего.",
            }
        try:
            return self._stop_recording_via_ui()
        except Exception as exc:  # noqa: BLE001
            self._nav_log(f"stop_recording failed: {exc}")
            late = self._take_unreported()
            if late:
                self.recording = False
                return self._recording_result(late[-1])
            if not self._browser_session_alive():
                return {
                    "status": "error",
                    "code": "no_active_call",
                    "message": "Окно Chrome закрылось во время остановки записи — файл не получен.",
                }
            return {"status": "error", "message": f"Не удалось остановить запись: {exc}"}

    def _stop_recording_via_ui(self) -> dict[str, Any]:
        with self._download_lock:
            before_count = len(self.session_recordings)
        before_files = self._snapshot_webm()
        self.enter_active_call(timeout_sec=10.0)
        self._dismiss_invite_link_popup()
        self._dismiss_status_menu()
        stopped = self.click_label(STOP_LABELS, timeout_ms=2000)
        if not stopped:
            # Official path: hover the «Запись» toolbar button, then «Остановить».
            try:
                rec = self.page.get_by_role("button", name=re.compile(r"^Запись$", re.I)).first
                if rec.count() > 0 and rec.is_visible():
                    rec.hover(timeout=1500)
                    time.sleep(0.35)
                    stopped = self.click_label(STOP_LABELS, timeout_ms=2000)
            except Exception:
                pass
        if not stopped:
            self.click_more_menu()
            time.sleep(0.25)
            stopped = self.click_label(STOP_LABELS + [r"Остановить запись", r"Stop recording"], timeout_ms=2500)
        if not stopped:
            # Maybe Telemost already finished the recording on its own.
            self._drain_downloads(5.0, want_new_since=before_count)
            late = self._take_unreported()
            if late:
                self.recording = False
                return self._recording_result(late[-1], "Запись уже была остановлена в Телемосте и сохранена.")
            if not self._recording_is_active_in_ui():
                self.recording = False
                return {
                    "status": "error",
                    "code": "recording_not_active",
                    "message": "В текущем звонке запись сейчас не включена — останавливать нечего.",
                }
            shot = self.screenshot("stop_button_missing")
            return {
                "status": "error",
                "message": "Запись идёт, но нажать «Остановить запись» не удалось. Скриншот сохранён.",
                "debug_screenshot": shot,
                "url": self.page.url if self.page else None,
                "visible_controls": self._visible_button_texts(),
            }
        # Telemost may show a save / ready dialog
        self.click_label([r"Сохранить", r"Скачать", r"Готово", r"Save", r"Download"], timeout_ms=2000)
        self._drain_downloads(60.0, want_new_since=before_count)
        new = self._take_unreported()
        self.recording = False
        if new:
            return self._recording_result(new[-1])
        # Last resort: Chrome saved into the user's Downloads folder.
        for candidate in list_webm_files():
            if str(candidate.resolve()) in before_files:
                continue
            dest = self.import_to_recordings(candidate)
            info = describe_recording(dest)
            with self._download_lock:
                self.session_recordings.append(info)
            return self._recording_result(info)
        shot = self.screenshot("stop_no_file")
        return {
            "status": "error",
            "message": "Запись остановлена, но файл .webm от Телемоста не поступил за 60 секунд.",
            "debug_screenshot": shot,
        }

    def _is_meeting_tab_url(self, url: str | None) -> bool:
        u = url or ""
        return bool(JOIN_RE.search(u) or "/j/" in u.lower())

    def _close_meeting_tabs(self) -> dict[str, Any]:
        """Close /j/ and extra call tabs; keep one Telemost home tab for the persistent profile."""
        closed_urls: list[str] = []
        if self.context is None:
            return {"closed_tabs": 0, "closed_urls": [], "kept_url": None, "pages": []}

        def _url(page) -> str:
            try:
                return page.url or ""
            except Exception:
                return ""

        # Open/keep a home tab FIRST so the persistent context never loses its last page.
        home = None
        for page in self._open_pages():
            url = _url(page)
            if url and not self._is_meeting_tab_url(url) and (
                "telemost.yandex" in url.lower() or "telemost.360.yandex" in url.lower()
            ):
                home = page
                break
        if home is None:
            try:
                home = self.context.new_page()
                home.goto(TELEMOST_URL, wait_until="domcontentloaded", timeout=30000)
                self._nav_log(f"opened home tab {home.url}")
            except Exception as exc:  # noqa: BLE001
                self._nav_log(f"failed to open home tab: {exc}")
                remaining = self._open_pages()
                home = remaining[0] if remaining else None
                if home is not None and self._is_meeting_tab_url(_url(home)):
                    try:
                        home.goto(TELEMOST_URL, wait_until="domcontentloaded", timeout=30000)
                    except Exception:
                        pass

        for page in list(self._open_pages()):
            if home is not None and page is home:
                continue
            url = _url(page)
            if not self._is_meeting_tab_url(url):
                continue
            try:
                page.close()
                closed_urls.append(url)
                self._nav_log(f"closed meeting tab {url}")
            except Exception as exc:  # noqa: BLE001
                self._nav_log(f"failed to close meeting tab {url}: {exc}")

        # If several Telemost home tabs remain, keep one.
        if home is not None:
            for page in list(self._open_pages()):
                if page is home:
                    continue
                url = _url(page)
                if self._is_meeting_tab_url(url) or "telemost.yandex" in url.lower() or "telemost.360.yandex" in url.lower():
                    try:
                        page.close()
                        closed_urls.append(url)
                        self._nav_log(f"closed extra telemost tab {url}")
                    except Exception:
                        continue
            try:
                home.bring_to_front()
            except Exception:
                pass
            self.page = home

        kept = None
        try:
            kept = self.page.url if self.page is not None and not self.page.is_closed() else None
        except Exception:
            kept = None
        self._nav_log(f"meeting tabs cleaned; kept={kept} closed={closed_urls}")
        return {
            "closed_tabs": len(closed_urls),
            "closed_urls": closed_urls,
            "kept_url": kept,
            "pages": self._page_urls(),
        }

    def leave_meeting(self) -> dict[str, Any]:
        closed = (
            "Встреча завершена, окно Chrome закрыто. "
            "Профиль входа в Яндекс сохранён для следующей встречи."
        )
        if not self._browser_session_alive():
            captured = self._take_unreported()
            self.recording = False
            self.join_url = None
            if captured:
                result = self._recording_result(captured[-1], "Окно Chrome уже было закрыто.")
                result.update({"browser_closed": True, "recording": dict(captured[-1])})
                return result
            return {
                "status": "error",
                "code": "no_active_call",
                "message": "Активного звонка сейчас нет.",
            }

        recording_info: dict[str, Any] | None = None
        recording_error: str | None = None
        left = False
        try:
            self._drain_downloads(1.5)
            active_call = self._active_call_session()
            ui_recording = bool(active_call and self._recording_is_active_in_ui())
            self._nav_log(
                f"leave_meeting state: active_call={active_call} ui_recording={ui_recording} "
                f"flag={self.recording} unreported={len(self._unreported_recordings)}"
            )
            if ui_recording or (self.recording and not self._has_unreported()):
                self._nav_log("leave_meeting stopping recording before hangup")
                rec = self.stop_recording()
                if rec.get("status") == "ok" and rec.get("download_url"):
                    recording_info = rec
                elif rec.get("code") in {"recording_not_active", "no_active_call"}:
                    pass
                else:
                    recording_error = str(rec.get("message") or "не удалось сохранить запись")
            if recording_info is None:
                captured = self._take_unreported()
                if captured:
                    recording_info = self._recording_result(captured[-1])
                    recording_error = None
            still_active = self._active_call_session()
            self._nav_log(f"leave_meeting before hangup: still_active={still_active}")
            if still_active:
                self.enter_active_call(timeout_sec=8.0)
                self._dismiss_popovers()
                left = bool(self.click_label(LEAVE_LABELS, timeout_ms=2500))
                if not left:
                    self.click_more_menu()
                    time.sleep(0.2)
                    left = bool(self.click_label(LEAVE_LABELS, timeout_ms=2000))
                if not left:
                    self._hangup_compact_call()
        except Exception as exc:  # noqa: BLE001
            self._nav_log(f"leave_meeting UI step failed: {exc}")
        # Hanging up while Telemost still records makes it hand over the file.
        try:
            if self._browser_session_alive():
                self._drain_downloads(4.0 if (self.recording or recording_error) else 1.0)
                late = self._take_unreported()
                if late and recording_info is None:
                    recording_info = self._recording_result(late[-1])
                    recording_error = None
        except Exception:  # noqa: BLE001
            pass
        earlier = None
        if recording_info is None and self.session_recordings:
            earlier = self.session_recordings[-1]
        shutdown = self._shutdown_browser()
        result: dict[str, Any] = {
            "status": "ok",
            "left_via_button": bool(left),
            "browser_closed": True,
            "recording_saved": bool(recording_info),
            **shutdown,
        }
        if recording_info:
            for key in ("filename", "path", "size_bytes", "duration_sec", "download_url", "modified"):
                if recording_info.get(key) is not None:
                    result[key] = recording_info[key]
            result["recording"] = {
                key: recording_info.get(key)
                for key in ("filename", "path", "size_bytes", "duration_sec", "download_url", "modified")
                if recording_info.get(key) is not None
            }
            result["message"] = (
                f"{closed} "
                f"Запись сохранена: {recording_info.get('filename')} "
                f"({recording_info.get('size_bytes')} байт, {recording_info.get('duration_sec')} с). "
                f"Ссылка: {recording_info.get('download_url')}"
            )
        elif earlier:
            result["message"] = f"{closed} Запись этой встречи уже сохранена ранее: {earlier.get('filename')}."
        elif recording_error:
            result["recording_error"] = recording_error
            result["message"] = f"{closed} Не удалось сохранить запись: {recording_error}"
        else:
            result["message"] = closed
        return result

    def debug_call_probe(self) -> dict[str, Any]:
        """TEST ONLY: report every call-state heuristic without clicking anything."""
        if not self._browser_session_alive():
            return {"alive": False}
        out: dict[str, Any] = {"alive": True, "pages": self._page_urls()}
        for name, fn in (
            ("in_call_ui", self._in_call_ui),
            ("compact_bar", self._has_compact_call_bar),
            ("recording_ui", self._recording_is_active_in_ui),
        ):
            try:
                out[name] = bool(fn())
            except Exception as exc:  # noqa: BLE001
                out[name] = f"err {exc}"
        page = self.page
        try:
            out["na_vstreche_text"] = bool(self._page_has_visible_name(page, r"На встрече", allow_text=True))
        except Exception as exc:  # noqa: BLE001
            out["na_vstreche_text"] = f"err {exc}"
        try:
            out["gruppovoy_text"] = bool(self._page_has_visible_name(page, r"Групповой звонок", allow_text=True))
        except Exception as exc:  # noqa: BLE001
            out["gruppovoy_text"] = f"err {exc}"
        try:
            out["buttons"] = self._visible_button_texts()[:80]
        except Exception as exc:  # noqa: BLE001
            out["buttons"] = f"err {exc}"
        try:
            out["body_snippets"] = [
                line for line in (page.inner_text("body", timeout=3000) or "").splitlines()
                if re.search(r"звонок|встреч|запис", line, re.I)
            ][:40]
        except Exception as exc:  # noqa: BLE001
            out["body_snippets"] = f"err {exc}"
        return out

    def debug_end_meeting_in_ui(self) -> dict[str, Any]:
        """TEST ONLY: end the call from the Telemost page itself, like a user would.

        Does not touch MCP recording state — simulates «Завершить встречу для всех».
        """
        if not self._active_call_session():
            return {"status": "error", "message": "Нет активного звонка."}
        self.enter_active_call(timeout_sec=8.0)
        first = self.click_label(
            [r"Выйти из встречи", r"Покинуть встречу", r"Завершить звонок", r"Завершить встречу"],
            timeout_ms=2500,
        )
        time.sleep(1.2)
        visible = self._visible_button_texts()
        second = self.click_label(
            [r"Завершить встречу для всех", r"Завершить для всех", r"End for everyone", r"End meeting for all"],
            timeout_ms=2000,
        )
        time.sleep(0.5)
        self._nav_log(f"debug_end_meeting_in_ui first={first!r} end_for_all={second!r}")
        return {
            "status": "ok",
            "first_click": bool(first),
            "end_for_all": bool(second),
            "visible_after_first": visible[:30],
            "pages": self._page_urls(),
        }


_worker: BrowserWorker | None = None
_worker_lock = threading.Lock()


def worker() -> BrowserWorker:
    global _worker
    with _worker_lock:
        if _worker is None:
            _worker = BrowserWorker()
        return _worker


def _run(method: str, *args, **kwargs) -> str:
    try:
        result = worker().call(getattr(BrowserWorker, method), worker(), *args, **kwargs)
        if isinstance(result, dict) and result.get("status") == "error":
            return json.dumps(result, ensure_ascii=False, indent=2)
        if isinstance(result, dict) and "status" not in result:
            result = {"status": "ok", **result}
        if isinstance(result, dict):
            return json.dumps(result, ensure_ascii=False, indent=2)
        return str(result)
    except Exception as exc:  # noqa: BLE001
        shot = None
        try:
            shot = worker().call(BrowserWorker.screenshot, worker(), f"{method}_exception")
        except Exception:
            pass
        return _err(str(exc), debug_screenshot=shot)


mcp = FastMCP(
    name="yandex-telemost",
    instructions=(
        "MCP-сервер Яндекс Телемоста для лаборатории ML-HW13. "
        "Умеет проверять вход в Яндекс, создавать видеовстречу (по умолчанию сразу "
        "включает запись «Записать на компьютер», без демонстрации экрана), "
        "останавливать запись, отдавать список .webm и покидать встречу."
    ),
)


@mcp.tool(
    structured_output=False,
    name="telemost_auth_status",
    description=(
        "Проверяет, выполнен ли вход в Яндекс в постоянном профиле Chrome "
        "(https://telemost.yandex.ru). Если входа нет и open_if_needed=true, "
        "открывает видимое окно Chrome, чтобы пользователь вошёл один раз. "
        "Check Yandex login in the persistent Chrome profile."
    ),
)
def telemost_auth_status(open_if_needed: bool = True) -> str:
    return _run("auth_status", open_if_needed=open_if_needed)


@mcp.tool(
    structured_output=False,
    name="create_meeting",
    description=(
        "Создаёт видеовстречу в Яндекс Телемосте и по умолчанию сразу начинает "
        "локальную запись самого звонка (меню «Ещё» → «Записать на компьютер»). "
        "Микрофон и камера выключены. Демонстрацию экрана не включает. "
        "Возвращает join_url, recording_started и recording_warning "
        "(«Внимание: встреча записывается.»). auto_record=false — только создать встречу. "
        "Create a Yandex Telemost meeting and auto-start call recording."
    ),
)
def create_meeting(title: str = "AI-HR интервью", auto_record: bool = True) -> str:
    return _run("create_meeting", title=title, auto_record=auto_record)


@mcp.tool(
    structured_output=False,
    name="start_recording",
    description=(
        "Включает запись текущего активного звонка («Записать на компьютер»). "
        "Сначала проверяет, есть ли открытый звонок в уже запущенном Chrome — "
        "новое окно не открывает. Если звонка нет, возвращает "
        "«Активного звонка сейчас нет — сначала создайте встречу, чтобы начать запись.» "
        "Если запись уже идёт, сообщает об этом и не включает её повторно. "
        "Для новой встречи обычно не нужен: create_meeting уже запускает запись сам. "
        "Start in-service Telemost local call recording (no screen share)."
    ),
)
def start_recording() -> str:
    return _run("start_recording")


@mcp.tool(
    structured_output=False,
    name="stop_recording",
    description=(
        "Останавливает запись текущего активного звонка и сохраняет файл .webm. "
        "Сначала проверяет, есть ли открытый звонок в уже запущенном Chrome — "
        "новое окно не открывает. Если звонка нет: "
        "«Активного звонка сейчас нет — останавливать нечего.» "
        "Если в звонке запись не включена: "
        "«В текущем звонке запись сейчас не включена — останавливать нечего.» "
        "Stop Telemost recording and save the .webm file."
    ),
)
def stop_recording() -> str:
    return _run("stop_recording")


@mcp.tool(
    structured_output=False,
    name="list_recordings",
    description=(
        "Список сохранённых записей .webm (папка лаборатории и Загрузки) "
        "с размером, временем, длительностью ffprobe и ссылкой /api/hw13/recordings/<file>. "
        "List saved Telemost .webm recordings."
    ),
)
def list_recordings() -> str:
    _ensure_dirs()
    items = [describe_recording(p) for p in list_webm_files()]
    # Prefer files already in the lab folder; still list Downloads fallbacks
    if not items:
        return _ok(count=0, recordings=[], message="Сохранённых записей пока нет.")
    lines = [
        f"{item['filename']} ({item.get('duration_sec')} с) — {item['download_url']}"
        for item in items[:10]
    ]
    message = f"Сохранённые записи ({len(items)}):\n" + "\n".join(lines)
    if len(items) > 10:
        message += f"\n… и ещё {len(items) - 10}."
    # Compact payload (newest 10, no local paths) so Qwen stays within num_ctx 4096.
    keep = ("filename", "size_bytes", "duration_sec", "download_url", "modified")
    compact = [{k: item.get(k) for k in keep if item.get(k) is not None} for item in items[:10]]
    return _ok(count=len(items), recordings=compact, message=message)


@mcp.tool(
    structured_output=False,
    name="get_latest_recording",
    description=(
        "Возвращает самую свежую запись .webm с метаданными и download_url, "
        "либо сообщение, что записей ещё нет. Get the latest Telemost recording."
    ),
)
def get_latest_recording() -> str:
    _ensure_dirs()
    files = list_webm_files()
    if not files:
        return _ok(found=False, message="Записей пока нет.")
    info = describe_recording(files[0])
    info["found"] = True
    info["message"] = (
        f"Последняя запись: {info['filename']} "
        f"({info.get('size_bytes')} байт, {info.get('duration_sec')} с). "
        f"Ссылка: {info['download_url']}"
    )
    return _ok(**info)


@mcp.tool(
    structured_output=False,
    name="leave_meeting",
    description=(
        "Покидает текущую встречу Телемоста. Если запись ещё идёт, сначала "
        "останавливает её и дожидается файла .webm в labs/ML-HW13/recordings/, "
        "затем нажимает «Покинуть встречу» и закрывает Chrome. "
        "В ответе возвращает filename, path, size_bytes, duration_sec и "
        "download_url вида /api/hw13/recordings/<файл>.webm. "
        "Если Chrome уже закрыт или звонка нет — не открывает новое окно и "
        "возвращает «Активного звонка сейчас нет.» "
        "Leave the active Telemost meeting (auto-saves recording first)."
    ),
)
def leave_meeting() -> str:
    return _run("leave_meeting")


if os.getenv("TELEMOST_DEBUG_TOOLS") == "1":

    @mcp.tool(
        structured_output=False,
        name="debug_end_meeting_in_ui",
        description="ТОЛЬКО ДЛЯ ТЕСТОВ: завершает звонок кнопками Телемоста, минуя MCP stop/leave.",
    )
    def debug_end_meeting_in_ui() -> str:
        return _run("debug_end_meeting_in_ui")

    @mcp.tool(
        structured_output=False,
        name="debug_call_probe",
        description="ТОЛЬКО ДЛЯ ТЕСТОВ: показывает признаки активного звонка, ничего не нажимая.",
    )
    def debug_call_probe() -> str:
        return _run("debug_call_probe")


def main() -> None:
    parser = argparse.ArgumentParser(description="MCP-сервер Яндекс Телемоста (ML-HW13)")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http", "sse", "streamable-http"],
        default="stdio",
        help="stdio для клиентов; http/streamable-http — для веб-чата и Docker",
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8713)
    args = parser.parse_args()
    _ensure_dirs()
    transport = "streamable-http" if args.transport == "http" else args.transport
    if transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    elif transport == "sse":
        mcp.run(transport="sse", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
