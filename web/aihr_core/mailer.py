"""Почта AI-HR: по умолчанию письма смоделированы (сохраняются в журнале сессии). Настоящая отправка по SMTP (SSL)
включается, только если заданы все переменные окружения AIHR_SMTP_HOST, AIHR_SMTP_PORT, AIHR_SMTP_USER,
AIHR_SMTP_PASSWORD, AIHR_SMTP_FROM (например, smtp.yandex.ru:465 и пароль приложения Яндекса)."""
from __future__ import annotations

import logging
import os
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formataddr, formatdate, make_msgid

log = logging.getLogger("aihr.mail")
TEST_DOMAINS = (".test", ".example", ".invalid", ".localhost", "example.com", "example.org", "example.net")
VARS = ("AIHR_SMTP_HOST", "AIHR_SMTP_PORT", "AIHR_SMTP_USER", "AIHR_SMTP_PASSWORD", "AIHR_SMTP_FROM")


def reply_to() -> str:
    return (os.environ.get("AIHR_SMTP_REPLY_TO") or os.environ.get("AIHR_SMTP_FROM") or "").strip()


def build(to: str, subject: str, text: str, html: str) -> EmailMessage:
    """Письмо multipart/alternative (текст + HTML, UTF-8) с From «AI-HR», Reply-To, Date и Message-ID домена отправителя."""
    sender = (os.environ.get("AIHR_SMTP_FROM") or "no-reply@aihr.local").strip()
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = formataddr(("AI-HR", sender))
    msg["To"] = to
    if reply_to():
        msg["Reply-To"] = reply_to()
    msg["Date"] = formatdate(localtime=False, usegmt=True)
    msg["Message-ID"] = make_msgid(domain=sender.split("@")[-1])
    msg["Content-Language"] = "ru"
    msg.set_content(text, charset="utf-8")
    msg.add_alternative(html, subtype="html", charset="utf-8")
    return msg


def configured() -> bool:
    return all(os.environ.get(v, "").strip() for v in VARS)


def startup_check() -> None:
    missing = [v for v in VARS if not os.environ.get(v, "").strip()]
    if missing and len(missing) < len(VARS):
        log.warning("SMTP: не заданы %s — письма смоделированы", ", ".join(missing))
    elif not missing:
        log.info("SMTP включён: %s:%s от %s", os.environ["AIHR_SMTP_HOST"], os.environ["AIHR_SMTP_PORT"], os.environ["AIHR_SMTP_FROM"])


def mode() -> str:
    return f"SMTP ({os.environ['AIHR_SMTP_HOST']})" if configured() else "смоделирована (SMTP не настроен)"


def send(to: str, subject: str, text: str, html: str) -> tuple[str, str | None]:
    """Возвращает (доставка, ошибка). Без настроек SMTP письмо только записывается в журнал."""
    if not (to or "").strip():
        return "не отправлено: у кандидата нет адреса почты", "нет адреса"
    dom = to.strip().lower().rsplit("@", 1)[-1]
    if any(dom == d.lstrip(".") or dom.endswith(d if d.startswith(".") else "." + d) for d in TEST_DOMAINS):
        return "смоделировано (тестовый адрес " + dom + ", SMTP не используется)", None
    if not configured():
        return "смоделировано (SMTP не настроен)", None
    env = os.environ
    msg = build(to, subject, text, html)
    try:
        with smtplib.SMTP_SSL(env["AIHR_SMTP_HOST"], int(env["AIHR_SMTP_PORT"]), context=ssl.create_default_context(),
                              timeout=30) as s:
            s.login(env["AIHR_SMTP_USER"], env["AIHR_SMTP_PASSWORD"])
            s.send_message(msg)
        return f"отправлено по SMTP ({env['AIHR_SMTP_HOST']})", None
    except Exception as exc:  # noqa: BLE001
        return "ошибка отправки по SMTP", str(exc)[:300]
