"""Письма кандидату AI-HR: приглашение, перенос, отмена, напоминания за 24 часа и за 15 минут.
HTML для почтовых клиентов (таблицы, встроенные стили, ширина до 600 px, без внешних картинок и счётчиков) и такой же
текстовый вариант (multipart/alternative). Модуль без зависимостей — его можно отрендерить для предпросмотра отдельно."""
from __future__ import annotations

import html as H
from datetime import datetime, timedelta, timezone

EKB = timezone(timedelta(hours=5))
MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]
WEEKDAYS = ["понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье"]
NAVY, ORANGE, INK, MUTED, LINE, BG = "#1f2a44", "#f39c12", "#1f2937", "#6b7280", "#e5e7eb", "#f3f5f9"


def when_text(ts: float) -> dict:
    d = datetime.fromtimestamp(ts, EKB)
    date = f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    return {"date": date, "date_short": f"{d.day} {MONTHS[d.month - 1]}", "weekday": WEEKDAYS[d.weekday()],
            "time": d.strftime("%H:%M"), "full": f"{date}, {d.strftime('%H:%M')}"}


def dur_text(minutes) -> str:
    try:
        m = int(minutes)
    except (TypeError, ValueError):
        return ""
    h, mm = divmod(m, 60)
    return (f"{h} ч " if h else "") + (f"{mm} мин" if mm or not h else "").strip()


def subject(kind: str, c: dict) -> str:
    w = c["when"]
    return {
        "invitation": f"Приглашение на собеседование: {c['vacancy']} — {w['full']} (Екб)",
        "invitation_update": f"Новое время собеседования: {c['vacancy']} — {w['full']} (Екб)",
        "cancellation": f"Собеседование отменено: {c['vacancy']} — {w['full']} (Екб)",
        "reminder_24h": f"Напоминание: собеседование завтра, {w['date_short']} в {w['time']} (Екб)",
        "reminder_15m": f"Напоминание: собеседование через 15 минут, в {w['time']} (Екб)",
    }[kind]


def lead(kind: str, c: dict) -> str:
    w = c["when"]
    return {
        "invitation": f"Благодарим вас за интерес к вакансии «{c['vacancy']}». Приглашаем вас на первичное собеседование с нашей компанией.",
        "invitation_update": "Время вашего первичного собеседования изменилось. Пожалуйста, обратите внимание на новые дату и время — "
                             "прежнее приглашение больше не действует.",
        "cancellation": f"Ваше первичное собеседование на {w['full']} (Екатеринбург) отменено. "
                        "Переходить по ссылке из приглашения больше не нужно. Если потребуется новая встреча — мы свяжемся с вами отдельно.",
        "reminder_24h": f"Напоминаем, что завтра, {w['date_short']} в {w['time']} (по Екатеринбургу), у вас первичное собеседование.",
        "reminder_15m": f"Ваше первичное собеседование начнётся через 15 минут — в {w['time']} по Екатеринбургу. Мы вас ждём.",
    }[kind]


def steps(c: dict) -> list[str]:
    if c.get("telemost"):
        out = ["Откройте страницу собеседования (кнопка «Перейти к собеседованию») и на странице собеседования подтвердите "
               "согласие на обработку персональных данных — после этого появится ссылка на встречу в Яндекс Телемосте.",
               "Встреча открывается в браузере, устанавливать приложение не нужно. Интервьюер AI-HR подключится к встрече "
               "за 5 минут до начала."]
    else:
        out = ["Откройте страницу собеседования (кнопка «Перейти к собеседованию») и подтвердите согласие на обработку "
               "персональных данных — без него собеседование не начнётся."]
    if not c.get("telemost"):
        out.append("Собеседование пройдёт в голосовой комнате прямо на странице собеседования.")
    out.append("Проверьте микрофон и камеру (камера — по желанию) и выберите тихое место с хорошим интернетом.")
    out.append("Первичное собеседование проводит виртуальный интервьюер AI-HR; ведётся запись видео и звука, "
               "речь переводится в текст. Решение о дальнейших этапах принимает сотрудник компании.")
    return out


def render(kind: str, c: dict) -> tuple[str, str, str]:
    """c: name, vacancy, company, when (when_text), tz_label, duration_min, page_url, telemost (url|''), reply_to."""
    subj = subject(kind, c)
    w, e = c["when"], H.escape
    cancelled = kind == "cancellation"
    dur = dur_text(c.get("duration_min"))
    rows = [("Вакансия", c["vacancy"]), ("Дата", f"{w['date']}, {w['weekday']}"),
            ("Время", f"{w['time']} — {c.get('tz_label') or 'Екатеринбург, UTC+5'}")]
    if dur and not cancelled:
        rows.append(("Продолжительность", f"до {dur}"))
    rows.append(("Формат", "видеозвонок в Яндекс Телемосте" if c.get("telemost") else "голосовая комната в браузере"))
    greet = f"Здравствуйте, {c['name']}!" if c.get("name") else "Здравствуйте!"
    sign = "С уважением,\nОтдел подбора персонала" + (f"\n{c['company']}" if c.get("company") else "")
    contact = (f"Если время не подходит или появились вопросы, просто ответьте на это письмо"
               + (f" ({c['reply_to']})" if c.get("reply_to") else "") + " — мы предложим другое время.")
    if cancelled:
        contact = ("Если у вас остались вопросы, ответьте на это письмо"
                   + (f" ({c['reply_to']})" if c.get("reply_to") else "") + ".")
    # ---- текст
    t = [greet, "", lead(kind, c), ""] + [f"{k}: {v}" for k, v in rows]
    if not cancelled:
        t += ["", f"Перейти к собеседованию: {c['page_url']}", "", "Как подготовиться:"]
        t += [f"{i}. {s}" for i, s in enumerate(steps(c), 1)]
    t += ["", contact, "", sign]
    text = "\n".join(t)
    # ---- HTML (таблицы и встроенные стили)
    td = f"padding:8px 12px;border-bottom:1px solid {LINE};font-size:14px;"
    info = "".join(f"<tr><td style='{td}color:{MUTED};width:38%'>{e(k)}</td><td style='{td}color:{INK};font-weight:bold'>{e(v)}</td></tr>"
                   for k, v in rows)
    btn = "" if cancelled else (
        f"<table role='presentation' cellpadding='0' cellspacing='0' border='0' style='margin:22px 0 8px'><tr>"
        f"<td bgcolor='{ORANGE}' style='border-radius:8px'><a href='{e(c['page_url'])}' target='_blank' "
        f"style='display:inline-block;padding:13px 26px;font-family:Arial,Helvetica,sans-serif;font-size:16px;font-weight:bold;"
        f"color:#ffffff;text-decoration:none;border-radius:8px'>Перейти к собеседованию</a></td></tr></table>")
    prep = "" if cancelled else (
        f"<p style='margin:22px 0 8px;font-size:15px;font-weight:bold'>Как подготовиться</p>"
        f"<ol style='margin:0 0 0 18px;padding:0;font-size:14px;line-height:1.5;color:{INK}'>"
        + "".join(f"<li style='margin:0 0 6px'>{e(s)}</li>" for s in steps(c)) + "</ol>")
    badge = {"invitation_update": "Время собеседования изменено", "cancellation": "Собеседование отменено",
             "reminder_24h": "Напоминание", "reminder_15m": "Скоро начало"}.get(kind, "")
    badge_bg, badge_fg = ("#fde8e8", "#9b1c1c") if cancelled else ("#fff4e0", "#9a5b00")
    badge_html = (f"<div style='display:inline-block;margin:0 0 12px;padding:3px 10px;border-radius:12px;background:{badge_bg};"
                  f"color:{badge_fg};font-size:12px;font-weight:bold'>{e(badge)}</div>") if badge else ""
    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(subj)}</title></head>
<body style="margin:0;padding:0;background:{BG}">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="background:{BG}"><tr><td align="center" style="padding:24px 12px">
<table role="presentation" width="600" cellpadding="0" cellspacing="0" border="0" style="width:100%;max-width:600px;background:#ffffff;border-radius:12px;overflow:hidden;font-family:Arial,Helvetica,sans-serif;color:{INK}">
<tr><td style="background:{NAVY};padding:18px 28px"><span style="font-size:18px;font-weight:bold;color:#ffffff">AI-HR</span><span style="font-size:13px;color:#c7d0e0"> · Отдел подбора персонала</span></td></tr>
<tr><td style="height:4px;background:{ORANGE};font-size:0;line-height:0">&nbsp;</td></tr>
<tr><td style="padding:26px 28px 8px">{badge_html}
<p style="margin:0 0 12px;font-size:17px;font-weight:bold">{e(greet)}</p>
<p style="margin:0 0 18px;font-size:15px;line-height:1.55">{e(lead(kind, c))}</p>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" style="border:1px solid {LINE};border-radius:8px;border-collapse:separate">{info}</table>
{btn}
{prep}
<p style="margin:18px 0 0;font-size:14px;line-height:1.5">{e(contact)}</p>
<p style="margin:18px 0 24px;font-size:14px;line-height:1.5">С уважением,<br>Отдел подбора персонала{('<br>' + e(c['company'])) if c.get('company') else ''}</p>
</td></tr>
<tr><td style="background:{BG};padding:14px 28px;font-size:12px;line-height:1.5;color:{MUTED}">Вы получили это письмо, потому что откликнулись на вакансию «{e(c['vacancy'])}». Ссылка на собеседование персональная — пожалуйста, не пересылайте её.</td></tr>
</table></td></tr></table></body></html>"""
    return subj, text, html
