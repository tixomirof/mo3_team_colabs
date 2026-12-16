"""Files of the AI-HR app: resume parsing, transcripts SRT/WebVTT/JSON/TXT, interview recording M4A (AAC) and MP4
(H.264 + AAC), human versions of reports in DOCX/PDF, retention (1 month full + 3 months short)."""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from . import graphs_nb as G
from . import voice
from .store import Store, now_iso, TZ

SR = 16000
# жёсткий потолок длины микса: иначе битый played_at (после конца интервью) даёт десятки часов → десятки ГБ RAM
MAX_RECORDING_SEC = 4 * 3600


# ---------------------------------------------------------------- resumes (FR-001)
def parse_resume(name: str, data: bytes) -> dict:
    """-> resume_file dict for the graph: {name, format, text, readable, encoding_ok}."""
    fmt = Path(name).suffix.lower().lstrip(".")
    rf = {"name": name, "format": fmt, "text": "", "readable": True, "encoding_ok": True}
    if not data:
        rf["readable"] = False
        return rf
    try:
        if fmt == "pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            rf["text"] = "\n".join((p.extract_text() or "") for p in reader.pages)
        elif fmt == "docx":
            from docx import Document
            doc = Document(io.BytesIO(data))
            rf["text"] = "\n".join(p.text for p in doc.paragraphs)
        elif fmt == "txt":
            try:
                rf["text"] = data.decode("utf-8")
            except UnicodeDecodeError:
                try:
                    txt = data.decode("cp1251")
                    rf["text"] = txt
                    if not re.search(r"[А-Яа-яЁё]", txt):
                        rf["encoding_ok"] = False
                except UnicodeDecodeError:
                    rf["encoding_ok"] = False
    except Exception:  # noqa: BLE001
        rf["readable"] = False
    t = rf["text"]
    if t and (t.count("\ufffd") > 3 or re.search(r"(Ð.|Ñ.){6,}", t)):
        rf["encoding_ok"] = False   # mojibake / replacement characters
    return rf


def check_resume(rf: dict) -> tuple[bool, str, str]:
    """Same rule as the graph (pr_extract_resume + pr_check_resume) so HR sees the reason before launching."""
    st = dict(G.pr_extract_resume({"resume_file": rf}))
    st.update(G.pr_check_resume(st))
    return bool(st.get("resume_ok")), st.get("resume_reject_reason", ""), st.get("resume", "")


def name_from_resume(text: str, fallback: str) -> str:
    m = re.search(r"(?:ФИО|Имя)\s*[:\-]\s*([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,2})", text)
    if m:
        return m.group(1)
    first = text.strip().split("\n", 1)[0].strip()
    if re.fullmatch(r"[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,2}", first):
        return first
    return fallback


# ---------------------------------------------------------------- timeline
def _session_dir(data_dir: Path, sid: str) -> Path:
    d = data_dir / "sessions" / sid
    d.mkdir(parents=True, exist_ok=True)
    return d


def _session_span_sec(s: dict, t0: float) -> float:
    """Допустимая длина таймлайна: от старта до конца интервью (+запас), с жёстким потолком."""
    te = s.get("interview_ended")
    try:
        te = float(te) if te is not None else None
    except (TypeError, ValueError):
        te = None
    if te and te > t0:
        return min(MAX_RECORDING_SEC, max(60.0, te - t0 + 120.0))
    return float(MAX_RECORDING_SEC)


def timeline(store: Store, sid: str) -> list[dict]:
    """Speech segments with real offsets from the start of recording (consent)."""
    s = store.session(sid) or {}
    t0 = s.get("interview_started")
    msgs = store.q("SELECT * FROM messages WHERE session_id=? AND kind!='system' ORDER BY id", (sid,))
    if not t0:
        t0 = msgs[0]["ts"] if msgs else time.time()
    t0 = float(t0)
    span = _session_span_sec(s, t0)
    te = t0 + span
    rows = []
    for m in msgs:
        meta = json.loads(m.get("meta") or "{}")
        if m["speaker"] == "AI-HR":
            raw = meta.get("played_at")
            # played_at после конца интервью (rejoin/пересборка) — игнор, берём ts сообщения
            try:
                raw_f = float(raw) if raw is not None else None
            except (TypeError, ValueError):
                raw_f = None
            if raw_f is None or raw_f > te + 1 or raw_f < t0 - 1:
                raw_f = float(m["ts"])
            start = raw_f - t0
        else:
            start = float(meta.get("spoken_at") or (m["ts"] - (m.get("duration") or 0))) - t0
        if m["kind"] == "notice" and start < 0:
            start = 0.0 if not rows else rows[-1]["end"]
        start = max(0.0, min(float(start), span))
        dur = float(m.get("duration") or max(1.5, len(m["text"]) / 14))
        rows.append({"start": round(start, 2), "end": round(start + dur, 2), "speaker": m["speaker"], "text": m["text"],
                     "audio": m.get("audio") or "", "message_id": m["id"],
                     "confidence": meta.get("confidence"), "unintelligible": meta.get("unintelligible", False)})
    rows.sort(key=lambda r: r["start"])
    # no overlapping subtitles: shift forward if a reply started before the previous segment ended
    for a, b in zip(rows, rows[1:]):
        if b["start"] < a["end"]:
            shift = a["end"] + 0.1 - b["start"]
            b["start"] = round(b["start"] + shift, 2); b["end"] = round(b["end"] + shift, 2)
        if b["end"] > span + 1:
            b["end"] = round(span + 1, 2)
            b["start"] = min(b["start"], b["end"])
    return rows


def _ts(sec: float, sep: str) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def write_transcripts(store: Store, data_dir: Path, sid: str, values: dict | None = None) -> dict:
    rows = timeline(store, sid)
    d = _session_dir(data_dir, sid) / "transcript"
    d.mkdir(exist_ok=True)
    srt = "\n".join(f"{i}\n{_ts(r['start'], ',')} --> {_ts(r['end'], ',')}\n{r['speaker']}: {r['text']}\n" for i, r in enumerate(rows, 1))
    vtt = "WEBVTT\n\n" + "\n".join(f"{_ts(r['start'], '.')} --> {_ts(r['end'], '.')}\n<v {r['speaker']}>{r['text']}\n" for r in rows)
    js = {"session_id": sid, "segments": [{"start": r["start"], "end": r["end"], "speaker": r["speaker"], "text": r["text"],
                                             **({"asr_confidence": r["confidence"]} if r["confidence"] is not None else {})}
                                            for r in rows],
          "scenario_versions": (values or {}).get("scenario_versions", []),
          "graph_transcript": (values or {}).get("saved_transcript", {})}
    txt = "\n".join(f"[{_ts(r['start'], '.')[:-4]}] {r['speaker']}: {r['text']}" for r in rows)
    out = {}
    for ext, body in (("srt", srt), ("vtt", vtt), ("json", json.dumps(js, ensure_ascii=False, indent=2)), ("txt", txt)):
        p = d / f"transcript.{ext}"
        p.write_text(body, encoding="utf-8")
        out[ext] = str(p)
    return out


def recording_ready(data_dir: Path, sid: str) -> bool:
    """Уже есть готовая запись — финализатор не должен пересобирать при каждом рестарте."""
    d = data_dir / "sessions" / sid / "recording"
    for name in ("interview.m4a", "interview.mp4"):
        p = d / name
        try:
            if p.exists() and p.stat().st_size > 1000:
                return True
        except OSError:
            continue
    return False


def _load_clip(src: Path) -> np.ndarray:
    """WAV/webm → mono float32 @ SR. Предпочитаем готовый .16k.wav."""
    src = Path(src)
    side16 = Path(str(src) + ".16k.wav")
    mix16 = Path(str(src) + ".mix16k.wav")
    wav = None
    if src.suffix.lower() == ".wav" and ".16k" in src.name and src.exists():
        wav = src
    elif side16.exists():
        wav = side16
    elif mix16.exists():
        wav = mix16
    elif src.suffix.lower() == ".wav" and src.exists():
        wav = src
    else:
        voice.ffmpeg_to_wav(src, mix16, SR)
        wav = mix16
    a, sr = voice.read_wav(wav)
    if sr != SR and a.size and sr > 0:
        n = int(round(a.size * SR / sr))
        if n > 1:
            x = np.linspace(0.0, 1.0, a.size, dtype=np.float32)
            xi = np.linspace(0.0, 1.0, n, dtype=np.float32)
            a = np.interp(xi, x, a).astype(np.float32)
    return a.astype(np.float32, copy=False)


def _loudness_gain(a: np.ndarray, target_rms: float, max_gain: float) -> float:
    if a.size < 16:
        return 1.0
    rms = float(np.sqrt(np.mean(a * a)) or 0.0)
    if rms < 1e-5:
        return 1.0
    return float(min(max_gain, target_rms / rms))


def _compress_timeline_gaps(rows: list[dict], max_gap: float = 10.0, keep: float = 1.5) -> list[dict]:
    """Сжать длинные паузы в записи (транскрипт не трогаем) — иначе часы тишины."""
    if not rows:
        return rows
    out = [dict(rows[0])]
    shift = 0.0
    for prev, cur in zip(rows, rows[1:]):
        r = dict(cur)
        gap = (cur["start"] - prev["end"]) - shift
        if gap > max_gap:
            shift += gap - keep
        r["start"] = round(cur["start"] - shift, 2)
        r["end"] = round(cur["end"] - shift, 2)
        out.append(r)
    return out


def build_recording(store: Store, data_dir: Path, sid: str) -> dict:
    """Mix AI-HR TTS and candidate utterances at their real offsets -> M4A (AAC) + MP4 (H.264 + AAC).

    Голос кандидата усиливается до целевой громкости: иначе тихий WebRTC-захват
    теряется на фоне Silero TTS. AAC пишется 48 kHz stereo — 16 kHz mono плохо
    играет в части плееров. Аудио всегда мастер-дорожка (камера не обрезает хвост).
    """
    rows = [r for r in timeline(store, sid) if r["audio"] and Path(r["audio"]).exists()]
    d = _session_dir(data_dir, sid) / "recording"
    d.mkdir(exist_ok=True)
    if not rows:
        return {}
    rows = _compress_timeline_gaps(rows)
    total = max(r["end"] for r in rows) + 1.0
    if total > MAX_RECORDING_SEC + 60:
        raise ValueError(f"recording span {total:.0f}s exceeds cap {MAX_RECORDING_SEC}s — refuse mix")
    n = int(total * SR) + SR
    # защита от OOM: float32 ≈ 4 байта/сэмпл; >~1.5 ГБ не выделяем
    if n * 4 > 1_500_000_000:
        raise ValueError(f"recording buffer too large: {n * 4 / 1e9:.1f} GB")
    mix = np.zeros(n, dtype=np.float32)
    # непрерывный захват remote из Телемоста (если бот успел слить) — база под клипы
    remote = d / "telemost_remote.wav"
    n_cand = n_ai = 0
    have_remote = False
    if remote.exists() and remote.stat().st_size > 1000:
        try:
            base = _load_clip(remote)
            if base.size >= SR * 5:  # хотя бы ~5 с remote
                gain = _loudness_gain(base, target_rms=0.14, max_gain=4.0)
                base = np.clip(base * gain, -1.0, 1.0)
                off = 0
                meta_p = d / "telemost_remote.meta.json"
                sess = store.session(sid) or {}
                t0 = float(sess.get("interview_started") or 0)
                if meta_p.exists() and t0:
                    try:
                        meta = json.loads(meta_p.read_text(encoding="utf-8"))
                        started = float(meta.get("started_at") or 0)
                        if started > 0:
                            off = max(0, int((started - t0) * SR))
                    except Exception:  # noqa: BLE001
                        off = 0
                end = min(mix.size, off + base.size)
                if end > off:
                    mix[off:end] += base[: end - off]
                    n_cand += 1
                    have_remote = True
        except Exception:  # noqa: BLE001
            pass
    for r in rows:
        is_cand = r.get("speaker") != "AI-HR"
        # если уже есть сплошной remote — клипы кандидата не дублируем (только AI-HR TTS)
        if is_cand and have_remote:
            continue
        a = _load_clip(Path(r["audio"]))
        # кандидат громче TTS: иначе на записи «слышен только AI-HR»
        gain = _loudness_gain(a, target_rms=0.16 if is_cand else 0.10, max_gain=5.0 if is_cand else 2.5)
        a = np.clip(a * gain, -1.0, 1.0)
        i = int(r["start"] * SR)
        if i >= mix.size or a.size == 0:
            continue
        mix[i:i + a.size] += a[: max(0, mix.size - i)]
        if is_cand:
            n_cand += 1
        else:
            n_ai += 1
    peak = float(np.abs(mix).max() or 1.0)
    if peak > 0.99:
        mix /= peak
    wav = voice.write_wav(d / "interview_mix.wav", mix, SR)
    m4a = d / "interview.m4a"
    # 48 kHz stereo AAC — совместимость с Windows/браузерами (16k mono часто «глохнет»)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
         "-af", "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo",
         "-c:a", "aac", "-b:a", "128k", "-f", "ipod", str(m4a) + ".part"],
        check=True, timeout=600,
    )
    Path(str(m4a) + ".part").replace(m4a)
    mp4 = d / "interview.mp4"
    cam = d / "camera.webm"
    dur = max(1.0, float(total))
    if cam.exists() and cam.stat().st_size > 10000:
        # видео с камеры, аудио ТОЛЬКО из микса; без -shortest — иначе короткий camera обрезает кандидата
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(cam), "-i", str(m4a),
               "-map", "0:v:0", "-map", "1:a:0",
               "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-t", f"{dur:.3f}", "-f", "mp4", str(mp4) + ".part"]
    else:
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "lavfi", "-i", f"color=c=0x14213d:s=1280x720:r=10:d={dur:.3f}",
               "-i", str(m4a),
               "-c:v", "libx264", "-preset", "veryfast", "-tune", "stillimage", "-pix_fmt", "yuv420p",
               "-c:a", "copy", "-t", f"{dur:.3f}", "-f", "mp4", str(mp4) + ".part"]
    subprocess.run(cmd, check=True, timeout=900)
    Path(str(mp4) + ".part").replace(mp4)
    return {"m4a": str(m4a), "mp4": str(mp4), "duration": round(total, 1), "camera": cam.exists(),
            "clips_cand": n_cand, "clips_ai": n_ai}


# ---------------------------------------------------------------- reports
def _soffice_pdf(docx: Path) -> str:
    try:
        subprocess.run([G.SOFFICE_BIN, "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
                       check=True, capture_output=True, timeout=180)
        pdf = docx.with_suffix(".pdf")
        return str(pdf) if pdf.exists() else ""
    except Exception:  # noqa: BLE001
        return ""


def render_report(data_dir: Path, sid: str, kind: str, version: int, content: dict, values: dict) -> tuple[str, str]:
    d = _session_dir(data_dir, sid) / "reports"
    d.mkdir(exist_ok=True)
    docx = d / f"{sid}_{kind}_report_v{version}.docx"
    if kind == "hr":
        blocks = G.hr_report_blocks(content, {**values, "vacancy": values.get("vacancy") or {"title": ""}})
        title = "HR-отчёт по первичному собеседованию"
    else:
        blocks = G.manager_report_blocks(content)
        title = "Управленческий отчёт по первичному собеседованию"
    blocks = list(blocks) + [("Версия отчёта", f"v{version}")]
    G._docx_report(docx, title, blocks)
    return str(docx), _soffice_pdf(docx)


# ---------------------------------------------------------------- retention
def short_report(content: dict) -> dict:
    keep = ("session_status", "date", "duration", "covered_topics", "topics_covered", "status")
    out = {k: v for k, v in content.items() if k in keep}
    sc = content.get("scores") or {}
    if isinstance(sc, dict):
        out["scores"] = {k: {"name": v.get("name"), "score": v.get("score"), "basis": str(v.get("basis", ""))[:200]}
                         for k, v in sc.items() if isinstance(v, dict)}
    sec = content.get("sections") or {}
    if sec.get("salary_wishes"):
        out["пожелания кандидата"] = sec.get("salary_wishes")
    out["краткая версия"] = "полные вопросы и ответы удалены по сроку хранения (1 месяц)"
    return out


def run_retention(store: Store, data_dir: Path, full_days: int, short_days: int, actor: str, dry_run: bool = True) -> list:
    """Media/transcripts/full answers are deleted after full_days; card, consent and short reports after +short_days.
    Only the app's own session data (under the data dir) is touched."""
    now = datetime.now(TZ)
    actions = []
    for s in store.q("SELECT * FROM sessions WHERE ended_at IS NOT NULL"):
        ended = datetime.strptime(s["ended_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ)
        age = (now - ended).days
        if s["retention"] == "full" and age >= full_days:
            actions.append({"session": s["id"], "scope": "full→short", "age_days": age})
            if not dry_run:
                d = data_dir / "sessions" / s["id"]
                for sub in ("audio", "recording", "transcript", "camera"):
                    if (d / sub).exists():
                        shutil.rmtree(d / sub, ignore_errors=True)
                store.x("UPDATE messages SET text='[удалено по сроку хранения]', audio='' WHERE session_id=?", (s["id"],))
                for r in store.q("SELECT * FROM reports WHERE session_id=?", (s["id"],)):
                    store.x("UPDATE reports SET content=?, short=1 WHERE id=?",
                            (json.dumps(short_report(json.loads(r["content"])), ensure_ascii=False), r["id"]))
                store.update_session(s["id"], retention="short")
                store.x("INSERT INTO deletion_log(session_id, scope, items, actor, created_at) VALUES(?,?,?,?,?)",
                        (s["id"], "1 месяц", "видео, аудио, транскрипция, полные ответы", actor, now_iso()))
        elif s["retention"] == "short" and age >= full_days + short_days:
            actions.append({"session": s["id"], "scope": "short→deleted", "age_days": age})
            if not dry_run:
                store.x("DELETE FROM reports WHERE session_id=?", (s["id"],))
                store.x("DELETE FROM consents WHERE session_id=?", (s["id"],))
                store.update_session(s["id"], retention="deleted")
                store.x("UPDATE candidates SET deleted=1, resume_text='' WHERE id=?", (s["candidate_id"],))
                store.x("INSERT INTO deletion_log(session_id, scope, items, actor, created_at) VALUES(?,?,?,?,?)",
                        (s["id"], "+3 месяца", "карточка, согласие, краткие отчёты", actor, now_iso()))
    return actions
