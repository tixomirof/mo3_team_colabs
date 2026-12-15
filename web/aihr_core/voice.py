"""Voice for AI-HR: ASR GigaAM v3 (e2e CTC) and TTS Silero v4_ru, both local, on CPU inside the container.
Models are cached in AIHR_MODELS_DIR (mounted from W:\aihr_models)."""
from __future__ import annotations

import io
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("aihr.voice")
MODELS_DIR = Path(os.environ.get("AIHR_MODELS_DIR", "/models"))
ASR_MODEL_NAME = os.environ.get("AIHR_ASR_MODEL", "v3_e2e_ctc")
TTS_URL = os.environ.get("AIHR_TTS_URL", "https://models.silero.ai/models/tts/ru/v4_ru.pt")
TTS_SPEAKER = os.environ.get("AIHR_TTS_SPEAKER", "xenia")
TTS_SR = 24000
ASR_SR = 16000
_threads = int(os.environ.get("AIHR_TORCH_THREADS", "4"))

_lock_asr = threading.Lock()
_lock_tts = threading.Lock()
_asr = None
_tts = None
STATUS = {"asr": "not loaded", "tts": "not loaded", "asr_model": "GigaAM " + ASR_MODEL_NAME,
          "tts_model": "Silero v4_ru/" + TTS_SPEAKER, "device": "cpu"}


def ffmpeg_to_wav(src: Path, dst: Path, sr: int = ASR_SR) -> Path:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(sr), "-sample_fmt", "s16", str(dst)],
                   check=True, timeout=120)
    return dst


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        if w.getnchannels() > 1:
            data = data.reshape(-1, w.getnchannels()).mean(axis=1)
    return data, sr


def write_wav(path: Path, audio: np.ndarray, sr: int) -> Path:
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
    return path


def speech_present(audio: np.ndarray, sr: int) -> bool:
    """Simple energy VAD: at least ~0.25 s of frames above the noise floor."""
    if audio.size < sr * 0.2:
        return False
    frame = int(sr * 0.03)
    n = audio.size // frame
    if n == 0:
        return False
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    thr = max(0.012, float(np.percentile(rms, 20)) * 3)
    return int((rms > thr).sum()) * 0.03 >= 0.25


# ------------------------------------------------------------------ ASR
def _load_asr():
    global _asr
    if _asr is None:
        import torch
        import gigaam
        torch.set_num_threads(_threads)
        STATUS["asr"] = "loading"
        (MODELS_DIR / "gigaam").mkdir(parents=True, exist_ok=True)
        _asr = gigaam.load_model(ASR_MODEL_NAME, device="cpu", download_root=str(MODELS_DIR / "gigaam"))
        _asr.eval()
        STATUS["asr"] = "ready"
    return _asr


def _ctc_confidence(model, wav_path: str) -> float | None:
    """FR-008: confidence = mean probability of the recognised (non-blank) CTC tokens, 0..1."""
    import torch
    try:
        with torch.inference_mode():
            wav, length = model.prepare_wav(wav_path)
            encoded, encoded_len = model.forward(wav, length)
            logits = model.head(encoded)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            if logits.dim() == 3 and logits.shape[1] != encoded.shape[-1] and logits.shape[-1] < logits.shape[1]:
                pass
            logp = logits.float()
            if logp.max() > 0:  # not log-probs yet
                logp = torch.log_softmax(logp, dim=-1)
            probs = logp.exp()[0]  # GigaAM CTCHead returns (B, T, V) log-probs
            vocab = getattr(getattr(model, "decoding", None), "blank_id", None)
            if vocab is not None and probs.shape[-1] != vocab + 1 and probs.shape[0] == vocab + 1:
                probs = probs.T
            pmax, idx = probs.max(dim=-1)
            blank = probs.shape[-1] - 1
            mask = idx != blank
            if int(mask.sum()) == 0:
                return 0.0
            return float(pmax[mask].mean())
    except Exception as exc:  # noqa: BLE001
        log.warning("confidence failed: %s", exc)
        return None


def transcribe(src: Path) -> dict:
    """Any audio (webm/ogg/wav) -> {text, confidence, speech, duration, wav}."""
    t0 = time.perf_counter()
    wav_path = Path(str(src) + ".16k.wav")
    ffmpeg_to_wav(src, wav_path)
    audio, sr = read_wav(wav_path)
    dur = audio.size / sr
    if not speech_present(audio, sr):
        return {"text": "", "confidence": None, "speech": False, "duration": dur, "wav": str(wav_path),
                "seconds": round(time.perf_counter() - t0, 2)}
    with _lock_asr:
        model = _load_asr()
        res = model.transcribe(str(wav_path))
        if isinstance(res, dict):
            res = res.get("e2e") or next(iter(res.values()))
        text = getattr(res, "text", res)
        text = str(text or "").strip()
        conf = _ctc_confidence(model, str(wav_path))
    if conf is None:
        conf = 0.95 if text else 0.0
    return {"text": text, "confidence": round(conf, 3), "speech": True, "duration": dur, "wav": str(wav_path),
            "seconds": round(time.perf_counter() - t0, 2)}


# ------------------------------------------------------------------ TTS
_UNITS = {"тыс.": "тысяч", "тыс": "тысяч", "руб.": "рублей", "₽": "рублей", "%": " процентов", "№": "номер "}
_LAT = {"1С": "один эс", "1C": "один эс", "HR": "эйч ар", "AI": "эй ай", "RAG": "раг", "CRM": "си ар эм", "ДМС": "дэ эм эс",
        "HireOS": "хайр о эс", "IT": "ай ти", "SQL": "эс кью эль", "Excel": "эксель", "Word": "ворд"}


def normalize_for_tts(text: str) -> str:
    from num2words import num2words
    t = re.sub(r"\[тема:[^\]]*\]\s*", "", str(text))
    t = re.sub(r"[*_#`»«\"]", "", t)
    for k, v in _LAT.items():
        t = re.sub(rf"(?<![\w]){re.escape(k)}(?![\w])", v, t)
    for k, v in _UNITS.items():
        t = t.replace(k, " " + v)
    t = re.sub(r"(\d+)\s*[–-]\s*(\d+)", r"от \1 до \2", t)
    t = re.sub(r"\d+", lambda m: num2words(int(m.group()), lang="ru") if len(m.group()) < 10 else m.group(), t)
    t = re.sub(r"[A-Za-z]+", lambda m: m.group() if len(m.group()) < 2 else m.group(), t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _load_tts():
    global _tts
    if _tts is None:
        import torch
        torch.set_num_threads(_threads)
        STATUS["tts"] = "loading"
        p = MODELS_DIR / "silero" / Path(TTS_URL).name
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(TTS_URL, tmp)
            tmp.rename(p)
        imp = torch.package.PackageImporter(str(p))
        _tts = imp.load_pickle("tts_models", "model")
        _tts.to(torch.device("cpu"))
        STATUS["tts"] = "ready"
    return _tts


def _chunks(text: str, limit: int = 800) -> list[str]:
    parts, cur = [], ""
    for s in re.split(r"(?<=[.!?…])\s+", text):
        if len(cur) + len(s) + 1 > limit and cur:
            parts.append(cur); cur = s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        parts.append(cur)
    return [p for p in parts if re.search(r"[а-яА-ЯёЁ]", p)]


def synthesize(text: str, out: Path) -> dict:
    t0 = time.perf_counter()
    clean = normalize_for_tts(text)
    pieces = []
    with _lock_tts:
        model = _load_tts()
        for ch in _chunks(clean):
            try:
                a = model.apply_tts(text=ch, speaker=TTS_SPEAKER, sample_rate=TTS_SR)
                pieces.append(a.numpy()); pieces.append(np.zeros(int(TTS_SR * 0.25), dtype=np.float32))
            except Exception as exc:  # noqa: BLE001
                log.warning("tts chunk failed: %s (%r)", exc, ch[:80])
    audio = np.concatenate(pieces) if pieces else np.zeros(int(TTS_SR * 0.3), dtype=np.float32)
    write_wav(out, audio, TTS_SR)
    return {"path": str(out), "duration": audio.size / TTS_SR, "seconds": round(time.perf_counter() - t0, 2), "text": clean}


def warmup() -> None:
    try:
        _load_tts()
    except Exception as exc:  # noqa: BLE001
        STATUS["tts"] = f"error: {exc}"
    try:
        _load_asr()
    except Exception as exc:  # noqa: BLE001
        STATUS["asr"] = f"error: {exc}"
