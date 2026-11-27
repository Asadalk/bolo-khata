"""Speech-to-text with a provider fallback chain.

transcribe(audio_bytes, filename) -> {"text", "lang", "provider"}
lang is a BCP-47 code like "hi-IN" / "en-IN" when known, else "".
"""
import io
import re
import logging

import httpx
from pathlib import Path

from .config import ROOT, env, order, DEFAULT_STT_ORDER

log = logging.getLogger("stt")
_local_model = None


def _sarvam(audio: bytes, filename: str, lang_hint: str = "") -> dict:
    key = env("SARVAM_API_KEY")
    if not key:
        raise RuntimeError("no SARVAM_API_KEY")
    r = httpx.post(
        "https://api.sarvam.ai/speech-to-text",
        headers={"api-subscription-key": key},
        files={"file": (filename, audio)},
        data={"model": env("SARVAM_STT_MODEL", "saarika:v2.5"), "language_code": lang_hint or "unknown"},
        timeout=60,
    )
    r.raise_for_status()
    j = r.json()
    return {"text": j.get("transcript", ""), "lang": _clean_lang(j.get("language_code")) or lang_hint}


def _groq(audio: bytes, filename: str, lang_hint: str = "") -> dict:
    key = env("GROQ_API_KEY")
    if not key:
        raise RuntimeError("no GROQ_API_KEY")
    from groq import Groq

    res = Groq(api_key=key).audio.transcriptions.create(
        file=(filename, audio),
        model=env("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
        response_format="verbose_json",
    )
    lang = getattr(res, "language", "") or ""
    return {"text": res.text, "lang": _whisper_lang(lang)}


def _threads() -> int:
    """Too many threads make CPU decoding SLOWER (they fight); a laptop has 4-8 cores anyway."""
    from .config import cpu_budget
    return int(env("WHISPER_THREADS") or cpu_budget())


_hi_model = None
HI_MODEL_DIR = ROOT / "models" / "whisper" / "hindi-small-ct2"   # vasista22/whisper-hindi-small, int8


def _local(audio: bytes, filename: str, lang_hint: str = "") -> dict:
    """On-device speech-to-text.
    GPU: Whisper large-v3 (fine for Hindi). CPU (laptop / keyless Docker): Whisper-small for language detection and
    non-Hindi speech, plus a Hindi fine-tune of Whisper-small (IIT Madras, vasista22/whisper-hindi-small) for Hindi -
    same size and speed, ~15x fewer errors on shop sentences in our tests."""
    global _local_model, _hi_model
    from faster_whisper import WhisperModel, decode_audio

    import ctranslate2
    gpu = env("WHISPER_DEVICE", "auto") != "cpu" and ctranslate2.get_cuda_device_count() > 0
    if _local_model is None:
        model = env("LOCAL_WHISPER_MODEL") or ("large-v3" if gpu else "small")
        _local_model = WhisperModel(
            model, device="cuda" if gpu else "cpu", compute_type="float16" if gpu else "int8",
            download_root=str(Path(env("WHISPER_DIR") or ROOT / "models" / "whisper")), cpu_threads=_threads(),
        )
        log.info("local Whisper %s on %s", model, "cuda" if gpu else "cpu")
    hi_dir = Path(env("LOCAL_WHISPER_HI_MODEL") or HI_MODEL_DIR)
    if _hi_model is None and not gpu and hi_dir.exists() and env("LOCAL_WHISPER_HI", "1") != "0":
        _hi_model = WhisperModel(str(hi_dir), device="cpu", compute_type="int8", cpu_threads=_threads())
        log.info("local Hindi Whisper %s on cpu", hi_dir.name)

    hint = (lang_hint or "")[:2] if re.fullmatch(r"[a-z]{2,3}-IN", lang_hint or "") else None
    # Prime Whisper with the shop's vocabulary so it spells khata words right.
    prompt = env("WHISPER_PROMPT", "रमेश को पाँच सौ रुपये उधार लिख दो। सुरेश ने दो सौ रुपये लौटा दिए, जमा कर लो। "
                                   "कितना बाकी है? हिसाब, खाता, हज़ार, गलत हो गया, हाँ, नहीं।")
    model, lang = _local_model, hint
    if _hi_model is not None:
        if lang is None:  # quick language check with the general model (encoder only)
            try:
                lang, prob, _ = _local_model.detect_language(decode_audio(io.BytesIO(audio)))
            except Exception:
                lang = None
        if lang == "hi":
            model = _hi_model
    # the Hindi vocabulary prompt helps Hindi but makes English decoding retry (slow): only for Hindi / unknown
    use_prompt = prompt if lang in (None, "hi") else None
    segments, info = model.transcribe(io.BytesIO(audio), vad_filter=True, language=lang,
                                      initial_prompt=use_prompt or None)
    text = " ".join(s.text.strip() for s in segments)
    return {"text": text, "lang": _whisper_lang(info.language), "model": "hindi-small" if model is _hi_model else "base"}


_WHISPER_NAMES = {"hindi": "hi", "english": "en", "tamil": "ta", "telugu": "te", "bengali": "bn",
                  "marathi": "mr", "gujarati": "gu", "kannada": "kn", "malayalam": "ml",
                  "punjabi": "pa", "odia": "or", "urdu": "ur"}


def _whisper_lang(lang: str) -> str:
    lang = (lang or "").lower()
    code = _WHISPER_NAMES.get(lang, lang)
    return f"{code}-IN" if code else ""


def _clean_lang(code) -> str:
    """Only pass through real codes like 'hi-IN'; 'unknown'/None/garbage -> ''."""
    import re
    return code if isinstance(code, str) and re.fullmatch(r"[a-z]{2,3}-IN", code) else ""


PROVIDERS = {"sarvam": _sarvam, "groq": _groq, "local": _local}


_SCRIPTS = [("hi", "\u0900", "\u097F"), ("bn", "\u0980", "\u09FF"), ("pa", "\u0A00", "\u0A7F"),
            ("gu", "\u0A80", "\u0AFF"), ("od", "\u0B00", "\u0B7F"), ("ta", "\u0B80", "\u0BFF"),
            ("te", "\u0C00", "\u0C7F"), ("kn", "\u0C80", "\u0CFF"), ("ml", "\u0D00", "\u0D7F")]


def _fix_lang(text: str, lang: str) -> str:
    """Trust the transcript's SCRIPT over the engine's language label (Whisper calls Hindi 'ur';
    unsupported codes would drop the reply-language rule and the bot answers in English)."""
    counts = {}
    for ch in text:
        for code, lo, hi_ in _SCRIPTS:
            if lo <= ch <= hi_:
                counts[code] = counts.get(code, 0) + 1
    latin = sum(ch.isascii() and ch.isalpha() for ch in text)
    if counts:
        code = max(counts, key=counts.get)
        if code == "hi" and lang in ("mr-IN", "hi-IN"):  # Marathi and Hindi share Devanagari
            return lang
        if counts[code] >= latin:
            return f"{code}-IN"
    if latin and lang not in ("en-IN", "hi-IN"):
        return "en-IN"
    return lang


def _chain(audio: bytes, filename: str, lang_hint: str, names: list[str]) -> dict:
    errors = []
    for name in names:
        try:
            out = PROVIDERS[name](audio, filename, lang_hint)
            out["provider"] = name
            out["lang"] = _fix_lang(out.get("text", ""), out.get("lang", ""))
            return out
        except Exception as e:  # fall through to next provider
            log.warning("STT %s failed: %s", name, e)
            errors.append(f"{name}: {e}")
    raise RuntimeError("all STT providers failed: " + " | ".join(errors))


_pool = None


def transcribe(audio: bytes, filename: str = "audio.webm", lang_hint: str = "") -> dict:
    """lang_hint (e.g. 'hi-IN') pins the language. Use it for very short clips ("haan"), where
    auto-detection guesses wildly (a short Hindi "haan" came back as Kannada).

    Hedged request: the cloud STT normally answers in ~0.6 s but sometimes stalls 8-11 s. If it hasn't
    answered within STT_HEDGE_SEC, local Whisper (warm on the GPU, ~0.5 s) starts too and the first
    good result wins (cloud still preferred when it is quick)."""
    global _pool
    names = order("STT_ORDER", DEFAULT_STT_ORDER)
    hedge = float(env("STT_HEDGE_SEC", "1.5"))
    if not names or names[0] == "local" or "local" not in names or hedge <= 0:
        return _chain(audio, filename, lang_hint, names)
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    _pool = _pool or ThreadPoolExecutor(max_workers=8)
    cloud = _pool.submit(_chain, audio, filename, lang_hint, [n for n in names if n != "local"])
    done, _ = wait([cloud], timeout=hedge)
    if done and not cloud.exception():
        return cloud.result()
    local = _pool.submit(_chain, audio, filename, lang_hint, ["local"])
    pending = {cloud, local}
    while pending:
        done, pending = wait(pending, return_when=FIRST_COMPLETED)
        for f in done:
            if not f.exception():
                out = f.result()
                if f is local:
                    log.info("STT hedge: local Whisper won (cloud slow)")
                return out
    raise RuntimeError(f"all STT providers failed: {cloud.exception()} | {local.exception()}")


def warm_local():
    """Load local Whisper at boot so the hedge is ready (~3 GB VRAM)."""
    try:
        import numpy as np
        import io, wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.zeros(8000)).astype("<i2").tobytes())
        _local(buf.getvalue(), "warm.wav")
        log.info("local Whisper warm")
    except Exception as e:
        log.warning("local Whisper warm-up failed: %s", e)
