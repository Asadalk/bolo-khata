"""Text-to-speech with a provider fallback chain.

speak(text, lang) -> {"audio_b64": str|None, "mime", "provider"}
If every provider fails, audio_b64 is None and the browser speaks the text itself.
"""
import logging

import httpx

from .config import env, order, DEFAULT_TTS_ORDER

log = logging.getLogger("tts")

SARVAM_LANGS = {"hi-IN", "en-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN",
                "mr-IN", "gu-IN", "pa-IN", "od-IN"}


def _sarvam(text: str, lang: str) -> dict:
    key = env("SARVAM_API_KEY")
    if not key:
        raise RuntimeError("no SARVAM_API_KEY")
    if lang not in SARVAM_LANGS:
        lang = "hi-IN"
    r = httpx.post(
        "https://api.sarvam.ai/text-to-speech",
        headers={"api-subscription-key": key},
        json={
            "text": text[:1500],
            "target_language_code": lang,
            "model": env("SARVAM_TTS_MODEL", "bulbul:v3"),
            "speaker": env("SARVAM_TTS_SPEAKER", "priya"),
        },
        timeout=httpx.Timeout(float(env("SARVAM_TTS_TIMEOUT", "8")), connect=2.0),
    )
    r.raise_for_status()
    return {"audio_b64": r.json()["audios"][0], "mime": "audio/wav"}


def _wav_b64(audio, sr: int) -> str:
    import base64
    import io
    import wave

    import numpy as np

    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return base64.b64encode(buf.getvalue()).decode()


# Kokoro-82M: tiny + very fast, Apache-2.0, but only Hindi and English among Indian languages.
_kokoro = {}
_kokoro_lock = __import__("threading").Lock()  # espeak phonemizer is not thread-safe
KOKORO = {"hi-IN": ("h", "KOKORO_HI_VOICE", "hf_alpha"), "en-IN": ("b", "KOKORO_EN_VOICE", "bf_emma")}


def _kokoro_tts(text: str, lang: str) -> dict:
    if lang not in KOKORO:
        raise RuntimeError(f"kokoro has no {lang}")
    import numpy as np
    from kokoro import KPipeline

    code, voice_env, voice_default = KOKORO[lang]
    with _kokoro_lock:
        if code not in _kokoro:
            _kokoro[code] = KPipeline(lang_code=code, repo_id="hexgrad/Kokoro-82M", device=_device())
        parts = [a for _, _, a in _kokoro[code](text, voice=env(voice_env, voice_default))]
    if not parts:
        raise RuntimeError("kokoro produced no audio")
    audio = np.concatenate([p.cpu().numpy() if hasattr(p, "cpu") else p for p in parts])
    return {"audio_b64": _wav_b64(audio, 24000), "mime": "audio/wav"}


# AI4Bharat Indic Parler-TTS: 21 Indian languages, local, Apache-2.0 (gated: needs HF_TOKEN).
# Voice is steered by a text description; named speakers are from the model card.
def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() and env("TTS_DEVICE", "auto") != "cpu" else "cpu"


PARLER_SPEAKER = {
    "hi-IN": "Divya", "en-IN": "Mary", "bn-IN": "Aditi", "ta-IN": "Jaya", "te-IN": "Lalitha",
    "kn-IN": "Anu", "ml-IN": "Anjali", "mr-IN": "Sunita", "gu-IN": "Neha", "pa-IN": "Gurpreet",
    "od-IN": "Debjani",
}
_parler = {}


def _parler_tts(text: str, lang: str) -> dict:
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    if not _parler:
        repo = "ai4bharat/indic-parler-tts"
        tok = env("HF_TOKEN") or None
        model = ParlerTTSForConditionalGeneration.from_pretrained(repo, token=tok).to(_device()).eval()
        _parler.update(model=model, tok=AutoTokenizer.from_pretrained(repo, token=tok),
                       desc_tok=AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path))
    m, tok, desc_tok = _parler["model"], _parler["tok"], _parler["desc_tok"]
    speaker = PARLER_SPEAKER.get(lang, "Divya")
    desc = (f"{speaker}'s voice is clear and friendly, speaking at a moderate pace, "
            "with a very close recording that has no background noise.")
    d = desc_tok(desc, return_tensors="pt").to(_device())
    p = tok(text, return_tensors="pt").to(_device())
    with torch.inference_mode():
        audio = m.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                           prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
    return {"audio_b64": _wav_b64(audio.float().cpu().numpy().squeeze(), m.config.sampling_rate),
            "mime": "audio/wav"}


PROVIDERS = {"sarvam": _sarvam, "kokoro": _kokoro_tts, "parler": _parler_tts}


def _to_mp3(out: dict) -> dict:
    """WAV is ~48 KB per second of speech; MP3 at 48 kbit/s is ~6 KB. Over a phone network / tunnel that is
    the difference between hearing the reply now or in 2-3 s. Falls back to WAV if encoding fails."""
    if env("TTS_FORMAT", "mp3") != "mp3" or out.get("mime") != "audio/wav" or not out.get("audio_b64"):
        return out
    try:
        import base64
        import io

        import av

        src = av.open(io.BytesIO(base64.b64decode(out["audio_b64"])), format="wav")
        dst_buf = io.BytesIO()
        dst = av.open(dst_buf, mode="w", format="mp3")
        stream = dst.add_stream("libmp3lame", rate=src.streams.audio[0].rate)
        stream.bit_rate = 48000
        stream.layout = "mono"
        for frame in src.decode(audio=0):
            frame.pts = None
            for pkt in stream.encode(frame):
                dst.mux(pkt)
        for pkt in stream.encode(None):
            dst.mux(pkt)
        dst.close()
        src.close()
        return {**out, "audio_b64": base64.b64encode(dst_buf.getvalue()).decode(), "mime": "audio/mpeg"}
    except Exception as e:
        log.warning("mp3 encode failed, sending wav: %s", e)
        return out


def speak(text: str, lang: str) -> dict:
    for name in order("TTS_ORDER", DEFAULT_TTS_ORDER):
        try:
            out = _to_mp3(PROVIDERS[name](text, lang))
            out["provider"] = name
            return out
        except Exception as e:
            log.warning("TTS %s failed: %s", name, e)
    return {"audio_b64": None, "mime": None, "provider": "browser"}
