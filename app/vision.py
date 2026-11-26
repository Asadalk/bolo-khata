"""Camera -> OCR -> spoken explanation.

ocr(image_bytes)                         -> OCR service result (IndicPhotoOCR 2.0 on :8795, ./env-ocr)
explain(ocr_result, question, lang, hist) -> {"text", "provider"} via the existing llm.chat chain

The OCR model runs in its own env (vision/ocr_service.py) so its packages (ultralytics, timm,
pytorch-lightning, ...) never touch ./env. This module only needs httpx + Pillow.
"""
import io
import json
import logging
import re

import httpx

from . import llm
from .config import LANG_NAMES, env

log = logging.getLogger("vision")

OCR_URL = env("OCR_URL", "http://127.0.0.1:8795")
OCR_TIMEOUT = float(env("OCR_TIMEOUT", "30"))
UPLOAD_MAX_SIDE = int(env("OCR_UPLOAD_MAX_SIDE", "1920"))  # detector runs at 1920 px anyway
MAX_OCR_CHARS = 2500  # keep the LLM prompt small; a bill/medicine strip fits easily


def downscale(data: bytes, max_side: int = UPLOAD_MAX_SIDE) -> bytes:
    """Apply EXIF rotation and shrink big phone photos (12 MP+) before shipping them to OCR."""
    try:
        from PIL import Image, ImageOps
    except ImportError:  # Pillow missing: the OCR service downsizes too
        return data
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.LANCZOS)
    out = io.BytesIO()
    img.save(out, "JPEG", quality=92)
    return out.getvalue()


def ocr(image: bytes, filename: str = "image.jpg") -> dict:
    try:
        r = httpx.post(f"{OCR_URL}/ocr", files={"image": (filename, image, "image/jpeg")},
                       timeout=httpx.Timeout(OCR_TIMEOUT, connect=2.0))
    except httpx.HTTPError as e:
        raise RuntimeError(f"OCR service unreachable at {OCR_URL} ({e}); run scripts/ocr.sh start")
    if r.status_code != 200:
        raise RuntimeError(f"OCR service error {r.status_code}: {r.text[:200]}")
    return r.json()


def health() -> dict:
    try:
        return httpx.get(f"{OCR_URL}/health", timeout=2).json()
    except Exception as e:
        return {"ok": False, "error": str(e)}


def ocr_text_for_llm(res: dict, low_conf: float = 0.5) -> str:
    """One OCR line per row, tagged with the detected script; unsure words marked with (?)."""
    rows = []
    for ln in res.get("lines", []):
        words = [w["text"] + ("(?)" if w.get("conf", 1) < low_conf else "") for w in ln["words"]]
        rows.append(f"[{ln.get('script', '?')}] " + " ".join(words))
    text = "\n".join(rows)
    return text[:MAX_OCR_CHARS] + (" …(more text cut)" if len(text) > MAX_OCR_CHARS else "")


VISION_PROMPT = (
    "You are a voice assistant for people in India. The user pointed their phone camera at "
    "something (a medicine strip, bill, ration card, form, signboard, notice...) and asks about it. "
    "Below is the OCR text read from the photo by a scene-text OCR system, one detected line per row, "
    "with the script in brackets; words marked (?) were read with low confidence. OCR text can have "
    "spelling errors and words can be out of order.\n"
    "Rules: Use ONLY what is in the OCR text. Never invent names, numbers, amounts, dates, doses or "
    "phone numbers that are not in it. If something the user asks about is missing or unclear, say "
    "plainly that you cannot read it clearly and suggest taking a closer, steadier photo. "
    "If there is no useful text, say so. Read out important numbers exactly as written. "
    "For medicines, say ONLY what is printed (name, strength, dates); do NOT add what the medicine is "
    "used for or how to take it unless that is printed; for that, suggest asking a doctor or pharmacist. "
    "Use everyday words people actually say (Hindi: 'एक्सपायरी डेट', 'बनने की तारीख', 'बिल', 'नंबर'), "
    "not rare formal words. "
    "Your reply is spoken aloud: 2-4 short sentences, no markdown, no lists, no emojis."
)

DEFAULT_QUESTION = {
    "hi-IN": "इसमें क्या लिखा है? आसान भाषा में समझाइए।",
    "en-IN": "What is written here? Explain it simply.",
}


def system_for_vision(lang: str) -> str:
    name = LANG_NAMES.get(lang)
    return VISION_PROMPT + (f" The user speaks {name}. Reply ONLY in {name}, even if the OCR "
                            f"text is in another language (translate/explain it)." if name else "")


def explain(res: dict, question: str, lang: str, history: list | None = None) -> dict:
    question = (question or "").strip() or DEFAULT_QUESTION.get(lang, DEFAULT_QUESTION["hi-IN"])
    text = ocr_text_for_llm(res)
    user = (f"OCR text from the photo:\n<<<\n{text or '(no text detected)'}\n>>>\n\n"
            f"User's question: {question}")
    hist = [m for m in (history or [])[-6:] if m.get("role") in ("user", "assistant")]
    return llm.chat(hist + [{"role": "user", "content": user}], system_for_vision(lang))


_SCRIPT_LANG = [  # Unicode block -> lang, for typed questions without an explicit lang
    (r"[ऀ-ॿ]", "hi-IN"), (r"[ঀ-৿]", "bn-IN"), (r"[਀-੿]", "pa-IN"),
    (r"[઀-૿]", "gu-IN"), (r"[଀-୿]", "od-IN"), (r"[஀-௿]", "ta-IN"),
    (r"[ఀ-౿]", "te-IN"), (r"[ಀ-೿]", "kn-IN"), (r"[ഀ-ൿ]", "ml-IN"),
]


def guess_lang(text: str) -> str:
    for pat, lang in _SCRIPT_LANG:
        if re.search(pat, text or ""):
            return lang
    return ""


def compact_lines(res: dict) -> list[dict]:
    """OCR lines without per-word detail, for the API response."""
    return [{"text": l["text"], "script": l.get("script"), "lang": l.get("lang"),
             "conf": l.get("conf"), "bbox": l.get("bbox")} for l in res.get("lines", [])]


def parse_history(history: str) -> list:
    try:
        h = json.loads(history or "[]")
        return h if isinstance(h, list) else []
    except ValueError:
        return []
