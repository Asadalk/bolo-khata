"""POST /api/vision — photo (+ spoken or typed question) -> OCR -> short spoken-style explanation.

Include in app/main.py with:
    from .routes_vision import router as vision_router
    app.include_router(vision_router)

multipart fields:
  image     (required) photo from the camera / gallery
  audio     (optional) recorded question; STT decides the language (same rule as /api/turn)
  question  (optional) typed question (used when no audio)
  lang      (optional) BCP-47 like "hi-IN"; used for typed questions / no question
  history   (optional) JSON list of {role, content}
returns {ocr_text, ocr_lines, question, answer_text, chunks, lang, providers, timings}
The browser speaks `chunks` through the existing /api/tts, in order.
"""
import re
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from . import llm, stt, vision

router = APIRouter()

# same as main.split_sentences (copied, not imported, so main.py can import this module)
_SENT_END = re.compile(r"(?<=[.!?।॥])\s+")


def split_sentences(text: str, min_len: int = 25) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in parts:
        buf = f"{buf} {p}".strip()
        if len(buf) >= min_len:
            chunks.append(buf)
            buf = ""
    if buf:
        if chunks and len(buf) < min_len:
            chunks[-1] += " " + buf
        else:
            chunks.append(buf)
    return chunks or [text]


_HINGLISH = re.compile(r"\b(kya|hai|ye|yeh|likha|kaise|kitna|kitne|mein|kaun|batao|bataiye|"
                       r"samjhao|kab|ka|ki|ke|kaha|kahan|nahi|dawai|dawa)\b", re.I)


def _typed_lang(question: str, lang: str) -> str:
    if lang:
        return lang
    g = vision.guess_lang(question)
    if g:
        return g
    if question.strip():
        return "hi-IN" if _HINGLISH.search(question) else "en-IN"
    return "hi-IN"


# ---------------- scan MRP -> khata ----------------
_KHATA_CMD = re.compile(r"(खाते|खाता|डाल|लिख|जोड़|उधार|khate|khata|daal|dal do|likh|jod|udhaar|udhar|add to|account|"
                        r"put on|credit)", re.I)
_PRICE_PATTERNS = [
    r"(?:mrp|m\.r\.p)[^\d₹]{0,12}(?:₹|rs\.?|inr)?\s*(\d+(?:[.,]\d{1,2})?)",
    r"₹\s*(\d+(?:[.,]\d{1,2})?)",
    r"(?:rs\.?|inr)\s*(\d+(?:[.,]\d{1,2})?)",
    r"(?:price|दाम|मूल्य|कीमत|रेट|rate)[^\d]{0,8}(\d+(?:[.,]\d{1,2})?)",
]


def extract_price(ocr_text: str):
    """MRP from OCR text, in CODE (never the LLM). -> (Decimal amount, matched line) or (None, None)."""
    from decimal import Decimal
    for pat in _PRICE_PATTERNS:
        for line in ocr_text.splitlines():
            m = re.search(pat, line, re.I)
            if m:
                return Decimal(m.group(1).replace(",", ".")), line.strip()
    return None, None


def product_name(ocr_text: str) -> str:
    """First OCR line that looks like a name (letters, not a price/weight/date line)."""
    for line in ocr_text.splitlines():
        l = line.strip()
        if len(l) >= 3 and sum(c.isalpha() for c in l) >= 3 and not re.search(
                r"(mrp|₹|rs\.?\s*\d|price|net|wt|weight|exp|mfg|best before|batch|incl)", l, re.I):
            return l[:40]
    return ""


def _khata_from_photo(res: dict, question: str, lang: str, shop: str):
    """If the spoken question is a khata command, add the product's MRP to that customer's account."""
    from . import rules, tools as T
    q = rules.fix_asr(question or "")
    name = rules._name(q)
    if not name or not _KHATA_CMD.search(q):
        return None
    spoken = rules._amount(q)
    text = res.get("text", "")
    price, line = extract_price(text)
    amount = spoken if isinstance(spoken, (int, float)) or (spoken not in (None, "ambiguous")) else price
    prod = product_name(text)
    en = lang == "en-IN"
    if amount is None:
        msg = ("I could not read the price clearly. Take a closer photo of the MRP, or say the amount."
               if en else "दाम साफ़ नहीं दिखा। MRP की पास से फोटो लीजिए, या दाम बोल दीजिए।")
        return {"tool": None, "answer": msg}
    args = {"person": name, "kind": "credit", "amount": float(amount), "note": f"{prod} (photo)".strip()}
    result = T.run("ledger_add", args, shop=shop)
    head = (f"{prod}, MRP {rules._r(amount)} rupees. " if en else f"{prod}, MRP {rules._r(amount)} रुपये। ") if prod else ""
    return {"tool": {"name": "ledger_add", "args": args, "result": result, "price_line": line},
            "answer": head + rules.reply("ledger_add", args, result, lang)}


def _offline_read(res: dict, lang: str) -> str:
    text = res.get("text", "").strip()
    en = lang == "en-IN"
    if not text:
        return "I can't see any text. Take a closer, steadier photo." if en else "कोई लिखावट नहीं दिखी। पास से, स्थिर फोटो लीजिए।"
    price, _ = extract_price(text)
    prod = product_name(text)
    lines = [l.strip() for l in text.splitlines() if l.strip()][:4]
    head = ""
    if price is not None:
        head = (f"{prod + ', ' if prod else ''}price {price.normalize():f} rupees. " if en else
                f"{prod + ', ' if prod else ''}दाम {price.normalize():f} रुपये। ")
    return head + ("It says: " if en else "इसमें लिखा है: ") + ". ".join(lines) + "."


@router.get("/api/vision/health")
def vision_health():
    return vision.health()


@router.post("/api/vision")
def vision_turn(image: UploadFile = File(...), audio: UploadFile | None = File(None),
                question: str = Form(""), lang: str = Form(""), history: str = Form("[]"),
                shop: str = Form("demo")):
    t0 = time.perf_counter()
    raw = image.file.read()
    if not raw:
        raise HTTPException(400, "empty image")
    try:
        img = vision.downscale(raw)
    except Exception as e:
        raise HTTPException(400, f"cannot read image: {e}")
    t_prep = time.perf_counter()

    # Question: spoken (STT picks the language) or typed.
    stt_provider, t_stt = None, 0.0
    if audio is not None:
        data = audio.file.read()
        if data:
            ts = time.perf_counter()
            try:
                heard = stt.transcribe(data, audio.filename or "audio.webm")
            except RuntimeError as e:
                raise HTTPException(502, str(e))
            t_stt = time.perf_counter() - ts
            question, stt_provider = heard["text"], heard["provider"]
            lang = heard["lang"] or lang or "hi-IN"
    lang = _typed_lang(question, lang) if not stt_provider else lang

    to = time.perf_counter()
    try:
        res = vision.ocr(img)
    except RuntimeError as e:
        raise HTTPException(503, str(e))
    t_ocr = time.perf_counter() - to

    tl = time.perf_counter()
    khata = _khata_from_photo(res, question, lang, shop)
    if khata:  # "Ramesh ke khate mein daal do" + product photo -> MRP added by code
        reply = {"text": khata["answer"], "provider": "khata-rules"}
    elif not llm.available():  # offline mode: read out what is written (no AI needed)
        reply = {"text": _offline_read(res, lang), "provider": "offline-rules"}
    else:
        try:
            reply = vision.explain(res, question, lang, vision.parse_history(history))
        except RuntimeError as e:
            raise HTTPException(502, str(e))
    t_llm = time.perf_counter() - tl

    return {
        "ocr_text": res.get("text", ""),
        "ocr_lines": vision.compact_lines(res),
        "question": question,
        "answer_text": reply["text"],
        "chunks": split_sentences(reply["text"]),
        "lang": lang,
        "khata": (khata or {}).get("tool"),
        "providers": {"stt": stt_provider, "llm": reply["provider"], "ocr": "IndicPhotoOCR-2.0"},
        "timings": {"prep": round(t_prep - t0, 2), "stt": round(t_stt, 2), "ocr": round(t_ocr, 2),
                    "ocr_model": res.get("timings", {}), "llm": round(t_llm, 2),
                    "total": round(time.perf_counter() - t0, 2)},
    }
