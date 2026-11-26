"""Voice loop server.

POST /api/turn  audio -> {transcript, lang, reply, chunks, tools}  (STT + LLM + tools)
POST /api/turn_stream  NDJSON: heard -> [tool...] -> chunk... -> done (tools run before the answer)
POST /api/tts   {text, lang} -> {audio_b64, mime, provider}      (one sentence)

The browser fires /api/tts for every chunk at once and plays them in order, so the
first sentence starts playing while later ones are still being synthesised.
Endpoints are plain `def` (not async) so FastAPI runs the blocking API calls in a
thread pool and parallel TTS requests really run in parallel.

Run:  ./env/bin/uvicorn app.main:app --host 127.0.0.1 --port 8791
"""
import json
import mimetypes
import logging
import re
import time

import secrets

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import llm, rules, stt, tts
from .knowledge import facts_block, unlisted_numbers
from .config import ROOT, TOOLS_ENABLED, env, system_for, DEFAULT_STT_ORDER, DEFAULT_TTS_ORDER

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="voice-hackathon")

from .routes_vision import router as vision_router  # noqa: E402  camera -> OCR -> spoken answer

app.include_router(vision_router)


@app.on_event("startup")
def _warm_local_models():
    """Load local TTS in the background at boot so the first user doesn't pay the load time."""
    import threading

    def warm():
        for lang in ("hi-IN", "en-IN"):
            try:
                tts.PROVIDERS["kokoro"]("नमस्ते" if lang == "hi-IN" else "Hello", lang)
            except Exception as e:  # warming is best-effort
                logging.warning("warmup kokoro %s failed: %s", lang, e)
        logging.info("local TTS warm")

    if "kokoro" in env("TTS_ORDER", DEFAULT_TTS_ORDER):
        threading.Thread(target=warm, daemon=True).start()
    if "local" in env("STT_ORDER", DEFAULT_STT_ORDER):  # hedge partner for slow cloud STT
        threading.Thread(target=stt.warm_local, daemon=True).start()

# Access key for public tunnels: open https://<tunnel>/?key=<DEMO_KEY> once; a cookie remembers it.
# Empty DEMO_KEY = no protection (fine on localhost).
_DEMO_KEY = env("DEMO_KEY")


@app.middleware("http")
async def require_key(request: Request, call_next):
    if not _DEMO_KEY or request.url.path == "/api/health":
        return await call_next(request)
    given = request.query_params.get("key") or request.cookies.get("demo_key") or ""
    if not secrets.compare_digest(given, _DEMO_KEY):
        return PlainTextResponse("Access key required.", status_code=401)
    resp = await call_next(request)
    if request.query_params.get("key"):
        resp.set_cookie("demo_key", _DEMO_KEY, max_age=7 * 86400, httponly=True, secure=True,
                        samesite="lax")
    return resp

_SENT_END = re.compile(r"(?<=[.!?।॥])\s+")


def split_sentences(text: str, min_len: int = 25) -> list[str]:
    """Split into speakable chunks; glue very short pieces onto the next one."""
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


@app.get("/api/health")
def health():
    return {"ok": True}


# ---------- grounded facts ----------
# Numbers/portals come from knowledge/*.json, never from model memory (see knowledge/INTEGRATION.md).
SAFE_LINE = {
    "hi-IN": "सही नंबर के लिए कृपया आधिकारिक वेबसाइट देखें।",
    "en-IN": "Please check the official website for the correct number.",
}


def _grounded_system(hist: list[dict], transcript: str, lang: str) -> tuple[str, str]:
    """System prompt = language/tool rules + facts for this question (vague follow-ups reuse the
    previous user question for lookup)."""
    query = transcript
    if len(transcript) < 30:
        prev = [m["content"] for m in hist[:-1] if m.get("role") == "user"]
        if prev:
            query = prev[-1] + " " + transcript
    facts = facts_block(query, lang)
    return system_for(lang, tools=TOOLS_ENABLED) + facts, facts


def _safe_chunk(chunk: str, facts: str, lang: str, tool_used: bool) -> str | None:
    """Catch helpline-like numbers that are not in this turn's facts. Skipped on tool turns
    (ledger totals are legit numbers not in the facts). Returns replacement, or None to drop."""
    if tool_used:
        return chunk
    bad = unlisted_numbers(chunk, facts)
    if not bad:
        return chunk
    logging.warning("unlisted number(s) %s blocked in reply: %r", bad, chunk[:120])
    return SAFE_LINE.get(lang)  # other languages: drop the sentence rather than speak a wrong number


# ---------- deterministic routing (code decides, not the LLM) ----------
SHORT_CLIP_SEC = 1.6  # below this, pin STT to the previous turn's language


def _route(shop: str, transcript: str):
    """-> (pre_tools, force_tool). A yes/no to a pending ledger entry is executed here in code;
    a ledger-type sentence forces the model to call a tool."""
    from . import tools as T
    if not TOOLS_ENABLED:
        return None, False
    pend = T.pending(shop)
    if pend:
        args = T.confirm_reply(rules.fix_asr(transcript), pend)
        if args:
            return [("ledger_confirm", args, T.run("ledger_confirm", args, shop=shop))], False
    return None, T.ledger_intent(transcript)



def _offline_turn(shop: str, transcript: str, lang: str):
    """No LLM reachable: rule-based khata brain. Returns (tool_events, reply_text)."""
    from . import tools as T
    pre, _ = _route(shop, transcript)
    if pre:
        tool, args, res = pre[0]
    else:
        parsed = rules.parse(transcript) or ("help", {})
        tool, args = parsed
        res = T.run(tool, args, shop=shop) if tool in T.TOOLS else {"ok": True}
    events = [{"name": tool, "args": args, "result": res}] if tool in T.TOOLS else []
    return events, rules.reply(tool, args, res, lang)


@app.get("/api/status")
def status():
    """What is active right now, so the UI can say e.g. 'Sarvam key not set - offline mode'."""
    import shutil
    llms = llm.available()
    keys = {k: bool(env(k)) for k in ("SARVAM_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY")}
    try:
        from .vision import health as ocr_health
        ocr = bool(ocr_health().get("ok"))
    except Exception:
        ocr = False
    return {"mode": "full" if llms else "offline", "llm": llms or ["offline-rules"],
            "stt": [n for n in env("STT_ORDER", DEFAULT_STT_ORDER).split(",")
                    if n == "local" or env(f"{n.strip().upper()}_API_KEY")],
            "tts": [n for n in env("TTS_ORDER", DEFAULT_TTS_ORDER).split(",") if n != "sarvam" or keys["SARVAM_API_KEY"]]
                   + ["browser"],
            "keys_set": keys, "ocr": ocr, "ffmpeg": bool(shutil.which("ffmpeg"))}


@app.post("/api/turn")
def turn(audio: UploadFile = File(...), history: str = Form("[]"), shop: str = Form("demo")):
    t0 = time.perf_counter()
    data = audio.file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    try:
        heard = stt.transcribe(data, audio.filename or "audio.webm")
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    t1 = time.perf_counter()

    if not heard["text"].strip():
        return {"transcript": "", "reply": "", "lang": heard["lang"], "chunks": [], "timings": {}}

    lang = heard["lang"] or "hi-IN"
    hist = json.loads(history)[-10:] + [{"role": "user", "content": heard["text"]}]
    text, provider, tool_events = "", None, []
    system, facts = _grounded_system(hist, heard["text"], lang)
    try:
        for ev in llm.stream_turn(hist, system, use_tools=TOOLS_ENABLED, shop=shop):
            provider = ev["provider"]
            if ev["type"] == "text":
                text += ev["text"]
            else:
                tool_events.append({k: ev[k] for k in ("name", "args", "result")})
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    t2 = time.perf_counter()

    chunks = [c for c in (_safe_chunk(c, facts, lang, bool(tool_events))
                          for c in split_sentences(text.strip())) if c]
    return {
        "transcript": heard["text"],
        "lang": lang,
        "reply": " ".join(chunks),
        "chunks": chunks,
        "tools": tool_events,
        "providers": {"stt": heard["provider"], "llm": provider},
        "timings": {"stt": round(t1 - t0, 2), "llm": round(t2 - t1, 2)},
    }


_SENT_END_INC = re.compile(r"[.!?।॥](?=\s)")
_CLAUSE_END_INC = re.compile(r"[,;:،](?=\s)")


def _pop_chunk(buf: str, first: bool) -> tuple[str | None, str]:
    """Take one speakable chunk off the front of a growing LLM buffer, if one is ready.
    The first chunk may end at a comma (so speech starts sooner); later ones end at sentences."""
    min_len = 12 if first else 25
    for m in _SENT_END_INC.finditer(buf):
        if m.end() >= min_len:
            return buf[: m.end()].strip(), buf[m.end():]
    if first:
        for m in _CLAUSE_END_INC.finditer(buf):
            if m.end() >= 40:
                return buf[: m.end()].strip(), buf[m.end():]
    return None, buf


@app.post("/api/turn_stream")
def turn_stream(audio: UploadFile = File(...), history: str = Form("[]"), shop: str = Form("demo"),
                lang_hint: str = Form(""), dur: float = Form(0.0)):
    """NDJSON stream: {"type":"heard",...} then {"type":"chunk","text"} per sentence, then
    {"type":"done",...}. The browser fires /api/tts for each chunk the moment it arrives."""
    t0 = time.perf_counter()
    data = audio.file.read()
    if not data:
        raise HTTPException(400, "empty audio")
    hint = lang_hint if (0 < dur < SHORT_CLIP_SEC and re.fullmatch(r"[a-z]{2,3}-IN", lang_hint or "")) else ""
    try:
        heard = stt.transcribe(data, audio.filename or "audio.webm", lang_hint=hint)
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    t_stt = round(time.perf_counter() - t0, 2)
    lang = heard["lang"] or "hi-IN"
    hist = json.loads(history)[-10:] + [{"role": "user", "content": heard["text"]}]

    def events():
        yield json.dumps({"type": "heard", "transcript": heard["text"], "lang": lang,
                          "stt": heard["provider"], "stt_sec": t_stt}, ensure_ascii=False) + "\n"
        # nothing usable heard: ask again, don't guess (strip only spaces/punctuation: Hindi vowel signs
        # are not "word" characters for re, so \W would turn "हाँ" into nothing)
        if not re.sub(r"[\s.,!?;:।॥'\"()\-…]+", "", heard["text"]):
            again = ("Sorry, I didn't catch that. Please say it again." if lang == "en-IN"
                     else "माफ़ कीजिए, सुनाई नहीं दिया। थोड़ा दोबारा बोलिए।")
            yield json.dumps({"type": "chunk", "text": again}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "reply": "", "llm": "none"}) + "\n"
            return
        t1 = time.perf_counter()
        buf, full, provider, first_at, n = "", "", None, None, 0
        system, facts = _grounded_system(hist, heard["text"], lang)
        tool_used = False
        spoken = []  # what was actually sent to TTS (goes back as history)
        tool_events = []
        if not llm.available():  # offline mode: rule-based brain, same tools, template replies
            evs, reply_text = _offline_turn(shop, heard["text"], lang)
            for e in evs:
                yield json.dumps({"type": "tool", **e}, ensure_ascii=False, default=str) + "\n"
            chunks = split_sentences(reply_text)
            for c in chunks:
                yield json.dumps({"type": "chunk", "text": c}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "reply": reply_text, "llm": "offline-rules",
                              "llm_first_chunk_sec": round(time.perf_counter() - t1, 2),
                              "llm_total_sec": round(time.perf_counter() - t1, 2)}, ensure_ascii=False) + "\n"
            return
        pre_tools, force = _route(shop, heard["text"])
        for name, targs, tres in pre_tools or []:
            tool_used = True
            tool_events.append({"name": name, "result": tres})
            yield json.dumps({"type": "tool", "name": name, "args": targs, "result": tres},
                             ensure_ascii=False) + "\n"
        try:
            for ev in llm.stream_turn(hist, system, use_tools=TOOLS_ENABLED, shop=shop,
                                      force_tool=force, pre_tools=pre_tools):
                provider = ev["provider"]
                if ev["type"] == "tool":  # optional event; the UI may ignore it
                    tool_used = True
                    tool_events.append({"name": ev["name"], "result": ev["result"]})
                    yield json.dumps({"type": "tool", "name": ev["name"], "args": ev["args"],
                                      "result": ev["result"]}, ensure_ascii=False) + "\n"
                    continue
                piece = ev["text"]
                buf += piece
                full += piece
                while True:
                    chunk, buf = _pop_chunk(buf, first=(n == 0))
                    if not chunk:
                        break
                    chunk = _safe_chunk(chunk, facts, lang, tool_used)
                    if not chunk:
                        continue
                    first_at = first_at or round(time.perf_counter() - t1, 2)
                    n += 1
                    spoken.append(chunk)
                    yield json.dumps({"type": "chunk", "text": chunk}, ensure_ascii=False) + "\n"
        except RuntimeError as e:
            if spoken:  # failed mid-reply: keep what was said
                yield json.dumps({"type": "error", "detail": str(e)}) + "\n"
                return
            logging.warning("all LLMs failed (%s); answering with offline rules", e)
            evs, reply_text = _offline_turn(shop, heard["text"], lang)
            for ev_ in evs:
                yield json.dumps({"type": "tool", **ev_}, ensure_ascii=False, default=str) + "\n"
            for c in split_sentences(reply_text):
                yield json.dumps({"type": "chunk", "text": c}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "reply": reply_text, "llm": "offline-rules"}, ensure_ascii=False) + "\n"
            return
        last = _safe_chunk(buf.strip(), facts, lang, tool_used) if buf.strip() else None
        if last:
            first_at = first_at or round(time.perf_counter() - t1, 2)
            spoken.append(last)
            yield json.dumps({"type": "chunk", "text": last}, ensure_ascii=False) + "\n"
        yield json.dumps({"type": "done", "reply": " ".join(spoken), "llm": provider,
                          "llm_first_chunk_sec": first_at,
                          "llm_total_sec": round(time.perf_counter() - t1, 2)},
                         ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/khata")
def khata(shop: str = "demo"):
    """Everything the main screen shows: customers with balances, today's totals, what is pending."""
    from . import tools as T
    token = T.SHOP.set(T._safe_shop(shop))
    try:
        book = T._load(T.LEDGER, {})
        customers = []
        for v in book.values():
            if not v["entries"]:
                continue
            last = v["entries"][-1]
            customers.append({"name": v["name"], "balance_due": T.money(T._balance(v)),
                              "last": {"kind": last["kind"], "amount": last["amount"], "ts": last["ts"]}})
        customers.sort(key=lambda c: (-float(c["balance_due"]), c["name"]))
    finally:
        T.SHOP.reset(token)
    today = T.run("ledger_summary", {}, shop=shop)
    pend = T.pending(shop)
    return {"customers": customers,
            "total_due": T.money(sum((T.Decimal(str(c["balance_due"])) for c in customers
                                      if float(c["balance_due"]) > 0), T.Decimal(0))),
            "today": {k: today.get(k) for k in ("udhaar_given", "payments_received", "entries")},
            "pending": {k: pend.get(k) for k in ("person", "kind", "amount")} if pend else None}


@app.get("/api/tools/state")
def tools_state(shop: str = "demo"):
    """Read-only view of what the tools stored (ledger balances, upcoming reminders) for the demo."""
    from . import tools
    return {"ledger": tools.run("ledger_balance", {}, shop=shop),
            "today": tools.run("ledger_summary", {}, shop=shop),
            "reminders": tools.run("reminder_list", {}, shop=shop),
            "tools": [t["function"]["name"] for t in tools.schemas()]}


class TTSReq(BaseModel):
    text: str
    lang: str = "hi-IN"


@app.post("/api/tts")
def speak(req: TTSReq):
    t = time.perf_counter()
    out = tts.speak(req.text, req.lang)
    out["sec"] = round(time.perf_counter() - t, 2)
    return out


# browsers only run these if served with the right type (needed by the in-browser VAD)
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")
