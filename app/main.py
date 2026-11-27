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

from . import khata as khata_brain, llm, rules, stt, tts
from .knowledge import facts_block, unlisted_numbers
from .config import ROOT, TOOLS_ENABLED, env, system_for, DEFAULT_STT_ORDER, DEFAULT_TTS_ORDER

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="voice-hackathon")

from .routes_vision import router as vision_router  # noqa: E402  camera -> OCR -> spoken answer

app.include_router(vision_router)


@app.on_event("startup")
def _warm_local_models():
    """Load the on-device models in the background at boot, ONE AFTER ANOTHER (parallel first imports of
    transformers race and fail), so the first customer doesn't pay the load time."""
    import threading

    try:  # same for PyTorch (NLU embeddings, Kokoro voice): never more threads than the CPU quota
        import torch
        from .config import cpu_budget
        torch.set_num_threads(cpu_budget())
        logging.info("CPU budget: %d threads", cpu_budget())
    except Exception:
        pass

    def warm():
        if "kokoro" in env("TTS_ORDER", DEFAULT_TTS_ORDER):
            for lang in ("hi-IN", "en-IN"):
                try:
                    tts.PROVIDERS["kokoro"]("नमस्ते" if lang == "hi-IN" else "Hello", lang)
                except Exception as e:  # warming is best-effort
                    logging.warning("warmup kokoro %s failed: %s", lang, e)
            logging.info("local TTS warm")
        try:
            from . import nlu
            nlu.judge_semantic(["रमेश को पाँच सौ लिख दो"])
            nlu.judge_lexical(["रमेश को पाँच सौ लिख दो"])
            logging.info("NLU warm")
        except Exception as e:
            logging.warning("NLU warm-up failed: %s", e)
        if "local" in env("STT_ORDER", DEFAULT_STT_ORDER):  # hedge partner for slow cloud STT
            stt.warm_local()

    threading.Thread(target=warm, daemon=True).start()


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
SHORT_CLIP_SEC = 2.5  # below this, pin STT to the previous turn's language ("हो हो हो" ~1.8 s)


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
    return None, T.ledger_intent(rules.fix_asr(transcript))



def _offline_turn(shop: str, transcript: str, lang: str):
    """No LLM reachable: rule-based khata brain. Returns (tool_events, reply_text)."""
    from . import tools as T
    again = _reask(shop, transcript, lang)
    if again:
        return [], again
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


# ---------- honesty guards (code, not prompts) ----------
_CLAIM = re.compile(r"(जोड़े गए|जोड़ दिए|जोड़ दिया|जोड़ दी|लिख दिए|लिख दिया|लिख दी|लिख लिया|दर्ज कर|दर्ज हो|दर्ज किया|हटा दिए|"
                    r"हटा दिया|हटा दी|घटा दिए|घटा दिया|घटा दी|कम कर दिए|कम कर दिया|जमा कर दिए|जमा कर लिए|शून्य हो गया|"
                    r"चुक्ता|रिमाइंडर सेट|याद दिला दूँगा|\badded\b|\brecorded\b|\bsaved\b|\bremoved\b|\bdeducted\b|"
                    r"reminder (is )?set)", re.I)
_MONEY = re.compile(r"(रुपये|रुपए|रुपया|₹|rupees?|rs\.?\b|बकाया|बाकी|उधार)", re.I)
_SAVING_TOOLS = {"ledger_add", "ledger_confirm", "ledger_undo", "reminder_add"}
_DONE_LINE = {"hi-IN": "माफ़ कीजिए, अभी कुछ भी लिखा नहीं गया। नाम और रकम के साथ फिर से बोलिए।",
              "en-IN": "Sorry, nothing has been recorded yet. Please say the name and the amount again."}
_ASK_LINE = {"hi-IN": "हिसाब के लिए पूछिए, जैसे: रोहन का कितना बाकी है?",
             "en-IN": "To check the book, ask for example: how much does Rohan owe?"}


def _numbers(text: str) -> set[str]:
    from . import tools as T
    return set(re.findall(r"\d+(?:\.\d+)?", T.normalize_numbers(text).replace(",", "")))


_LEDGER_TALK = re.compile(r"(बकाया|उधार|जमा|चुका|चुकता|खाते|खाता|हिसाब|बाकी|भुगतान|लौटा|owes?\b|owed|dues?\b|"
                          r"balance|paid|payment|credit|account|ledger|khata|udhaar|baaki|hisaab)", re.I)
_CHAT_LINE = {"hi-IN": "खाते की जानकारी के लिए सीधे पूछिए, जैसे: रमेश का कितना बाकी है?",
              "en-IN": "For the credit book, ask directly, for example: how much does Ramesh owe?"}


def _chat_guard(chunk: str, lang: str):
    """Chat mode has NO access to the credit book, so any sentence about dues/payments is invented."""
    if _LEDGER_TALK.search(chunk):
        logging.warning("blocked ledger talk in chat mode: %r", chunk[:120])
        return _CHAT_LINE.get(lang, _CHAT_LINE["hi-IN"]), True
    return chunk, False


def _guard(chunk: str, user_text: str, tool_events: list[dict], lang: str):
    """-> (chunk_or_replacement, stop). Blocks (1) action claims with no successful saving tool this turn,
    (2) money amounts on turns where no tool ran that the user did not say (model arithmetic)."""
    saved = any(t["name"] in _SAVING_TOOLS and t["result"].get("ok") for t in tool_events)
    is_question = "?" in chunk or chunk.strip().startswith(("क्या", "Should", "Shall", "Is ", "Do you"))
    if _CLAIM.search(chunk) and not saved and not is_question:
        logging.warning("blocked unbacked claim: %r", chunk[:120])
        return _DONE_LINE.get(lang, _DONE_LINE["hi-IN"]), True
    if not tool_events and _MONEY.search(chunk):
        made_up = _numbers(chunk) - _numbers(user_text)
        if made_up:
            logging.warning("blocked unbacked amounts %s: %r", made_up, chunk[:120])
            return _ASK_LINE.get(lang, _ASK_LINE["hi-IN"]), True
    return chunk, False


def _reask(shop: str, transcript: str, lang: str):
    """An entry is waiting for yes/no and the user said something unclear (e.g. "हो हो हो"): ask the SAME
    question again instead of letting the model guess."""
    from . import tools as T
    pend = T.pending(shop)
    if not pend or T.confirm_reply(rules.fix_asr(transcript), pend) or T.ledger_intent(rules.fix_asr(transcript)):
        return None
    res = {"ok": False, "needs_confirmation": True, "pending": pend, "reasons": pend.get("reasons", []),
           "candidates": pend.get("candidates", [])}
    q = rules.reply("ledger_add", {"person": pend["person"]}, res, lang)
    return ("Sorry, I didn't get that. " if lang == "en-IN" else "माफ़ कीजिए, समझ नहीं आया। ") + q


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
    # one or two words ("haan", "ho ho") say little about the language: keep the conversation's language
    if len(heard["text"].split()) < 4 and re.fullmatch(r"[a-z]{2,3}-IN", lang_hint or ""):
        lang = lang_hint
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
        blocked = False  # once a reply is caught claiming/inventing something, the rest of it is dropped
        # 1) the khata brain: models propose, judges + code verify, tools compute, templates reply
        use_llm = bool(llm.available())
        try:
            k = khata_brain.handle(heard["text"], lang, shop, use_llm=use_llm)
        except Exception as e:  # never lose a turn to a brain error: fall back to the simple rules
            logging.exception("khata brain failed: %s", e)
            evs, reply_text = _offline_turn(shop, heard["text"], lang)
            k = {"kind": "ledger", "events": evs, "reply": reply_text}
        if k["kind"] == "ledger" or not use_llm:
            reply_text = k["reply"] if k["kind"] == "ledger" else rules.reply("help", {}, {}, lang)
            for e in k["events"]:
                yield json.dumps({"type": "tool", **e}, ensure_ascii=False, default=str) + "\n"
            for c in split_sentences(reply_text):
                yield json.dumps({"type": "chunk", "text": c}, ensure_ascii=False) + "\n"
            yield json.dumps({"type": "done", "reply": reply_text, "llm": "khata-" + ("llm" if use_llm else "offline"),
                              "llm_first_chunk_sec": round(time.perf_counter() - t1, 2),
                              "llm_total_sec": round(time.perf_counter() - t1, 2)}, ensure_ascii=False) + "\n"
            return
        # 2) not about the credit book: plain conversation, NO tools, honesty guard on every sentence
        system = (system_for(lang, tools=False) + facts + " You have NO access to the shop's credit book in this "
                  "conversation: never say anything about any customer's dues, payments or balance. If asked, tell "
                  "them to ask directly, e.g. 'Ramesh ka kitna baaki hai?'.")
        try:
            for ev in llm.stream_turn(hist, system, use_tools=False, shop=shop):
                provider = ev["provider"]
                if ev["type"] == "tool":
                    continue
                piece = ev["text"]
                buf += piece
                full += piece
                while True:
                    chunk, buf = _pop_chunk(buf, first=(n == 0))
                    if not chunk:
                        break
                    chunk = _safe_chunk(chunk, facts, lang, tool_used)
                    if not chunk or blocked:
                        continue
                    chunk, blocked = _guard(chunk, heard["text"], tool_events, lang)
                    if not blocked:
                        chunk, blocked = _chat_guard(chunk, lang)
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
        last = _safe_chunk(buf.strip(), facts, lang, tool_used) if (buf.strip() and not blocked) else None
        if last:
            last, blocked = _guard(last, heard["text"], tool_events, lang)
            if not blocked:
                last, blocked = _chat_guard(last, lang)
        if not last and not spoken:  # the model said nothing: never leave the user in silence
            last = "Yes, go ahead." if lang == "en-IN" else "जी, बताइए।"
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
    plan = khata_brain._load_plan(shop)
    return {"customers": customers,
            "total_due": T.money(sum((T.Decimal(str(c["balance_due"])) for c in customers
                                      if float(c["balance_due"]) > 0), T.Decimal(0))),
            "today": {k: today.get(k) for k in ("udhaar_given", "payments_received", "entries")},
            "pending": {"text": khata_brain.plan_question(plan["plan"], "hi-IN"), "count": len(plan["plan"])} if plan else None}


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
