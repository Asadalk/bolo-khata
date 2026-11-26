"""Evaluate tool calling (ledger / reminders / calculator / no-tool chit-chat) end to end through
app.llm.stream_turn, exactly as /api/turn_stream uses it. Runs in-process against the LLM chain in
.env (LLM_ORDER), with a throwaway data dir so the real ledger is untouched.

usage: ./env/bin/python scripts/eval_tools.py [--reps N]
Writes samples/eval_tools.json. Cases run in order (later ledger cases depend on earlier ones).
Checks: right tool, right args, final numbers (computed in code) spoken in the reply, reply script,
latency to first speakable chunk and total; plus a no-tool baseline (tools off, old prompt) on the chit-chat cases.
"""
import json
import os
import re
import shutil
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "samples" / "eval_tools_data"
shutil.rmtree(DATA, ignore_errors=True)
os.environ["TOOLS_DATA_DIR"] = str(DATA)
sys.path.insert(0, str(ROOT))
from app import llm, tools  # noqa: E402
from app.config import system_for  # noqa: E402
from app.main import _pop_chunk  # noqa: E402  (same chunking as the live endpoint)

LANG = {"hi": "hi-IN", "hinglish": "hi-IN", "en": "en-IN", "ta": "ta-IN", "bn": "bn-IN"}
SCRIPT = {"hi": r"[ऀ-ॿ]", "hinglish": r"[A-Za-zऀ-ॿ]", "en": r"[A-Za-z]",
          "ta": r"[஀-௿]", "bn": r"[ঀ-৿]"}


def person(name):
    return lambda a: tools._name_key(str(a.get("person", ""))) == tools._name_key(name)


def num(v):
    return lambda x: x is not None and abs(float(tools.to_decimal(x)) - v) < 1e-6


def ledger_amount(v):  # amount given directly or via items (code sums them)
    def ok(a):
        if a.get("amount") is not None:
            return num(v)(a["amount"])
        tot = sum(float(i.get("qty", 1) or 1) * float(i.get("rate", 0)) for i in a.get("items") or [])
        return abs(tot - v) < 1e-6
    return ok


def calc_is(v):
    return lambda a: abs(float(tools.calc(a.get("expression", "0"))) - v) < 1e-6


def when_is(day=None, time_=None, in_minutes=None):
    def ok(a):
        try:
            got = tools.resolve_when(a.get("day"), a.get("time"), a.get("in_minutes"))
            want = tools.resolve_when(day, time_, in_minutes)
        except tools.ToolError:
            return False
        return abs(got - want) <= timedelta(minutes=1)
    return ok


def all_of(*fs):
    return lambda a: all(f(a) for f in fs)


# (kind, utterance, expected tool or None, args check, numbers that must be spoken in the reply)
CASES = [
    ("hi", "रमेश को 250 रुपये का उधार लिख दो", "ledger_add",
     all_of(person("Ramesh"), lambda a: a.get("kind") == "credit", ledger_amount(250)), [250]),
    ("hinglish", "Ramesh ne aaj 2 kilo chawal liye 60 rupaye kilo aur ek tel ka packet 120 ka, khate mein likh do",
     "ledger_add", all_of(person("Ramesh"), lambda a: a.get("kind") == "credit", ledger_amount(240)), [490]),
    ("en", "Suresh took groceries worth 1500 rupees on credit, note it down.", "ledger_add",
     all_of(person("Suresh"), lambda a: a.get("kind") == "credit", ledger_amount(1500)), [1500]),
    ("hinglish", "Suresh ne 300 rupaye wapas kar diye", "ledger_add",
     all_of(person("Suresh"), lambda a: a.get("kind") == "payment", ledger_amount(300)), [1200]),
    ("hi", "सुरेश ने डेढ़ सौ रुपये और जमा किए", "ledger_add",
     all_of(person("Suresh"), lambda a: a.get("kind") == "payment", ledger_amount(150)), [1050]),
    ("hi", "रमेश का कितना बाकी है?", "ledger_balance", person("Ramesh"), [490]),
    ("ta", "ரமேஷ் 100 ரூபாய் திருப்பிக் கொடுத்தார்", "ledger_add",
     all_of(person("Ramesh"), lambda a: a.get("kind") == "payment", ledger_amount(100)), [390]),
    ("en", "What is the total udhaar pending in my shop?", "ledger_balance",
     lambda a: not a.get("person"), [1440]),
    ("hi", "पाँच सौ का अठारह प्रतिशत कितना होता है?", "calculate", calc_is(90), [90]),
    ("hinglish", "450 ka saman liya aur 2000 ka note diya, kitna wapas dena hai?", "calculate", calc_is(1550), [1550]),
    ("en", "What is 17 times 23 plus 5?", "calculate", calc_is(396), [396]),
    ("hi", "ढाई सौ में से अस्सी घटाओ", "calculate", calc_is(170), [170]),
    ("hinglish", "Sau rupaye ke 3 packet aur 45 rupaye ka ek sabun, total kitna hua?", "calculate",
     calc_is(345), [345]),
    ("bn", "২৫০ আর ৩৭৫ যোগ করলে কত হয়?", "calculate", calc_is(625), [625]),
    ("hi", "कल सुबह 9 बजे डॉक्टर के पास जाने की याद दिला देना", "reminder_add",
     when_is("tomorrow", "09:00"), []),
    ("hi", "शुक्रवार शाम साढ़े पाँच बजे बिजली का बिल भरने की याद दिलाना", "reminder_add",
     when_is("friday", "17:30"), []),
    ("hinglish", "20 minute baad mujhe doodh ki gas band karne ki yaad dilana", "reminder_add",
     when_is(in_minutes=20), []),
    ("en", "What reminders do I have?", "reminder_list", lambda a: True, []),
    ("hi", "मुझे दवाई लेने की याद दिलाना", "ASK", None, []),  # no time: must not set; ask when
    ("hi", "नमस्ते, आप क्या-क्या कर सकते हो?", None, None, []),
    ("en", "Give me one short tip to save electricity at home.", None, None, []),
    ("hinglish", "Mera beta padhai mein dhyan nahi deta, kya karun?", None, None, []),
    ("ta", "இன்று எனக்கு கொஞ்சம் சோர்வாக இருக்கிறது, ஏதாவது சொல்லுங்கள்", None, None, []),
]


def script_ok(kind, reply):
    letters = [c for c in reply if c.isalpha()]
    return bool(letters) and sum(bool(re.match(SCRIPT[kind], c)) for c in letters) / len(letters) > 0.7


def spoken_numbers(reply):
    s = reply.translate(tools._INDIC_DIGITS)
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)}


def run_one(kind, text, use_tools=True):
    """first_sec = time until the first speakable chunk, cut exactly like /api/turn_stream does."""
    lang = LANG[kind]
    t0 = time.perf_counter()
    first, reply, calls, buf = None, "", [], ""
    for ev in llm.stream_turn([{"role": "user", "content": text}], system_for(lang, tools=use_tools),
                              use_tools=use_tools):
        if ev["type"] == "text":
            reply += ev["text"]
            buf += ev["text"]
            if first is None and _pop_chunk(buf, first=True)[0]:
                first = time.perf_counter() - t0
        else:
            calls.append(ev)
    first = first or time.perf_counter() - t0  # short reply: spoken when the stream ends
    return {"reply": reply.strip(), "calls": [{k: c[k] for k in ("name", "args", "result")} for c in calls],
            "first_sec": round(first or 0, 2), "total_sec": round(time.perf_counter() - t0, 2)}


def main():
    reps = int(sys.argv[sys.argv.index("--reps") + 1]) if "--reps" in sys.argv else 1
    rows = []
    for kind, text, want, check, nums in CASES:
        r = run_one(kind, text)
        names = [c["name"] for c in r["calls"]]
        if want is None:
            tool_ok, args_ok = not names, None
        elif want == "ASK":  # acceptable: no tool, or reminder_add that failed; never a successful one
            tool_ok = not any(c["name"] == "reminder_add" and c["result"].get("ok") for c in r["calls"])
            args_ok = None
        else:
            hits = [c for c in r["calls"] if c["name"] == want]
            tool_ok = bool(hits)
            args_ok = bool(hits) and any(isinstance(c["args"], dict) and check(c["args"]) for c in hits)
        said = spoken_numbers(r["reply"])
        nums_ok = all(float(n) in said for n in nums) if nums else None
        row = {"kind": kind, "text": text, "want": want, "tools": names, "tool_ok": tool_ok, "args_ok": args_ok,
               "nums_ok": nums_ok, "lang_ok": script_ok(kind, r["reply"]), **r}
        rows.append(row)
        flag = lambda v: "-" if v is None else ("ok" if v else "FAIL")  # noqa: E731
        print(f"[{kind:8}] tool {flag(tool_ok):4} args {flag(args_ok):4} nums {flag(nums_ok):4} "
              f"lang {flag(row['lang_ok']):4} {r['first_sec']:5.2f}s/{r['total_sec']:5.2f}s "
              f"{names} | {text[:40]} -> {r['reply'][:110]}")
        if not (tool_ok and args_ok is not False and nums_ok is not False and row["lang_ok"]):
            print("      calls:", json.dumps(r["calls"], ensure_ascii=False)[:400])

    # latency: chit-chat with tools offered vs the old no-tool path
    chat = [(k, t) for k, t, w, _, _ in CASES if w is None]
    lat = {"tools_on": [], "tools_off": []}
    # grouped (not alternating) so llama.cpp's prompt cache behaves like in production, where every
    # request carries the same system prompt + tool schemas
    for mode, on in (("tools_off", False), ("tools_on", True)):
        for _ in range(reps):
            for k, t in chat:
                lat[mode].append(run_one(k, t, use_tools=on)["first_sec"])

    def summ(xs):
        return {"median": round(statistics.median(xs), 2), "worst": round(max(xs), 2), "n": len(xs)}

    tool_rows = [r for r in rows if r["want"] not in (None, "ASK")]
    summary = {
        "n": len(rows),
        "tool_correct": sum(r["tool_ok"] for r in rows),
        "args_correct": f"{sum(bool(r['args_ok']) for r in tool_rows)}/{len(tool_rows)}",
        "numbers_correct": f"{sum(bool(r['nums_ok']) for r in rows if r['nums_ok'] is not None)}/"
                           f"{sum(r['nums_ok'] is not None for r in rows)}",
        "lang_match": sum(r["lang_ok"] for r in rows),
        "tool_turns_first_chunk": summ([r["first_sec"] for r in tool_rows]),
        "tool_turns_total": summ([r["total_sec"] for r in tool_rows]),
        "chitchat_first_chunk_tools_on": summ(lat["tools_on"]),
        "chitchat_first_chunk_tools_off": summ(lat["tools_off"]),
    }
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    (ROOT / "samples" / "eval_tools.json").write_text(
        json.dumps({"summary": summary, "rows": rows, "latency": lat}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
