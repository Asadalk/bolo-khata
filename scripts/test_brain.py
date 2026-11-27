"""Spoken multi-turn checks for the khata brain: multi-commands, pronouns, regional phrasing, traps."""
import base64, json, sys, time
from pathlib import Path
import httpx
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import env  # noqa: E402
from app import tts  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SHOP = f"brain_{int(time.time())}"
TURNS = [
    ("रमेश को पाँच सौ लिख दो", "new customer -> confirm"),
    ("हाँ", "saved Ramesh 500"),
    ("राजू को दो सौ लिख दो", "new -> confirm"),
    ("हाँ", "saved Raju 200"),
    ("रमेश से तीन सौ हटाओ और राजू में तीन सौ जोड़ो", "MULTI: Ramesh -300, Raju +300, both executed"),
    ("तो उसके पचास और जोड़ दो", "pronoun -> Raju +50 (last customer)"),
    ("रमेश का केतना बाकी बा?", "Bhojpuri balance -> 200"),
    ("सबका मिला के कितना बाकी है", "total -> 750"),
    ("रमेश तो अच्छा आदमी है", "TRAP: chat, nothing saved"),
    ("500 का नोट खुला है क्या?", "TRAP: chat, nothing saved"),
    ("बस, छोड़ दो", "no pending -> nothing to cancel"),
    ("आज कितना उधार गया और कितना आया?", "summary"),
]
hist, last = [], ""
for text, expect in TURNS:
    wav = base64.b64decode(tts._kokoro_tts(text, "hi-IN")["audio_b64"])
    dur = (len(wav) - 44) / 2 / 24000
    t0 = time.perf_counter(); evs = []
    with httpx.stream("POST", f"{BASE}/api/turn_stream", files={"audio": ("q.wav", wav)},
                      data={"history": json.dumps(hist, ensure_ascii=False), "shop": SHOP, "lang_hint": last,
                            "dur": str(dur)}, cookies={"demo_key": env("DEMO_KEY")}, timeout=90) as r:
        for line in r.iter_lines():
            if line: evs.append(json.loads(line))
    h = next((e for e in evs if e["type"] == "heard"), {}); d = next((e for e in evs if e["type"] == "done"), {})
    said = " ".join(e["text"] for e in evs if e["type"] == "chunk")
    tl = [e["name"] for e in evs if e["type"] == "tool"]
    print(f"\nUSER: {text}  [{expect}]\n  heard: {h.get('transcript')}\n  tools: {tl} via {d.get('llm')} "
          f"({time.perf_counter() - t0:.1f}s)\n  BOT: {said}")
    if len((h.get("transcript") or "").split()) >= 4: last = h.get("lang", last)
    hist += [{"role": "user", "content": h.get("transcript", "")}, {"role": "assistant", "content": said}]
k = httpx.get(f"{BASE}/api/khata", params={"shop": SHOP}, cookies={"demo_key": env("DEMO_KEY")}).json()
print("\nFINAL:", {c["name"]: c["balance_due"] for c in k["customers"]}, "total", k["total_due"], "pending", k["pending"])
