"""Replay of a real phone session that exposed honesty bugs (new names, 'jodo/ghatao', unclear yes).
Every turn is spoken (Kokoro) and sent through /api/turn_stream with history, like the browser does.

usage: python scripts/test_phone_session.py [base_url]
"""
import base64
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import env  # noqa: E402
from app import tts  # noqa: E402

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SHOP = f"phone_{int(time.time())}"
TURNS = [
    ("रोहन में पाँच सौ जोड़ो।", "new customer -> asks to confirm, nothing saved"),
    ("हो हो हो।", "unclear -> SAME question asked again, nothing saved"),
    ("हाँ।", "saved Rohan 500"),
    ("अब सोहम के खाते में दो सौ रुपये जोड़ो।", "tool called -> new customer Soham -> confirm"),
    ("हाँ।", "saved Soham 200 (NOT Rohan)"),
    ("पूरा कितना दुकान में बकाया है?", "700"),
    ("तेरह रुपये रोहन के खाते में से हटा दो।", "payment 13 -> Rohan 487"),
    ("हम्म, एक काम करो।", "not silent"),
    ("अमन के खाते में से दो सौ रुपये घटाओ।", "NO account for Aman -> says so, nothing deducted"),
    ("नहीं।", "cancelled"),
    ("और पहले रोहन का कितना था?", "500 before, 487 now (from tool, not model maths)"),
]

history, last_lang = [], ""
for text, expect in TURNS:
    wav = base64.b64decode(tts._kokoro_tts(text, "hi-IN")["audio_b64"])
    dur = (len(wav) - 44) / 2 / 24000
    evs = []
    with httpx.stream("POST", f"{BASE}/api/turn_stream", files={"audio": ("q.wav", wav)},
                      data={"history": json.dumps(history, ensure_ascii=False), "shop": SHOP,
                            "lang_hint": last_lang, "dur": str(dur)},
                      cookies={"demo_key": env("DEMO_KEY")}, timeout=90) as r:
        for line in r.iter_lines():
            if line:
                evs.append(json.loads(line))
    heard = next((e for e in evs if e["type"] == "heard"), {})
    done = next((e for e in evs if e["type"] == "done"), {})
    spoken = " ".join(e["text"] for e in evs if e["type"] == "chunk")
    tools_ = [f"{e['name']}:{'ok' if e['result'].get('ok') else ('confirm' if e['result'].get('needs_confirmation') else 'fail')}"
              for e in evs if e["type"] == "tool"]
    print(f"\nUSER: {text}   [expect: {expect}]\n  heard: {heard.get('transcript')}\n  tools: {tools_}  llm: {done.get('llm')}"
          f"\n  BOT: {spoken}")
    if len((heard.get("transcript") or "").split()) >= 4:  # same rule as the browser
        last_lang = heard.get("lang", last_lang)
    history += [{"role": "user", "content": heard.get("transcript", "")},
                {"role": "assistant", "content": done.get("reply") or spoken}]

k = httpx.get(f"{BASE}/api/khata", params={"shop": SHOP}, cookies={"demo_key": env("DEMO_KEY")}).json()
print("\nFINAL KHATA:", json.dumps({c["name"]: c["balance_due"] for c in k["customers"]}, ensure_ascii=False),
      "| total due", k["total_due"], "| pending", k["pending"])
