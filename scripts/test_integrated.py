"""End-to-end check of the integrated app (tools + grounded facts + streaming) through the real
/api/turn_stream endpoint, using Kokoro-synthesised Hindi/English speech as input.

usage: ./env/bin/python scripts/test_integrated.py [base_url]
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

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8791"
COOKIES = {"demo_key": env("DEMO_KEY")}

CASES = [  # (lang, utterance, what to look for)
    ("hi-IN", "पेंशन नहीं मिली, शिकायत के लिए हेल्पलाइन नंबर क्या है?", "grounded number 1800-11-1960 / no invented number"),
    ("hi-IN", "बिजली का बिल ज़्यादा आया है, शिकायत का नंबर बताओ।", "1912"),
    ("hi-IN", "रमेश ने पाँच सौ रुपये का उधार लिया, लिख दो।", "tool ledger_add, 500"),
    ("hi-IN", "रमेश का कुल कितना उधार है?", "tool ledger_balance"),
    ("en-IN", "What is eighteen percent of twelve hundred?", "tool calculate = 216"),
    ("en-IN", "Remind me tomorrow at nine in the morning to take my BP medicine.", "tool reminder_add"),
    ("hi-IN", "आप कैसे हैं?", "no tool, fast"),
]

for lang, text, expect in CASES:
    wav = base64.b64decode(tts._kokoro_tts(text, lang)["audio_b64"])
    t0 = time.perf_counter()
    events = []
    with httpx.stream("POST", f"{BASE}/api/turn_stream", files={"audio": ("q.wav", wav)},
                      data={"history": "[]"}, cookies=COOKIES, timeout=60) as r:
        for line in r.iter_lines():
            if line:
                ev = json.loads(line)
                ev["_t"] = round(time.perf_counter() - t0, 2)
                events.append(ev)
    heard = next((e for e in events if e["type"] == "heard"), {})
    tools_ = [f"{e['name']}({json.dumps(e['args'], ensure_ascii=False)})→{json.dumps(e['result'], ensure_ascii=False)[:90]}"
              for e in events if e["type"] == "tool"]
    first = next((e["_t"] for e in events if e["type"] == "chunk"), None)
    done = next((e for e in events if e["type"] == "done"), {})
    err = [e for e in events if e["type"] == "error"]
    print(f"\n[{lang}] expect: {expect}")
    print(f"  heard ({heard.get('_t')}s): {heard.get('transcript')}")
    for t in tools_:
        print(f"  tool: {t}")
    print(f"  reply (first chunk {first}s, llm {done.get('llm')}): {done.get('reply')}")
    if err:
        print(f"  ERROR: {err}")
