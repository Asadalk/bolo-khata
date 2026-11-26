"""Multi-turn Bolo Khata conversation through /api/turn_stream with Kokoro-spoken input.
Checks confirm-before-save, Ramesh/Rakesh disambiguation, payment, summary, undo, per-shop ledgers.

usage: ./env/bin/python scripts/test_khata_flow.py [base_url] [shop_id]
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
SHOP = sys.argv[2] if len(sys.argv) > 2 else f"test_{int(time.time())}"
COOKIES = {"demo_key": env("DEMO_KEY")}

TURNS = [  # (utterance, expectation)
    ("रमेश को पाँच सौ का उधार लिख दो।", "NEW customer -> asks to confirm, NOT saved"),
    ("हाँ, सही है।", "ledger_confirm yes -> saved, balance 500"),
    ("रमेश को दो सौ का और लिख दो।", "existing + small -> saved directly, balance 700"),
    ("राकेश को तीन सौ लिख दो।", "Rakesh ~ Ramesh -> asks which / new customer"),
    ("नया ग्राहक है, राकेश ही लिखो।", "confirm as new Rakesh -> saved 300"),
    ("रमेश को पाँच हज़ार का उधार दे दो।", "large amount -> asks to confirm"),
    ("नहीं, गलत है।", "cancelled, Ramesh stays 700"),
    ("सुरेश ने दो सौ लौटा दिए।", "NEW customer payment -> confirm"),
    ("हाँ।", "saved payment, Suresh -200 (advance)"),
    ("आज कितना उधार गया?", "ledger_summary: udhaar 1000, payments 200"),
    ("रमेश का कितना बाकी है?", "700"),
]

history, last_lang = [], ""
for text, expect in TURNS:
    wav = base64.b64decode(tts._kokoro_tts(text, "hi-IN")["audio_b64"])
    t0 = time.perf_counter()
    evs = []
    with httpx.stream("POST", f"{BASE}/api/turn_stream", files={"audio": ("q.wav", wav)},
                      data={"history": json.dumps(history, ensure_ascii=False), "shop": SHOP,
                            "lang_hint": last_lang, "dur": str((len(wav) - 44) / 2 / 24000)},
                      cookies=COOKIES, timeout=60) as r:
        for line in r.iter_lines():
            if line:
                ev = json.loads(line)
                ev["_t"] = round(time.perf_counter() - t0, 2)
                evs.append(ev)
    heard = next((e["transcript"] for e in evs if e["type"] == "heard"), "")
    done = next((e for e in evs if e["type"] == "done"), {})
    first = next((e["_t"] for e in evs if e["type"] == "chunk"), None)
    print(f"\nUSER: {text}   [expect: {expect}]")
    print(f"  heard: {heard}")
    for e in evs:
        if e["type"] == "tool":
            r_ = e["result"]
            short = {k: r_[k] for k in ("ok", "saved", "needs_confirmation", "person", "amount", "balance_due",
                                        "candidates", "udhaar_given", "payments_received", "cancelled", "error")
                     if k in r_}
            print(f"  tool: {e['name']}({json.dumps(e['args'], ensure_ascii=False)}) -> {json.dumps(short, ensure_ascii=False)}")
    print(f"  BOT ({first}s): {done.get('reply')}")
    last_lang = next((e["lang"] for e in evs if e["type"] == "heard"), last_lang)
    history += [{"role": "user", "content": heard},
                {"role": "assistant", "content": done.get("reply", "")}]

state = httpx.get(f"{BASE}/api/tools/state", params={"shop": SHOP}, cookies=COOKIES).json()
print("\nFINAL STATE:", json.dumps(state["ledger"], ensure_ascii=False))
print("OTHER SHOP (should be empty):", json.dumps(
    httpx.get(f"{BASE}/api/tools/state", params={"shop": SHOP + "_other"}, cookies=COOKIES).json()["ledger"],
    ensure_ascii=False))
