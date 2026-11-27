"""Generate labelled shopkeeper utterances for the khata NLU.

The MEANING is chosen first (intent, name, amount...), the LLM only phrases it in a regional style, so every
label is known by construction. Paraphrases that drop/alter the name or amount are discarded automatically.

  python nlu/gen_data.py bank  -> nlu/data/bank.jsonl  (exemplars the judges learn from)
  python nlu/gen_data.py eval  -> nlu/data/eval.jsonl  (held-out evaluation; different names/amounts/run)

Uses any OpenAI-compatible LLM (default: local llama.cpp at LOCAL_LLM_URL).
"""
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import env  # noqa: E402
from app import tools as T  # noqa: E402

OUT = ROOT / "nlu" / "data"
URL = env("LOCAL_LLM_URL", "http://127.0.0.1:8792/v1/chat/completions")
MODEL = env("LOCAL_LLM_MODEL", "qwen3.8-27b")

STYLES = [
    "standard Hindi in Devanagari, as a kirana shopkeeper speaks at the counter",
    "Hinglish (Hindi words in Roman letters), casual",
    "Bhojpuri-flavoured Hindi from eastern UP / Bihar, in Devanagari",
    "Haryanvi-flavoured Hindi, in Devanagari",
    "Rajasthani / Marwari-flavoured Hindi, in Devanagari",
    "Bambaiya (Mumbai street) Hindi, in Devanagari",
    "Hyderabadi Dakhni Hindi/Urdu, in Devanagari",
    "very short and terse, like a busy shopkeeper (2-5 words), Hindi in Devanagari",
    "Hindi in Devanagari mixed with English words (account, entry, minus, plus, cancel, total)",
    "Indian English, casual",
    "Hinglish in Roman letters with English words mixed in",
    "polite, slightly long Hindi in Devanagari with filler words (अच्छा, सुनो, भैया, जरा)",
]

INTENTS = {
    "credit": "the customer {person} took goods/money on credit (udhaar) worth {amount} rupees; write it in their account",
    "credit_items": "the customer {person} took {qty} {unit} of {item} at {rate} rupees per {unit} on credit; write it",
    "payment": "the customer {person} paid back / deposited {amount} rupees, so subtract {amount} from their dues",
    "deduct": "remove / subtract {amount} rupees from {person}'s account (reduce what they owe)",
    "balance": "ask how much {person} still owes (their pending balance)",
    "total": "ask the total amount all customers owe the shop altogether",
    "summary": "ask how much credit was given and how much was received today",
    "undo": "say the last entry was a mistake and should be removed/cancelled",
    "remind": "ask to send {person} a reminder to pay what they owe",
    "yes": "answer YES to a question the app asked (confirm it)",
    "no": "answer NO to a question the app asked (do not do it)",
    "other": "say something NOT about the credit book: {topic}",
}
OTHER_TOPICS = ["greeting / how are you", "asking the weather", "asking what the app can do", "asking a helpline "
                "number for electricity complaints", "talking to a customer about cricket", "asking the time",
                "thanking the app", "asking to wait a minute", "asking about the price of onions in the market",
                "saying they are busy",
                # traps: mention a customer name or a number but are NOT about the credit book
                "praising the customer {person} as a good, honest man (no money mentioned)",
                "asking a customer if they have change for a {amount} rupee note",
                "saying the customer {person} did not come to the shop today",
                "saying the price of an item in the shop is {amount} rupees (a price, not a debt)",
                "saying the shop opens at 9 and closes at 10",
                "asking {person} how their family is doing",
                "saying a delivery of 20 boxes of soap is coming tomorrow",
                "telling a customer that the {amount} rupee note looks fake"]
ITEMS = [("चावल", "kilo"), ("आटा", "kilo"), ("चीनी", "kilo"), ("दूध", "litre"), ("तेल", "litre"),
         ("अंडे", "dozen"), ("साबुन", "piece"), ("बिस्किट", "packet"), ("दाल", "kilo")]
NAMES_BANK = ["Ramesh", "Sunita", "Imran", "Gurpreet", "Lakshmi", "Raju", "Pinky", "Babloo", "Mohan", "Fatima",
              "Joseph", "Kavita", "Sanjay", "Meena", "Arjun", "Salma"]
NAMES_EVAL = ["Rohan", "Soham", "Aman", "Geeta", "Deepak", "Shabnam", "Harish", "Pooja", "Vikram", "Nazia",
              "Prakash", "Anjali", "Sonu", "Rekha"]
AMOUNTS_BANK = [50, 80, 150, 200, 250, 300, 450, 500, 700, 1000, 1200, 1500, 2500, 3000]
AMOUNTS_EVAL = [40, 60, 120, 180, 220, 350, 400, 600, 750, 800, 900, 1100, 1800, 2200, 4000]


def seed(intent, names, amounts, rng):
    s = {"intent": intent}
    if intent in ("credit", "payment", "deduct", "balance", "remind", "credit_items"):
        s["person"] = rng.choice(names)
    if intent in ("credit", "payment", "deduct"):
        s["amount"] = rng.choice(amounts)
    if intent == "credit_items":
        item, unit = rng.choice(ITEMS)
        qty = rng.choice([1, 2, 3, 5, 0.5])
        rate = rng.choice([20, 30, 40, 45, 50, 60, 120, 150])
        s.update(item=item, unit=unit, qty=qty, rate=rate, amount=qty * rate)
    if intent == "other":
        s["topic"] = rng.choice(OTHER_TOPICS).format(person=rng.choice(names), amount=rng.choice(amounts))
    return s


def label(s):
    """Normalised action label (what the NLU must output)."""
    intent = {"credit_items": "credit", "deduct": "payment"}.get(s["intent"], s["intent"])
    a = {"intent": intent}
    for k in ("person", "amount"):
        if k in s:
            a[k] = s[k]
    return a


def ask(s, style, n=3):
    meaning = INTENTS[s["intent"]].format(**{k: s.get(k, "") for k in ("person", "amount", "qty", "unit",
                                                                        "item", "rate", "topic")})
    prompt = (f"You help build a test set for a voice app used by Indian kirana shopkeepers.\n"
              f"Meaning to express: {meaning}.\nSpeaking style: {style}.\n"
              f"Write {n} DIFFERENT natural spoken sentences a shopkeeper would say to the app with exactly this "
              f"meaning. Keep the customer name exactly as given (you may write it in Devanagari or Roman to match "
              f"the style). Amounts may be said in digits or in words. Do not add any other numbers.\n"
              f'Reply as JSON: {{"sentences": ["...", "...", "..."]}}')
    body = {"model": MODEL, "temperature": 0.9, "max_tokens": 400,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"}}
    r = httpx.post(URL, json=body, timeout=120)
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"]
    return [x.strip() for x in json.loads(txt).get("sentences", []) if isinstance(x, str) and x.strip()][:n]


def valid(s, text):
    """Discard paraphrases that lost or changed the name or the amount."""
    if "person" in s:
        words = re.findall(r"[^\s,.!?।]+", text)
        if not any(T.names_match(w, s["person"]) for w in words):
            return False
    if s["intent"] == "credit_items":
        nums = re.findall(r"\d+(?:\.\d+)?", T.normalize_numbers(text))
        return str(s["rate"]) in nums or str(int(s["rate"])) in nums
    if "amount" in s:
        nums = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", T.normalize_numbers(text).replace(",", ""))}
        return float(s["amount"]) in nums
    if s["intent"] in ("total", "summary", "undo", "yes", "no", "other"):
        return not re.search(r"\d{3,}", T.normalize_numbers(text)) or s["intent"] == "other"
    return True


def build(kind):
    rng = random.Random(7 if kind == "bank" else 2026)
    names = NAMES_BANK if kind == "bank" else NAMES_EVAL
    amounts = AMOUNTS_BANK if kind == "bank" else AMOUNTS_EVAL
    per_intent = (18 if kind == "bank" else 6)       # seeds per intent
    if kind == "bank":
        per_intent_other = 30                         # many varied non-ledger examples, incl. traps
    rows, t0 = [], time.time()
    for intent in INTENTS:
        for i in range(per_intent_other if (kind == "bank" and intent == "other") else per_intent):
            s = seed(intent, names, amounts, rng)
            style = STYLES[(i * 5 + len(intent)) % len(STYLES)]
            try:
                sents = ask(s, style)
            except Exception as e:
                print("  skip", intent, e, flush=True)
                continue
            for text in sents:
                if valid(s, text):
                    rows.append({"text": text, "actions": [label(s)], "style": style.split(",")[0], "seed": s})
        print(f"{kind}: {intent:13} total rows {len(rows)}  ({time.time() - t0:.0f}s)", flush=True)
    # multi-command utterances (eval only): two seeds joined the way people chain them
    if kind == "eval":
        for i in range(20):
            a, b = seed("credit", names, amounts, rng), seed(rng.choice(["payment", "deduct"]), names, amounts, rng)
            if b["person"] == a["person"]:
                continue
            meaning = (f"two things in ONE sentence: first subtract {b['amount']} rupees from {b['person']}'s "
                       f"account (they paid), and then add {a['amount']} rupees credit for {a['person']}")
            INTENTS["_multi"] = meaning
            try:
                sents = ask({"intent": "_multi"}, STYLES[i % len(STYLES)], n=2)
            except Exception:
                continue
            for text in sents:
                if valid(b, text) and valid(a, text):
                    rows.append({"text": text, "actions": [label(b), label(a)], "style": "multi", "seed": [b, a]})
        print(f"{kind}: multi total rows {len(rows)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{kind}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", OUT / f"{kind}.jsonl", len(rows))


if __name__ == "__main__":
    build(sys.argv[1])
