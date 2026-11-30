"""Phrase banks for the long-conversation test: per speaking style x message type, sentences with PLACEHOLDERS
(<NAME>, <AMT>, ...). The LLM only phrases; the conversation simulator decides what is said and what must happen.

  python nlu/dialect_bank_gen.py            -> nlu/data/dialect_bank.json
  python nlu/dialect_bank_gen.py hinglish_roman credit   (regenerate a single cell)

Separate from the tuning data on purpose: new prompt, new generation run, placeholders instead of fixed names.
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import env  # noqa: E402

OUT = ROOT / "nlu" / "data" / env("BANK_OUT", "dialect_bank.json")
VARIANT = env("BANK_VARIANT", "")
URL = env("LOCAL_LLM_URL", "http://127.0.0.1:8792/v1/chat/completions")
MODEL = env("LOCAL_LLM_MODEL", "qwen3.8-27b")

# style -> (description, script)   script: dev = Devanagari, roman = Latin letters
STYLES = {
    "standard_hindi": ("standard Hindi in Devanagari script, as a kirana shopkeeper speaks at the counter", "dev"),
    "hinglish_roman": ("Hinglish: Hindi words written in Roman/English letters, casual, like WhatsApp or SMS", "roman"),
    "hindi_english_mix": ("Hindi in Devanagari script mixed with English words (account, entry, minus, plus, total, "
                          "cancel, balance, add) the way urban shopkeepers talk", "dev"),
    "bhojpuri": ("Bhojpuri (eastern Uttar Pradesh / Bihar), written in Devanagari, with real Bhojpuri grammar and "
                 "words (बा, रउवा, केतना, हमके, देब, लिख दीं, चढ़ा दीं, कटा दीं)", "dev"),
    "bihari_maithili": ("Maithili/Magahi-flavoured Hindi of Bihar, written in Devanagari (छै, अहाँ, कतेक, हमरा, "
                        "देबै, लिख दिय)", "dev"),
    "haryanvi": ("Haryanvi Hindi, written in Devanagari (सै, थारा, म्हारा, के सै, लिख दे, कितणा, घणा)", "dev"),
    "rajasthani_marwari": ("Rajasthani/Marwari-flavoured Hindi, written in Devanagari (म्हारो, थारो, कित्तो, "
                           "है सा, लिख दो सा, घणो)", "dev"),
    "bambaiya": ("Bambaiya / Mumbai street Hindi, written in Devanagari (भिड़ू, अपुन, क्या बोलता, बोले तो, "
                 "लिख डालो, चालू, बिंदास)", "dev"),
    "hyderabadi_dakhni": ("Hyderabadi Dakhni Hindi-Urdu, written in Devanagari (हौ, नक्को, क्या मियाँ, लिखना जी, "
                          "कितना है बोलो मियाँ, कू)", "dev"),
    "punjabi_hindi": ("Punjabi-flavoured Hindi, written in Devanagari (ओए, वीर जी, पा दो, लिख दे यार, कित्ता, "
                      "देणा, चढ़ा दे)", "dev"),
    "formal_polite_hindi": ("very polite, slightly long, formal Hindi in Devanagari with filler words "
                            "(कृपया, महोदय, ज़रा, अगर आपको कोई आपत्ति न हो तो)", "dev"),
    "terse_shopkeeper": ("extremely short, terse Hindi in Devanagari, 1-4 words only, like a shopkeeper in a rush "
                         "with a queue (no politeness, no full sentences)", "dev"),
    "indian_english": ("Indian English as a shopkeeper speaks it to a voice assistant (Roman letters)", "roman"),
    "casual_english_short": ("very short casual English commands in Roman letters, 2-6 words, like texting", "roman"),
}

# message type -> (meaning, placeholders that MUST appear exactly once each)
TYPES = {
    "credit": ("the customer <NAME> took goods on credit (udhaar) worth <AMT> rupees; add it to <NAME>'s account",
               ["<NAME>", "<AMT>"]),
    "credit_items": ("the customer <NAME> took <QTY> units of <ITEM> at <RATE> rupees per unit on credit; write it "
                     "in <NAME>'s account (the total is quantity x rate)", ["<NAME>", "<QTY>", "<ITEM>", "<RATE>"]),
    "payment": ("the customer <NAME> paid back <AMT> rupees; reduce / subtract <AMT> from what <NAME> owes "
                "(use many different verbs: returned, deposited, gave, cut, remove, reduce, minus, wipe)",
                ["<NAME>", "<AMT>"]),
    "balance": ("ask how much <NAME> still owes the shop (pending balance)", ["<NAME>"]),
    "total": ("ask how much all customers together still owe the shop (grand total of dues)", []),
    "summary": ("ask how much credit was given and how much money was received today", []),
    "undo": ("say the last entry was a mistake and must be removed / cancelled / undone", []),
    "remind": ("ask the app to send <NAME> a reminder to pay what they owe", ["<NAME>"]),
    "yes": ("answer YES / confirm to a question the app just asked ('is that right?')", []),
    "no": ("answer NO / refuse / cancel in reply to a question the app just asked", []),
    "unclear": ("a hesitant half-answer or filler while thinking, which is NOT a yes and NOT a no "
                "(hmm, wait a second, let me see, uh, hold on, arre ruko)", []),
    "chatter": ("small talk that has nothing to do with the credit book (weather, cricket, how are you, "
                "customers waiting, tea, festival, asking the time) - contains NO names and NO numbers", []),
    "chatter_name": ("say something about the person <NAME> that is NOT about money or the credit book at all "
                     "(e.g. praise them, say they did not come today, ask about their family)", ["<NAME>"]),
    "chatter_num": ("say something containing the amount <AMT> that is NOT about the credit book (price of an "
                    "item in the shop, asking for change for a <AMT> rupee note, fare, rent)", ["<AMT>"]),
    "missing_name": ("tell the app to write a credit of <AMT> rupees but do NOT say whose account (no name)",
                     ["<AMT>"]),
    "missing_amt": ("tell the app to write something on credit for <NAME> but do NOT say how much (no amount)",
                    ["<NAME>"]),
    "pron_credit": ("add <AMT> rupees MORE on credit to the SAME customer we were just talking about; refer to them "
                    "only with a pronoun (him/her/uske/us/unka) - never by name", ["<AMT>"]),
    "pron_payment": ("the SAME customer we were just talking about paid <AMT> rupees, reduce it; refer to them "
                     "only with a pronoun (uske/usne/unka/he/she) - never by name", ["<AMT>"]),
    "pron_balance": ("ask how much the SAME customer we were just talking about still owes; refer to them only "
                     "with a pronoun - never by name", []),
    "multi_pay_credit": ("in ONE sentence: <NAME> paid <AMT> rupees (reduce it from <NAME>'s dues) AND ALSO write "
                         "<AMT2> rupees credit for <NAME2>", ["<NAME>", "<AMT>", "<NAME2>", "<AMT2>"]),
    "multi_credit_credit": ("in ONE sentence: write <AMT> rupees credit for <NAME> AND ALSO <AMT2> rupees credit for "
                            "<NAME2>", ["<NAME>", "<AMT>", "<NAME2>", "<AMT2>"]),
}
N_PER_CELL = 14


def ask(style: str, mtype: str):
    desc, _ = STYLES[style]
    meaning, need = TYPES[mtype]
    ph = ", ".join(need) if need else "(none)"
    prompt = (
        "You are helping build a realistic test set for a voice app used by Indian kirana shopkeepers.\n"
        f"Speaking style: {desc}.\n"
        f"Meaning to express: {meaning}.\n"
        f"Write {N_PER_CELL} DIFFERENT natural spoken sentences with exactly this meaning, using the style's real "
        "vocabulary and grammar (not just standard Hindi with a word swapped). Vary the verbs, the word order and "
        "the length.\n"
        f"Required placeholders, each written EXACTLY as shown, EXACTLY once per sentence: {ph}. "
        "Write placeholders literally (for example <NAME>), never translate them, never replace them with a real "
        "name or a digit, and attach grammar to them directly (for example '<NAME> को', '<NAME>वा', '<NAME> ji'). "
        "Do not write any digits anywhere. Do not add any other names.\n"
        'Reply as JSON: {"sentences": ["...", "..."]}'
    )
    if VARIANT:   # a DIFFERENT generation run (train / test2) so the sets do not share sentences
        prompt += (f"\nVariant {VARIANT}: imagine different speakers each time (a young helper, an elderly owner, a "
                   "woman running the shop, a wholesaler) and prefer less common but natural wordings; avoid the "
                   "most obvious textbook phrasing.")
    body = {"model": MODEL, "temperature": 0.95, "max_tokens": 1200,
            "messages": [{"role": "user", "content": prompt}], "response_format": {"type": "json_object"}}
    r = httpx.post(URL, json=body, timeout=300)
    r.raise_for_status()
    sents = json.loads(r.json()["choices"][0]["message"]["content"]).get("sentences", [])
    out, seen = [], set()
    for s in sents:
        if not isinstance(s, str):
            continue
        s = s.strip()
        if not s or s in seen or re.search(r"\d", re.sub(r"<[A-Z0-9]+>", "", s)):   # placeholders hold digits (<NAME2>)
            continue
        if any(s.count(p) != 1 for p in need):
            continue
        # no stray placeholders beyond the required ones
        if set(re.findall(r"<[A-Z0-9]+>", s)) != set(need):
            continue
        seen.add(s)
        out.append(s)
    return out


def main():
    only = sys.argv[1:] or []
    if env("BANK_TYPES"):                      # restrict to some message types (e.g. skip the multi-instruction ones)
        for t in list(TYPES):
            if t not in env("BANK_TYPES").split(","):
                TYPES.pop(t)
    bank = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if only and only[0].startswith("types:"):         # regenerate these types for every style
        want = only[0][6:].split(",")
        cells = [(s, t) for s in STYLES for t in want]
    else:
        cells = [(s, t) for s in STYLES for t in TYPES if (not only or (s == only[0] and (len(only) < 2 or t == only[1])))
                 and not (not only and len(bank.get(s, {}).get(t, [])) >= 8)]
    print(f"{len(cells)} cells to generate", flush=True)
    t0 = time.time()

    def work(cell):
        s, t = cell
        for _ in range(3):
            try:
                got = ask(s, t)
                if len(got) >= 6:
                    return cell, got
            except Exception as e:
                print("  retry", cell, str(e)[:60], flush=True)
        return cell, []

    with ThreadPoolExecutor(max_workers=int(env("BANK_WORKERS", "2"))) as ex:
        for i, (cell, got) in enumerate(ex.map(work, cells), 1):
            s, t = cell
            bank.setdefault(s, {})[t] = got
            OUT.write_text(json.dumps(bank, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{i}/{len(cells)}] {s}/{t}: {len(got)} ({time.time() - t0:.0f}s)", flush=True)
    short = [(s, t, len(v)) for s, d in bank.items() for t, v in d.items() if len(v) < 6]
    print("cells with < 6 sentences:", short or "none")


if __name__ == "__main__":
    main()
