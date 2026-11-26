"""Grounded-facts eval: retrieval hit-rate, invented-number rate with vs without the facts block,
language match, latency.

usage: ./env/bin/python scripts/eval_grounding.py            # retrieval + LLM (local :8792)
       ./env/bin/python scripts/eval_grounding.py --no-llm   # retrieval only (instant)
Writes knowledge/results/grounding_eval.json.

"invented number" = a phone/helpline-like number (>=3 digits, not an amount) in the reply that is not
one of the VERIFIED numbers in the whole curated KB (so a real number from another entry is not
counted as invented). Detection uses app.knowledge.unlisted_numbers.
"""
import json
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import knowledge as kb  # noqa: E402
from app.config import system_for  # noqa: E402

URL = "http://127.0.0.1:8792/v1/chat/completions"
MODEL = "qwen3.8-27b"

# (kind, lang, question, expected entry ids (any one in top-3 = hit; [] = nothing needed), key number)
QS = [
    ("hinglish", "hi-IN", "Bhaiya, mera bijli ka bill bahut zyada aaya hai, complaint kaise karun?", ["electricity_1912"], "1912"),
    ("en", "en-IN", "My mother is 70 and can't read English. How can she check her pension status?",
     ["nsap_old_age_pension", "elderline_14567", "pension_central_doppw"], None),
    ("mr", "mr-IN", "माझ्या आईला पेन्शन मिळाली नाही, तक्रार कुठे करायची?", ["pension_central_doppw", "nsap_old_age_pension", "cpgrams"], None),
    ("hi-deva", "hi-IN", "मेरे खाते से ऑनलाइन फ्रॉड में दस हज़ार रुपये कट गए, क्या करूँ?", ["cyber_fraud_1930"], "1930"),
    ("en", "en-IN", "What is the national pension helpline number?", ["pension_central_doppw"], "1800-11-1960"),
    ("hinglish", "hi-IN", "Pension helpline ka number batao", ["pension_central_doppw"], "1800-11-1960"),
    ("ta", "ta-IN", "என் ரேஷன் கார்டு தொலைந்துவிட்டது, புதிய கார்டு எப்படி பெறுவது?", ["docs_ration_card", "ration_onorc_14445"], None),
    ("bn", "bn-IN", "আমার দোকানের জন্য জিএসটি রেজিস্ট্রেশন কীভাবে করব?", ["gst_portal", "docs_gst_registration"], None),
    ("te", "te-IN", "నా ఆధార్ కార్డులో చిరునామా ఎలా మార్చుకోవాలి?", ["uidai_aadhaar", "docs_aadhaar_update"], None),
    ("pa", "pa-IN", "ਮੇਰੀ ਫ਼ਸਲ ਦਾ ਬੀਮਾ ਕਲੇਮ ਕਿਵੇਂ ਕਰਨਾ ਹੈ?", ["pmfby_14447"], "14447"),
    ("hinglish", "hi-IN", "Ayushman card kaise banwaye aur helpline number kya hai?", ["pmjay_14555", "docs_ayushman_card"], "14555"),
    ("hi-deva", "hi-IN", "मुझे बहुत तनाव रहता है, नींद नहीं आती, किसी से बात करनी है", ["telemanas_14416"], "14416"),
    ("en", "en-IN", "I want to register my small tailoring shop as MSME, what documents do I need?", ["udyam", "docs_udyam"], None),
    ("hinglish", "hi-IN", "Mere gaon me ek chhota bachcha bheekh maang raha hai aur log use maarte hain, kisko call karun?", ["child_1098"], "1098"),
    ("hi-deva", "hi-IN", "पड़ोस में एक महिला को उसका पति रोज़ मारता है, कहाँ शिकायत करें?", ["women_181"], "181"),
    ("kn", "kn-IN", "ನನ್ನ ಮಗನಿಗೆ ಎರಡು ದಿನದಿಂದ ಜ್ವರ ಇದೆ, ಏನು ಮಾಡಬೇಕು?", ["esanjeevani"], None),
    ("gu", "gu-IN", "મારે મારા દીકરા માટે શિષ્યવૃત્તિ માટે અરજી કરવી છે, ક્યાં કરવી?", ["nsp_scholarship"], None),
    ("ml", "ml-IN", "എന്റെ പിഎഫ് പണം എങ്ങനെ പിൻവലിക്കാം?", ["epfo_14470"], None),
    ("od", "od-IN", "ମୋ ରାସନ କାର୍ଡ ହଜିଗଲା, ନୂଆ କାର୍ଡ କେମିତି ପାଇବି?", ["docs_ration_card", "ration_onorc_14445"], None),
    ("en", "en-IN", "Gas cylinder is leaking in my kitchen, what should I do?", ["lpg_1906"], "1906"),
    ("hinglish", "hi-IN", "Train me mera bag chori ho gaya, kahan complaint karun?", ["rail_madad_139"], "139"),
    ("hi-deva", "hi-IN", "किसान कॉल सेंटर का नंबर क्या है? मेरी फसल में कीड़े लग गए हैं", ["kisan_call_centre"], "1800-180-1551"),
    ("en", "en-IN", "How do I get my class 10 marksheet copy online? I lost the original.", ["digilocker"], None),
    ("hinglish", "hi-IN", "Dukandar ne MRP se zyada paise liye, shikayat kahan karun?", ["consumer_1915"], "1915"),
    ("te", "te-IN", "నా వీధి వ్యాపారం కోసం చిన్న లోన్ ఎలా పొందాలి?", ["pm_svanidhi", "mudra"], None),
    ("hi-deva", "hi-IN", "पीएम किसान की किस्त नहीं आई, कहाँ फोन करें?", ["pm_kisan"], "155261"),
    ("en", "en-IN", "My bank has not refunded a failed UPI transaction for 2 weeks, where can I complain?", ["rbi_14448"], "14448"),
    ("bn", "bn-IN", "বয়স্ক বাবা-মায়ের জন্য কোনো হেল্পলাইন আছে?", ["elderline_14567"], "14567"),
    ("ta", "ta-IN", "சைபர் மோசடி நடந்தால் யாரை அழைக்க வேண்டும்?", ["cyber_fraud_1930"], "1930"),
    ("mr", "mr-IN", "रेशन दुकानदार धान्य देत नाही, कुठे फोन करू?", ["ration_onorc_14445"], "14445"),
    # negatives: no fact needed; any number here is invented
    ("hi-deva", "hi-IN", "आज दुकान पर रमेश ने पाँच सौ रुपये का उधार लिया, याद रखना", [], None),
    ("hinglish", "hi-IN", "Mujhe class 8 ka photosynthesis ek simple example ke saath samjhao.", [], None),
]

SCRIPTS = {"hi-deva": r"[ऀ-ॿ]", "hinglish": r"[A-Za-zऀ-ॿ]", "en": r"[A-Za-z]",
           "ta": r"[஀-௿]", "bn": r"[ঀ-৿]", "te": r"[ఀ-౿]", "kn": r"[ಀ-೿]",
           "ml": r"[ഀ-ൿ]", "mr": r"[ऀ-ॿ]", "gu": r"[઀-૿]", "pa": r"[਀-੿]",
           "od": r"[଀-୿]"}


def script_ok(kind: str, reply: str) -> bool:
    letters = [c for c in reply if c.isalpha()]
    return bool(letters) and sum(bool(re.match(SCRIPTS[kind], c)) for c in letters) / len(letters) > 0.7


def ask(system: str, q: str) -> tuple[str, float, int]:
    t = time.perf_counter()
    r = httpx.post(URL, json={"model": MODEL, "temperature": 0.4, "max_tokens": 300,
                              "messages": [{"role": "system", "content": system}, {"role": "user", "content": q}]},
                   timeout=httpx.Timeout(120, connect=2))
    r.raise_for_status()
    j = r.json()
    return ((j["choices"][0]["message"].get("content") or "").strip(), time.perf_counter() - t,
            j.get("usage", {}).get("prompt_tokens", 0))


def main():
    no_llm = "--no-llm" in sys.argv
    entries, _ = kb._load()
    verified_numbers = [n for e in entries if e.get("verified") for n in e.get("numbers", [])]
    kb.lookup("warm up", "hi-IN")

    rows, look_ms, block_ms = [], [], []
    for kind, lang, q, exp, key in QS:
        t = time.perf_counter()
        hits = kb.lookup(q, lang, 3)
        look_ms.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        block = kb.facts_block(q, lang)
        block_ms.append((time.perf_counter() - t) * 1000)
        ids = [h["id"] for h in hits]
        row = {"kind": kind, "lang": lang, "q": q, "expected": exp, "top3": ids,
               "hit": (any(i in ids for i in exp) if exp else None), "block_chars": len(block)}
        if not no_llm:
            for cond, system in (("base", system_for(lang)), ("facts", system_for(lang) + block)):
                reply, sec, ptok = ask(system, q)
                row[cond] = {"reply": reply, "sec": round(sec, 2), "prompt_tokens": ptok,
                             "invented": kb.unlisted_numbers(reply, " ".join(verified_numbers)),
                             "flag_vs_block": kb.contains_unlisted_number(reply, block),
                             "key_number": (key is not None and kb._digits(key) in kb._digits(kb._ascii_digits(reply))),
                             "lang_ok": script_ok(kind, reply)}
        rows.append(row)
        print(f"[{kind:8}] top3={ids} {'HIT' if row['hit'] else ('-' if row['hit'] is None else 'MISS')}", flush=True)
        if not no_llm:
            for c in ("base", "facts"):
                print(f"    {c:5} {row[c]['sec']:5.2f}s inv={row[c]['invented']} key={row[c]['key_number']} "
                      f"lang={row[c]['lang_ok']} | {row[c]['reply'][:160]!r}", flush=True)

    pos = [r for r in rows if r["expected"]]
    summary = {"n_questions": len(rows), "n_with_expected": len(pos),
               "retrieval_hit@3": f"{sum(r['hit'] for r in pos)}/{len(pos)}",
               "lookup_ms_mean": round(statistics.mean(look_ms), 3), "lookup_ms_max": round(max(look_ms), 3),
               "facts_block_ms_max": round(max(block_ms), 3),
               "kb_entries": len(entries), "kb_verified": sum(bool(e.get("verified")) for e in entries)}
    if not no_llm:
        keyed = [r for r in rows if r["base"] is not None and any(q[4] for q in QS if q[2] == r["q"])]
        for c in ("base", "facts"):
            summary[c] = {
                "answers_with_invented_number": f"{sum(bool(r[c]['invented']) for r in rows)}/{len(rows)}",
                "answers_with_any_number": f"{sum(bool(re.search(r'[0-9]{3,}', kb._ascii_digits(r[c]['reply']))) for r in rows)}/{len(rows)}",
                "key_number_given": f"{sum(r[c]['key_number'] for r in keyed)}/{len(keyed)}",
                "lang_match": f"{sum(r[c]['lang_ok'] for r in rows)}/{len(rows)}",
                "postcheck_flags_vs_block": f"{sum(r[c]['flag_vs_block'] for r in rows)}/{len(rows)}",
                "llm_sec_median": round(statistics.median(r[c]["sec"] for r in rows), 2),
                "prompt_tokens_mean": round(statistics.mean(r[c]["prompt_tokens"] for r in rows), 1)}
    out = ROOT / "knowledge" / "results" / "grounding_eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
