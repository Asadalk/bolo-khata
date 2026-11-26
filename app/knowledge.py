"""Grounded facts: helplines, portals and document lists come from curated JSON, never model memory.

    from app.knowledge import facts_block, contains_unlisted_number
    block = facts_block(transcript, lang)            # append to the system prompt
    ...
    if contains_unlisted_number(reply, block): ...   # reply has a phone number that is not in the facts

Data: knowledge/*.json  ({"entries": [{id, track, kind, title, fact, numbers, urls, aliases{lang: [...]},
source, verified, ...}]}). Only verified entries can put numbers in front of the LLM; unverified entries
with numbers are never shown; unverified entries without numbers are shown as "general guidance".

Retrieval is zero-dependency alias matching (Indic scripts: substring, so suffixes like "पेंशनसाठी" still
match; Latin/Hinglish: word-prefix match on a spelling skeleton so "bijlee"/"bijli", "aadhar"/"aadhaar"
collide). ~0.1-0.5 ms per query.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge"

# nukta, ZWJ/ZWNJ, chandrabindu->anusvara: spelling variants that STT/users mix freely
_DROP = dict.fromkeys(map(ord, "़়਼઼଼಼‌‍­"), None)
_DROP[ord("ँ")] = "ं"
_LATIN = re.compile(r"[a-z]")

# words that mean "which documents / papers do I need"
_DOC_WORDS = ["document", "documents", "papers", "kagaj", "kagaz", "kaagaz", "kaagaj", "dastavej",
              "दस्तावेज", "कागज", "कागजात", "कागदपत्र", "নথি", "কাগজ", "ডকুমেন্ট", "ஆவண", "ஆவணங்கள்",
              "పత్రాలు", "కాగితాలు", "ದಾಖಲೆ", "രേഖ", "દસ્તાવેજ", "કાગળ", "ਦਸਤਾਵੇਜ", "କାଗଜପତ୍ର", "ଦଲିଲ"]

_LANG_KEY = {"hi-IN": ("hi", "hinglish"), "en-IN": ("en", "hinglish"), "bn-IN": ("bn",), "ta-IN": ("ta",),
             "te-IN": ("te",), "kn-IN": ("kn",), "ml-IN": ("ml",), "mr-IN": ("mr",), "gu-IN": ("gu",),
             "pa-IN": ("pa",), "od-IN": ("od",)}


def _ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in text)


def normalize(text: str) -> str:
    text = _ascii_digits(unicodedata.normalize("NFC", text or "")).lower().translate(_DROP)
    # keep letters, digits and combining marks (Indic vowel signs); everything else is a space
    out = [c if (c.isalnum() or unicodedata.category(c).startswith("M")) else " " for c in text]
    return " ".join("".join(out).split())


def skeleton(text: str) -> str:
    """Romanised-Hindi spelling skeleton: bijlee/bijli, aadhaar/adhar, zyada/jyada, pension/penshan-ish."""
    s = text.replace("ee", "i").replace("oo", "u")
    s = re.sub(r"([bcdfgjklmnpqrstvwxyz])h", r"\1", s)
    s = s.replace("w", "v").replace("z", "j").replace("q", "k")
    return re.sub(r"([a-z])\1+", r"\1", s)


@lru_cache(maxsize=1)
def _load() -> tuple[list[dict], list[list[tuple]]]:
    entries, index = [], []
    for f in sorted(KB_DIR.glob("*.json")):
        for e in json.loads(f.read_text(encoding="utf-8")).get("entries", []):
            alias_list = []
            for lang, words in e.get("aliases", {}).items():
                for w in words + [e["title"]] * (lang == "en"):
                    a = normalize(w)
                    if not a:
                        continue
                    latin = bool(_LATIN.search(a)) or a.isdigit()
                    if latin:
                        a = skeleton(a)
                    elif len(a) >= 4 and unicodedata.category(a[-1]) in ("Mn", "Mc"):
                        a = a[:-1]  # stem: వ్యాపారి ~ వ్యాపారం, पेंशनर ~ पेंशन; final vowel sign varies with case/suffix
                    weight = 1.0 + 0.5 * (a.count(" ")) + min(len(a), 15) / 30
                    alias_list.append((a, latin, weight, lang))
            # dedupe (title often repeats an alias)
            seen, uniq = set(), []
            for t in alias_list:
                if t[0] not in seen:
                    seen.add(t[0])
                    uniq.append(t)
            entries.append(e)
            index.append(uniq)
    return entries, index


def reload() -> None:
    _load.cache_clear()


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _indic_in(a: str, q: str) -> bool:
    """Substring match that may not start right after a virama (so Bengali রেশন does not hit
    inside রেজিস্ট্রেশন, where র is the second half of a conjunct)."""
    i = q.find(a)
    while i != -1:
        if i == 0 or "VIRAMA" not in unicodedata.name(q[i - 1], ""):
            return True
        i = q.find(a, i + 1)
    return False


def lookup(query: str, lang: str = "", k: int = 3) -> list[dict]:
    """Top-k curated entries for a user utterance (any Indian language / Hinglish / English).
    Each result is the entry dict plus "score". Empty list = nothing relevant."""
    entries, index = _load()
    q = normalize(query)
    if not q:
        return []
    qs = f" {skeleton(q)} "
    qn = set(re.findall(r"\d{3,}", q.replace(" ", "")) + re.findall(r"\d{3,}", q))
    want_docs = any(w in q or f" {w}" in qs for w in _DOC_WORDS)
    pref = _LANG_KEY.get(lang, ())
    scored = []
    for e, aliases in zip(entries, index):
        score = 0.0
        for a, latin, w, alang in aliases:
            if latin:
                hit = (f" {a} " in qs) if len(a) <= 3 else (f" {a}" in qs)
                if not hit and " " in a:  # "cylinder leak" ~ "cylinder is leaking": all words, any order
                    words = a.split()
                    if all((f" {x} " in qs) if len(x) <= 3 else (f" {x}" in qs) for x in words):
                        hit, w = True, w * 0.8
            else:
                hit = (f" {a} " in f" {q} ") if len(a) <= 2 else _indic_in(a, q)
            if hit:
                score += w + (0.2 if alang in pref else 0.0)
        if qn and any(_digits(n) in qn for n in e.get("numbers", [])):
            score += 3.0
        if score and e.get("kind") == "documents":
            score += 1.5 if want_docs else -0.5
        if score >= 1.0:
            scored.append((score + 0.01 * bool(e.get("verified")), e))
    scored.sort(key=lambda t: -t[0])
    return [{**e, "score": round(s, 2)} for s, e in scored[:k]]


HEADER = ("\n\nGROUNDED FACTS (from the app's curated, checked list). Use ONLY these for any phone number, "
          "helpline, website, scheme name or document list. Never give a number or website that is not written "
          "here, and never guess one. If the user needs a number or website that is not here, say you do not "
          "have the verified number and point them to the official website below or the nearest Common Service "
          "Centre; for emergencies 112. Translate the facts into the user's language but copy numbers and "
          "websites exactly.\n")
NO_HIT = ("\n\nGROUNDED FACTS: none matched this question. If (and only if) the user asks for a helpline, "
          "phone number or website, say you do not have the verified number and suggest the nearest Common "
          "Service Centre or the official office; for emergencies the number is 112. Never invent a number.")


def facts_block(query: str, lang: str = "", k: int = 3) -> str:
    """Text to append to the system prompt for this turn."""
    lines, ids = [], set()
    for e in lookup(query, lang, k):
        if e.get("verified"):
            lines.append(f"- {e['title']}: {e['fact']}")
        elif not e.get("numbers"):
            lines.append(f"- {e['title']} (general guidance; varies by state, tell the user to confirm at the "
                         f"office or portal): {e['fact']}")
        else:
            continue  # unverified number: never shown to the model
        ids.add(e["id"])
    if not lines:
        return NO_HIT
    if "emergency_112" not in ids:
        lines.append("- Emergency (police, fire, ambulance): 112.")
    return HEADER + "\n".join(lines)


# ---------------- post-check: did the reply invent a number? ----------------
_NUM = re.compile(r"\+?\d+(?:[ \-.]\d+)*")
_AMOUNT_AFTER = ("rupee", "rupay", "rupai", "rs", "lakh", "lac", "crore", "percent", "%", "kg", "km", "hour",
                 "minute", "day", "year", "saal", "sal ", "din", "ghant", "रुप", "लाख", "करोड़", "करोड", "प्रतिशत",
                 "किलो", "घंट", "मिनट", "दिन", "साल", "वर्ष", "टाका", "টাকা", "লাখ", "ரூபாய", "லட்ச", "రూపాయ",
                 "లక్ష", "ರೂಪಾಯ", "ಲಕ್ಷ", "രൂപ", "ലക്ഷ", "રૂપિય", "લાખ", "ਰੁਪਏ", "ਲੱਖ", "ଟଙ୍କା", "ଲକ୍ଷ")
_AMOUNT_BEFORE = ("₹", "rs", "rs.", "inr", "रु", "रु.")


def _allowed(facts) -> set[str]:
    if isinstance(facts, (list, tuple)):
        text = " ".join(" ".join(e.get("numbers", [])) + " " + e.get("fact", "") for e in facts)
    else:
        text = facts or ""
    text = _ascii_digits(text)
    allowed = set()
    for m in _NUM.finditer(text):
        allowed.add(_digits(m.group()))
        allowed.update(re.findall(r"\d+", m.group()))
    return allowed


def unlisted_numbers(reply: str, facts) -> list[str]:
    """Phone/helpline-like numbers (>=3 digits) in `reply` that do not appear in `facts`
    (facts = the facts_block string, or a list of entries from lookup()). Amounts, years-with-units,
    times and short numbers are ignored."""
    allowed = _allowed(facts)
    text = _ascii_digits(unicodedata.normalize("NFC", reply or ""))
    low = text.lower()
    bad = []
    for m in _NUM.finditer(text):
        raw, joined = m.group(), _digits(m.group())
        if len(joined) < 3 or joined in allowed:
            continue
        after = low[m.end():m.end() + 12].lstrip(" -,.")
        before = low[max(0, m.start() - 5):m.start()].rstrip()
        if after.startswith(_AMOUNT_AFTER) or before.endswith(_AMOUNT_BEFORE) or low[m.end():m.end() + 1] == ",":
            continue
        groups = re.findall(r"\d+", raw)
        if all(g in allowed or len(g) < 3 for g in groups):
            continue  # e.g. "1930 112" spoken back-to-back
        bad.append(raw.strip())
    return bad


def contains_unlisted_number(reply: str, facts) -> bool:
    return bool(unlisted_numbers(reply, facts))


# ---------------- optional: expose as an LLM tool ----------------
TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "official_info",
        "description": "Look up verified Indian government helpline numbers, official websites, scheme facts and "
                       "required documents. Call this before giving ANY phone number, website or document list.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "what the user needs, in their own words"}},
            "required": ["query"]},
    },
}


def tool_official_info(query: str, lang: str = "") -> dict:
    hits = [e for e in lookup(query, lang, 3) if e.get("verified") or not e.get("numbers")]
    return {"ok": bool(hits), "facts": [
        {"title": e["title"], "fact": e["fact"], "verified": bool(e.get("verified"))} for e in hits]
        or [{"title": "none", "fact": "No verified entry. Do not give a number; emergency is 112."}]}


if __name__ == "__main__":
    import sys
    import time

    q = " ".join(sys.argv[1:]) or "bijli ka bill bahut zyada aaya hai"
    t = time.perf_counter()
    res = lookup(q, "hi-IN")
    print(f"{(time.perf_counter() - t) * 1000:.2f} ms", [(e["id"], e["score"]) for e in res])
    print(facts_block(q, "hi-IN"))
