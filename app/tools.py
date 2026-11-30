"""Tools the voice bot can call. Code does every calculation; the LLM only picks the tool,
fills the arguments and phrases the result.

Add a tool (PS day) = one decorated function:

    @tool("mandi_price", "Today's price of a crop in a mandi.",
          {"crop": {"type": "string"}, "mandi": {"type": "string"}}, required=["crop"])
    def mandi_price(crop, mandi=""):
        return {"crop": crop, "price_per_quintal": 2150}

Return a dict (ok=True is added) or raise ToolError("why") -> {"ok": False, "error": ...}.
The LLM sees schemas() and the JSON result; run(name, args) executes one call.
"""
import ast
import difflib
import json
import logging
import operator
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from .config import ROOT, env

log = logging.getLogger("tools")
IST = ZoneInfo("Asia/Kolkata")


class ToolError(Exception):
    """Raise inside a tool for an expected failure the bot should tell the user about."""


class NeedsConfirmation(Exception):
    """Raise when the user must confirm/clarify before anything is saved. `data` goes to the LLM."""

    def __init__(self, data: dict):
        super().__init__(data.get("ask_user", "confirm"))
        self.data = data


import contextvars  # noqa: E402

# Which shop's ledger a call works on. Set by run(..., shop=) for the duration of ONE tool call
# (each browser gets its own shop id, so demo visitors don't share a ledger).
SHOP = contextvars.ContextVar("shop", default="demo")


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable


TOOLS: dict[str, Tool] = {}


def tool(name: str, description: str, properties: dict, required: list[str] | None = None):
    def deco(fn):
        TOOLS[name] = Tool(name, description,
                           {"type": "object", "properties": properties, "required": required or []}, fn)
        return fn
    return deco


def schemas() -> list[dict]:
    """OpenAI-style `tools` list (llama.cpp --jinja and Sarvam both accept it)."""
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                              "parameters": t.parameters}} for t in TOOLS.values()]


def run(name: str, args, shop: str = "demo") -> dict:
    """Execute one tool call. Never raises: errors come back as {"ok": False, "error": ...}."""
    t = TOOLS.get(name)
    if t is None:
        return {"ok": False, "error": f"unknown tool {name}"}
    token = SHOP.set(_safe_shop(shop))
    try:
        if isinstance(args, str):
            args = json.loads(args or "{}")
        params = t.parameters["properties"]
        args = {k: v for k, v in (args or {}).items() if k in params and v not in (None, "")}
        out = t.fn(**args)
        return {"ok": True, **(out or {})}
    except NeedsConfirmation as e:
        return {"ok": False, "saved": False, "needs_confirmation": True, **e.data}
    except ToolError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:  # bad args from the model, etc.
        log.exception("tool %s failed", name)
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        SHOP.reset(token)


def _safe_shop(shop) -> str:
    shop = re.sub(r"[^A-Za-z0-9_-]", "", str(shop or ""))[:40]
    return shop or "demo"


# ---------------------------------------------------------------- storage
_lock = threading.Lock()


def _data_dir() -> Path:
    d = Path(env("TOOLS_DATA_DIR") or ROOT / "data") / "shops" / SHOP.get()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _load(name: str, default):
    p = _data_dir() / name
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def _save(name: str, obj):
    p = _data_dir() / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def now() -> datetime:
    return datetime.now(IST)


# ---------------------------------------------------------------- numbers
_INDIC_DIGITS = {ord(c): str(i) for blk in ("०१२३४५६७८९", "০১২৩৪৫৬৭৮৯", "௦௧௨௩௪௫௬௭௮௯", "౦౧౨౩౪౫౬౭౮౯",
                                            "೦೧೨೩೪೫೬೭೮೯", "൦൧൨൩൪൫൬൭൮൯", "૦૧૨૩૪૫૬૭૮૯", "੦੧੨੩੪੫੬੭੮੯",
                                            "୦୧୨୩୪୫୬୭୮୯") for i, c in enumerate(blk)}


def to_decimal(x) -> Decimal:
    """250, "250", "₹2,500", "२५०", "Rs 99.5" -> Decimal. Words are the LLM's job (it is good at that)."""
    if isinstance(x, bool):
        raise ToolError(f"not an amount: {x}")
    if isinstance(x, (int, float)):
        return Decimal(str(x))
    s = str(x).translate(_INDIC_DIGITS)
    s = re.sub(r"(?i)(rs\.?|inr|₹|rupees?|रुपये|रुपए|रु\.?)", "", s).replace(",", "").strip()
    try:
        return Decimal(s)
    except InvalidOperation:
        raise ToolError(f"could not read the amount '{x}'")


def money(d: Decimal):
    d = d.quantize(Decimal("0.01"))
    return int(d) if d == d.to_integral() else float(d)


# Spoken number words -> digits, BEFORE the LLM sees the text ("ढाई सौ" -> 250). The LLM turned
# "ढाई सौ" into 300 and "sau" into 20 in tests, so this is code's job too (design rule 2).
_HI_1_99 = ("एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस "
            "इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस "
            "पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस "
            "सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ "
            "इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर "
            "पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी "
            "सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे "
            "निन्यानवे").split()
_NUM_WORDS = {w: i + 1 for i, w in enumerate(_HI_1_99)}
_NUM_WORDS.update({"पांच": 5, "छः": 6, "छ": 6, "छे": 6, "पन्द्रह": 15, "सत्तरह": 17, "अठ्ठारह": 18, "उन्नीस": 19,
                   "पचीस": 25, "चौवालीस": 44, "पैतालीस": 45, "पचपन": 55, "शून्य": 0,
                   # romanized Hinglish (lone 1-10 words are never converted: "likh do" stays)
                   "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "panch": 5, "paanch": 5, "chhe": 6,
                   "saat": 7, "aath": 8, "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "baarah": 12,
                   "terah": 13, "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
                   "unnis": 19, "bees": 20, "pachees": 25, "pachchis": 25, "tees": 30, "chalis": 40,
                   "chaalis": 40, "pachas": 50, "pachaas": 50, "sattar": 70, "assi": 80, "nabbe": 90})
_SCALES = {"सौ": 100, "हज़ार": 1000, "हजार": 1000, "लाख": 100000, "करोड़": 10 ** 7, "करोड": 10 ** 7,
           "sau": 100, "so": 100, "hazaar": 1000, "hazar": 1000, "hajar": 1000, "lakh": 100000,
           "crore": 10 ** 7, "karod": 10 ** 7}
_WHOLE_FRAC = {"डेढ़": Decimal("1.5"), "डेढ": Decimal("1.5"), "ढाई": Decimal("2.5"),
               "dedh": Decimal("1.5"), "dhai": Decimal("2.5"), "dhaai": Decimal("2.5")}
_PREFIX = {"साढ़े": Decimal("0.5"), "साढे": Decimal("0.5"), "सवा": Decimal("0.25"), "पौने": Decimal("-0.25"),
           "sadhe": Decimal("0.5"), "saadhe": Decimal("0.5"), "sava": Decimal("0.25"), "sawa": Decimal("0.25"),
           "paune": Decimal("-0.25")}


def _nfc(w: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFC", w).lower()


_NUM_WORDS = {_nfc(k): v for k, v in _NUM_WORDS.items()}
_SCALES = {_nfc(k): v for k, v in _SCALES.items()}
_WHOLE_FRAC = {_nfc(k): v for k, v in _WHOLE_FRAC.items()}
_PREFIX = {_nfc(k): v for k, v in _PREFIX.items()}


def _num_token(w: str):
    w = w.translate(_INDIC_DIGITS)
    if re.fullmatch(r"\d+(?:\.\d+)?", w):
        return Decimal(w)
    return _NUM_WORDS.get(w, _WHOLE_FRAC.get(w))


def _phrase_value(toks: list[str]):
    total, cur, adj = Decimal(0), None, Decimal(0)
    for w in toks:
        if w in _PREFIX:
            adj = _PREFIX[w]
        elif w in _SCALES:
            cur = (cur if cur is not None else Decimal(1)) + adj
            total, cur, adj = total + cur * _SCALES[w], None, Decimal(0)
        else:
            cur = Decimal(_num_token(w)) + adj
            adj = Decimal(0)
    return total + (cur or 0)


def normalize_numbers(text: str) -> str:
    """'ढाई सौ में से अस्सी घटाओ' -> '250 में से 80 घटाओ'; 'do hazaar paanch sau' -> '2500'.
    Lone words 1-10 stay (they double as 'give', 'a', ...)."""
    out, i = [], 0
    words = re.split(r"(\s+)", text)
    while i < len(words):
        w = words[i]
        core = re.sub(r"^(.+?)-\1$", r"\1", _nfc(w).strip(",.?!।"))  # सौ-सौ -> सौ
        if not w.strip() or not (_num_token(core) is not None or core in _SCALES or core in _PREFIX):
            out.append(w)
            i += 1
            continue
        toks, j, last = [], i, i
        while j < len(words):
            if not words[j].strip():
                j += 1
                continue
            c = re.sub(r"^(.+?)-\1$", r"\1", _nfc(words[j]))
            stripped = c.rstrip(",.?!।")
            if _num_token(stripped) is not None or stripped in _SCALES or stripped in _PREFIX:
                if toks and _num_token(stripped) is not None and toks[-1] not in _SCALES \
                        and toks[-1] not in _PREFIX:
                    break  # "दो तीन" = two-three, a new number
                toks.append(stripped)
                last = j
                j += 1
                if stripped != c:  # punctuation ends the phrase
                    break
            else:
                break
        tail = re.sub(r"^.*?([,.?!।]*)$", r"\1", words[last])
        small_alone = len(toks) == 1 and toks[0] in _NUM_WORDS and _NUM_WORDS[toks[0]] <= 10
        if toks[-1] in _PREFIX or small_alone or all(re.fullmatch(r"[\d.]+", t.translate(_INDIC_DIGITS)) for t in toks):
            out.extend(words[i:last + 1])
        else:
            v = _phrase_value(toks)
            nxt = next((_nfc(x) for x in words[last + 1:] if x.strip()), "")
            if not tail and v != v.to_integral() and re.match(r"(बज|baj)", nxt):  # साढ़े नौ बजे -> 9:30
                out.append(f"{int(v)}:{int((v - int(v)) * 60):02d}")
            else:
                out.append(str(money(v)) + tail)
        i = last + 1
    return "".join(out)


# ---------------------------------------------------------------- ledger (kirana udhaar / khata)
LEDGER = "ledger.json"
PENDING = "pending.json"
CONFIRM_ABOVE = Decimal(env("LEDGER_CONFIRM_ABOVE", "2000"))
_HONORIFICS = r"\b(ji|jee|bhai|bhaiya|bhaiyya|didi|di|aunty|auntie|uncle|sahab|saab|sir|madam|bhabhi|chacha|kaka)\b"
_DEVA = dict(zip("अआइईउऊएऐओऔकखगघचछजझटठडढतथदधनपफबभमयरलवशषसहळ",
                 ["a", "a", "i", "i", "u", "u", "e", "ai", "o", "au", "k", "kh", "g", "gh", "ch", "chh", "j", "jh",
                  "t", "th", "d", "dh", "t", "th", "d", "dh", "n", "p", "ph", "b", "bh", "m", "y", "r", "l",
                  "v", "sh", "sh", "s", "h", "l"]))


_NUKTA = {"ज़": "z", "\u095b": "z", "फ़": "f", "\u095e": "f", "क़": "k", "\u0958": "k", "ख़": "kh",
          "\u0959": "kh", "ग़": "g", "\u095a": "g", "ड़": "r", "\u095c": "r", "ढ़": "rh", "\u095d": "rh"}


def _name_key(name: str) -> str:
    """Script- and spelling-tolerant key: 'Ramesh ji' / 'रमेश' / 'ramesh' -> 'rmsh'."""
    s = name.strip().lower()
    s = re.sub(r"(जी|भाई|भैया|दीदी|साहब|बाई|बहन)$", "", s).strip()
    s = re.sub(_HONORIFICS, "", s)
    if len(s) > 4:                       # Bhojpuri affectionate suffix: रोहनवा / Rohanwa = Rohan
        s = re.sub(r"(वा|wa|va)$", "", s)
    for a, b in _NUKTA.items():          # ज़ -> z, फ़ -> f ... (both precomposed and with the nukta sign)
        s = s.replace(a, b)
    s = "".join(_DEVA.get(c, c) for c in s)  # rough Devanagari -> Latin; other scripts stay as is
    s = re.sub(r"[^a-zঀ-෿]", "", s)
    # spellings people swap freely: ph/f, z/j, w/v; doubled letters (Sohham = Soham)
    s = s.replace("ph", "f").replace("z", "j").replace("w", "v").replace("ee", "i").replace("oo", "u")
    s = re.sub(r"(.)\1+", r"\1", s)
    skel = re.sub(r"[aeiou]", "", s[:1]) + re.sub(r"[aeiouy]", "", s[1:])  # non-initial y acts like a vowel
    skel = re.sub(r"(.)\1+", r"\1", skel)                                 # बबलू 'bbl' = Babloo 'bbl' -> 'bl'
    return skel or s


_MATRA = {"ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
          "ं": "n", "ँ": "n", "ृ": "ri", "्": ""}


def _roman(name: str) -> str:
    """Rough vowel-keeping romanisation so full spellings can be compared across scripts."""
    out = []
    for ch in str(name).lower():
        if ch in _MATRA:
            if out and out[-1].endswith("a") and ch != "्":
                out[-1] = out[-1][:-1]  # consonant's inherent 'a' replaced by the matra
            elif ch == "्" and out and out[-1].endswith("a"):
                out[-1] = out[-1][:-1]
            out.append(_MATRA[ch])
        elif ch in _DEVA:
            v = _DEVA[ch]
            out.append(v + ("a" if v not in "aeiou" and len(v) and v[-1] not in "aeiou" else ""))
        else:
            out.append(ch)
    s = re.sub(r"[^a-z]", "", "".join(out))
    return re.sub(r"a$", "", s) if len(s) > 3 else s  # 'ramesha' -> 'ramesh'


def names_match(a, b) -> bool:
    """Same customer across scripts/spellings: consonant skeletons equal (Imran = इमरान = 'mrn'),
    or very close; falls back to romanised prefix. Used by NLU, tests and validation."""
    if not a or not b:
        return False
    if str(a).strip().lower() == str(b).strip().lower():
        return True
    ka, kb = _name_key(str(a)), _name_key(str(b))
    if ka and kb and (ka == kb or (min(len(ka), len(kb)) >= 3 and difflib.SequenceMatcher(None, ka, kb).ratio() >= 0.86)):
        if min(len(ka), len(kb)) <= 2:
            # two consonants alone are weak evidence: बिल (bill) 'bl' == बबलू (Babloo) 'bl'. Demand the whole
            # romanised spellings are also alike (Geeta/Gita .67, Raju/Rajoo ok, bil/babalu .44 rejected)
            norm = lambda x: re.sub(r"(.)\1+", r"\1", _roman(x).replace("ee", "i").replace("oo", "u")  # noqa: E731
                                    .replace("ph", "f").replace("z", "j").replace("w", "v"))
            return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() >= 0.6
        return True
    ra, rb = _roman(a), _roman(b)
    if not (ra and rb and len(ra) >= 4 and len(rb) >= 4):
        return False
    # a truncated / suffixed name (Ramesh vs Rameshji) - NOT merely the same first 4 letters (shabd 'word' != Shabnam)
    short, long_ = sorted((ra, rb), key=len)
    return long_.startswith(short) or ra[:6] == rb[:6]


def _similar_people(book: dict, person: str) -> list[str]:
    """Existing customers whose names sound close but not the same (Ramesh vs Rakesh)."""
    key = _name_key(str(person))
    plain = _roman(person)
    out = []
    for k in difflib.get_close_matches(key, list(book), n=3, cutoff=0.6):
        if k == key:
            continue
        # consonant skeletons can't tell Suresh from Ramesh (both 0.75); full spellings can
        other = _roman(book[k]["name"])
        if not plain or not other or difflib.SequenceMatcher(None, plain, other).ratio() >= 0.75:
            out.append(book[k]["name"])
    return out


def _match_person(book: dict, person: str):
    """Existing key for this person, or None if it's a new name.
    Uses names_match() (skeleton equal, or very close AND long enough). The old rule - difflib ratio >= 0.8 on the
    consonant skeletons - matched Meena ('mn') to Imran ('mrn') and credited the WRONG customer."""
    key = _name_key(str(person))
    if key in book and names_match(person, book[key]["name"]):   # same key is NOT enough: बिल and बबलू share 'bl'
        return key
    best = None
    for k, v in book.items():
        if names_match(person, v["name"]):
            r = difflib.SequenceMatcher(None, key, k).ratio()
            if best is None or r > best[0]:
                best = (r, k)
    return best[1] if best else None


def _find_person(book: dict, person: str, create: bool, display: str = ""):
    if not person or not str(person).strip():
        raise ToolError("customer name missing - ask the user whose account")
    key = _name_key(str(person))
    found = _match_person(book, person)
    if found:
        return found
    if not create:
        similar = _similar_people(book, person)
        if similar:
            raise NeedsConfirmation({"ask_user": f"Did you mean {' or '.join(similar)}?",
                                     "heard_name": str(person), "candidates": similar})
    if not create:
        names = [v["name"] for v in book.values()]
        raise ToolError(f"no account for {person}" + (f"; known customers: {', '.join(names)}" if names else ""))
    base, i = key, 2
    while key in book:                       # a different customer with the same skeleton: never overwrite them
        key = f"{base}#{i}"
        i += 1
    book[key] = {"name": display or str(person).strip(), "entries": []}
    return key


def _balance(entry: dict) -> Decimal:
    return sum((Decimal(str(e["amount"])) * (1 if e["kind"] == "credit" else -1) for e in entry["entries"]),
               Decimal(0))


@tool("ledger_add",
      "Shop khata/udhaar book. Record that a customer TOOK goods/money on credit (kind=credit, udhaar) "
      "or PAID back (kind=payment, jama/wapas). Use `amount` for one total, or `items` with qty and rate "
      "for several things; code adds them up. Returns the customer's new balance.",
      {"person": {"type": "string", "description": "customer name in English letters, e.g. 'Ramesh'"},
       "kind": {"type": "string", "enum": ["credit", "payment"]},
       "amount": {"type": "number", "description": "rupees, if the user said one total"},
       "items": {"type": "array", "description": "line items if the user listed several",
                 "items": {"type": "object", "properties": {
                     "name": {"type": "string"}, "qty": {"type": "number"},
                     "rate": {"type": "number", "description": "rupees per unit, or the item's price if qty is 1"}},
                     "required": ["rate"]}},
       "note": {"type": "string", "description": "what was bought, optional"}},
      required=["person", "kind"])
def ledger_add(person, kind, amount=None, items=None, note=""):
    if kind not in ("credit", "payment"):
        raise ToolError("kind must be credit or payment")
    if not person or not str(person).strip():
        raise ToolError("customer name missing - ask the user whose account")
    total, lines = Decimal(0), []
    if amount is not None:
        total += to_decimal(amount)
    for it in items or []:
        qty, rate = to_decimal(it.get("qty", 1) or 1), to_decimal(it.get("rate", 0))
        total += qty * rate
        lines.append(f"{it.get('name', 'item')} {money(qty)}x{money(rate)}")
    if total <= 0:
        raise ToolError("amount missing or zero - ask the user how much")
    entry = {"person": str(person).strip(), "kind": kind, "amount": money(total),
             "note": note or ", ".join(lines), "items_detail": lines or None}

    # Misheard names/amounts destroy trust: confirm before saving when the name is new or the amount is big.
    book = _load(LEDGER, {})
    existing = _match_person(book, person)
    reasons, similar = [], []
    if not existing:
        similar = _similar_people(book, person)
        reasons.append("similar_name" if similar else
                       ("no_account_payment" if kind == "payment" else "new_customer"))
    if total > CONFIRM_ABOVE:
        reasons.append("large_amount")
    if reasons and env("LEDGER_CONFIRM", "1") not in ("0", "false", "no"):
        _save(PENDING, {**entry, "reasons": reasons, "candidates": similar, "ts": now().isoformat(timespec="seconds")})
        if similar:
            ask = (f"Ask: is it {' or '.join(similar)}, or a new customer {entry['person']}? "
                   f"(amount {entry['amount']} rupees, {kind})")
        elif "no_account_payment" in reasons:
            ask = (f"There is NO account for {entry['person']}. Ask if they want to open a new account with an "
                   f"ADVANCE of {entry['amount']} rupees - say clearly nothing was deducted.")
        else:
            ask = (f"Ask the user to confirm: {kind} of {entry['amount']} rupees for "
                   f"{'NEW customer ' if 'new_customer' in reasons else ''}{entry['person']} - correct?")
        raise NeedsConfirmation({"ask_user": ask, "pending": entry, "reasons": reasons, "candidates": similar,
                                 "next_step": "After the user answers, call ledger_confirm."})
    return _commit(entry)


def _commit(entry: dict, person_override: str | None = None) -> dict:
    with _lock:
        book = _load(LEDGER, {})
        key = _find_person(book, person_override or entry["person"], create=True)
        book[key]["entries"].append({"ts": now().isoformat(timespec="seconds"), "kind": entry["kind"],
                                     "amount": entry["amount"], "note": entry.get("note", "")})
        bal = _balance(book[key])
        _save(LEDGER, book)
    return {"saved": True, "person": book[key]["name"], "recorded": entry["kind"], "amount": entry["amount"],
            "items_detail": entry.get("items_detail"), "balance_due": money(bal),
            "meaning": "balance_due is what the customer still owes the shop" if bal >= 0
            else "negative balance_due = shop owes the customer (advance)"}


@tool("ledger_confirm",
      "Finish a ledger entry that was waiting for the user's confirmation (after ledger_add returned "
      "needs_confirmation). answer=yes to save (haan/ha/sahi/theek/ok), answer=no to cancel (nahi/galat/cancel). "
      "If the user picked one of the candidate names, pass it as `person`.",
      {"answer": {"type": "string", "enum": ["yes", "no"]},
       "person": {"type": "string", "description": "the name the user chose, if they clarified it"}},
      required=["answer"])
def ledger_confirm(answer, person=None):
    pending = _load(PENDING, None)
    if not pending:
        raise ToolError("nothing is waiting for confirmation")
    age = now() - datetime.fromisoformat(pending["ts"])
    _save(PENDING, None)
    if age > timedelta(minutes=5):
        raise ToolError("the pending entry expired - ask the user to say it again")
    if answer != "yes":
        return {"saved": False, "cancelled": pending}
    return _commit(pending, person_override=person)


@tool("ledger_summary",
      "Today's (or yesterday's) khata summary: total udhaar given, total payments received, number of entries.",
      {"day": {"type": "string", "enum": ["today", "yesterday"]}})
def ledger_summary(day="today"):
    book = _load(LEDGER, {})
    target = (now() - timedelta(days=1 if day == "yesterday" else 0)).date()
    credit, paid, n, people = Decimal(0), Decimal(0), 0, set()
    for v in book.values():
        for e in v["entries"]:
            if datetime.fromisoformat(e["ts"]).astimezone(IST).date() != target:
                continue
            n += 1
            people.add(v["name"])
            if e["kind"] == "credit":
                credit += Decimal(str(e["amount"]))
            else:
                paid += Decimal(str(e["amount"]))
    return {"day": day, "date": target.isoformat(), "udhaar_given": money(credit),
            "payments_received": money(paid), "entries": n, "customers": len(people)}


@tool("ledger_balance",
      "How much a customer owes (baaki/hisaab), or with no person the shop's total udhaar outstanding.",
      {"person": {"type": "string", "description": "customer name in English letters; omit for all customers"}})
def ledger_balance(person=None):
    book = _load(LEDGER, {})
    if person:
        key = _find_person(book, person, create=False)
        e = book[key]
        running, hist = Decimal(0), []
        for x in e["entries"]:
            before = running
            running += Decimal(str(x["amount"])) * (1 if x["kind"] == "credit" else -1)
            hist.append({"ts": x["ts"], "kind": x["kind"], "amount": x["amount"],
                         "balance_before": money(before), "balance_after": money(running)})
        return {"person": e["name"], "balance_due": money(running),
                "balance_before_last_entry": hist[-1]["balance_before"] if hist else 0,
                "history": hist[-5:],
                "meaning": "use ONLY these numbers; balance_before/after are already computed"}
    bals = sorted(((v["name"], _balance(v)) for v in book.values()), key=lambda x: -x[1])
    owing = [(n, b) for n, b in bals if b > 0]
    return {"total_outstanding": money(sum((b for _, b in owing), Decimal(0))),
            "customers_owing": len(owing), "top": [{"person": n, "balance_due": money(b)} for n, b in owing[:3]]}


@tool("ledger_undo", "Delete the last ledger entry (for a person, or the latest overall) when the user says it was a mistake.",
      {"person": {"type": "string"}})
def ledger_undo(person=None):
    with _lock:
        book = _load(LEDGER, {})
        if person:
            key = _find_person(book, person, create=False)
        else:
            latest = [(v["entries"][-1]["ts"], k) for k, v in book.items() if v["entries"]]
            if not latest:
                raise ToolError("ledger is empty")
            key = max(latest)[1]
        if not book[key]["entries"]:
            raise ToolError(f"no entries for {book[key]['name']}")
        removed = book[key]["entries"].pop()
        _save(LEDGER, book)
    return {"person": book[key]["name"], "removed": removed, "balance_due": money(_balance(book[key]))}


# ---------------------------------------------------------------- reminders
REMINDERS = "reminders.json"
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def resolve_when(day=None, time=None, in_minutes=None, base: datetime | None = None) -> datetime:
    """All date maths in code. day: today|tomorrow|day_after_tomorrow|<weekday>|YYYY-MM-DD; time: HH:MM 24h."""
    base = base or now()
    if in_minutes is not None:
        mins = float(to_decimal(in_minutes))
        if mins <= 0:
            raise ToolError("reminder time must be in the future")
        return (base + timedelta(minutes=mins)).replace(second=0, microsecond=0)
    if not time:
        raise ToolError("time missing - ask the user at what time")
    m = re.fullmatch(r"\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*", str(time).translate(_INDIC_DIGITS).lower())
    if not m:
        raise ToolError(f"could not read the time '{time}'")
    h, mi = int(m.group(1)), int(m.group(2) or 0)
    if m.group(3) == "pm" and h < 12:
        h += 12
    if m.group(3) == "am" and h == 12:
        h = 0
    if not (0 <= h < 24 and 0 <= mi < 60):
        raise ToolError(f"bad time '{time}'")
    d = (day or "").strip().lower().replace(" ", "_")
    if d in ("", "today"):
        date = base.date()
    elif d == "tomorrow":
        date = base.date() + timedelta(days=1)
    elif d in ("day_after_tomorrow", "overmorrow"):
        date = base.date() + timedelta(days=2)
    elif d in _WEEKDAYS:
        ahead = (_WEEKDAYS.index(d) - base.weekday()) % 7
        date = base.date() + timedelta(days=ahead)
    else:
        try:
            date = datetime.strptime(d, "%Y-%m-%d").date()
        except ValueError:
            raise ToolError(f"could not read the day '{day}'")
    when = datetime(date.year, date.month, date.day, h, mi, tzinfo=IST)
    if when <= base:
        if not d:  # "at 9" said after 9 today -> tomorrow
            when += timedelta(days=1)
        elif d in _WEEKDAYS:
            when += timedelta(days=7)
        else:
            raise ToolError("that time has already passed")
    return when


@tool("reminder_add",
      "Set a reminder. Give EITHER in_minutes (for 'after 10 minutes', 'in 2 hours' = 120) OR day+time. "
      "Code computes the exact date. Only say it is set if this returns ok=true.",
      {"text": {"type": "string", "description": "what to remind, short, in the user's language"},
       "day": {"type": "string", "description": "today, tomorrow, day_after_tomorrow, a weekday like monday, or YYYY-MM-DD"},
       "time": {"type": "string", "description": "24-hour HH:MM, e.g. 09:00 for 9 subah, 21:00 for 9 raat, 17:30 for saade 5 shaam"},
       "in_minutes": {"type": "number"}},
      required=["text"])
def reminder_add(text, day=None, time=None, in_minutes=None):
    when = resolve_when(day, time, in_minutes)
    with _lock:
        rems = _load(REMINDERS, [])
        rid = max((r["id"] for r in rems), default=0) + 1
        rems.append({"id": rid, "text": text, "at": when.isoformat(timespec="minutes"),
                     "created": now().isoformat(timespec="seconds"), "done": False})
        _save(REMINDERS, rems)
    return {"id": rid, "text": text, "at": when.isoformat(timespec="minutes"),
            "spoken_when": when.strftime("%A %d %B, %I:%M %p")}


@tool("reminder_list", "List upcoming reminders.", {})
def reminder_list():
    t = now().isoformat(timespec="minutes")
    up = sorted((r for r in _load(REMINDERS, []) if not r["done"] and r["at"] >= t), key=lambda r: r["at"])
    return {"count": len(up), "reminders": [
        {"text": r["text"], "at": r["at"],
         "spoken_when": datetime.fromisoformat(r["at"]).strftime("%A %d %B, %I:%M %p")} for r in up[:5]]}


# ---------------------------------------------------------------- calculator
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return Decimal(str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(b) > 100:
            raise ToolError("exponent too large")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise ToolError("division by zero")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError("only numbers and + - * / ( ) are allowed")


def calc(expression: str) -> Decimal:
    s = str(expression).translate(_INDIC_DIGITS)
    s = s.replace("×", "*").replace("÷", "/").replace("^", "**").replace("−", "-")
    s = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", s)  # 1,000 / 1,00,000
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%\s*(?:of|का|की|के)\s*", r"\1/100*", s)  # 18% of 500
    s = re.sub(r"(\d)\s*[xX]\s*(?=\d)", r"\1*", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    return _eval(ast.parse(s, mode="eval"))


@tool("calculate",
      "Do any arithmetic (totals, change to return, percent, per-unit price). Write the expression with "
      "digits and + - * / ( ); percent as 18/100*500. Never do maths yourself.",
      {"expression": {"type": "string"}}, required=["expression"])
def calculate(expression):
    r = calc(expression)
    r = r.quantize(Decimal("0.01")) if r != r.to_integral() else r.to_integral()
    return {"expression": expression, "result": money(r)}


# ---------------------------------------------------------------- deterministic turn routing
# Decided in CODE, not by the LLM: (1) a short yes/no while an entry is pending commits/cancels it;
# (2) a ledger-type sentence forces a tool call. The LLM otherwise sometimes just *says* "saved".
_YES_STRONG = re.compile(r"(^|\s)(हाँ|हां|हा|हाँजी|haan|han|ha|haa|yes|yeah|yep|ok|okay|confirm|ஆமா|ஆம்|হ্যাঁ|అవును|ಹೌದು|അതെ|होय|હા|ਹਾਂ|ହଁ)"
                         r"(?=\s|$|[,.!?।])", re.I)
_YES_WEAK = re.compile(r"(^|\s)(सही|ठीक|बिल्कुल|कर दो|लिख दो|लिखो|sahi|theek|thik|bilkul|correct|right|sure)"
                       r"(?=\s|$|[,.!?।])", re.I)


class _YesRe:
    """Explicit yes words count in any short answer; weak ones only in <= 4 words:
    'हम्म, रुको, अभी ठीक से समझूंगा' is hesitation, not a yes."""

    def search(self, text):
        if _YES_STRONG.search(text):
            return True
        return bool(_YES_WEAK.search(text)) and len(text.split()) <= 4


_YES = _YesRe()
_NO = re.compile(r"(^|\s)(नहीं|नही|ना|मत|गलत|रहने दो|कैंसल|नक्को|नको|नहिं|नहि|नइखे|नइखीं|छोड़ दो|छोड़ दीं|छोड़ो|मना|chhod do|chhodo|chod do|nahin|nahi|nahin|na|mat|galat|rehne do|cancel|nakko|nako|no|nope|wrong|"
                 r"இல்லை|না|కాదు|ಇಲ್ಲ|ഇല്ല|नाही|ના|ਨਹੀਂ|ନା)(?=\s|$|[,.!?।])", re.I)
_NEW = re.compile(r"(नया|नई|नए|naya|nayi|new)", re.I)
_LEDGER_STRONG = re.compile(r"(उधार|उधारी|बाकी|बाक़ी|बकाया|हिसाब|लौटा|जमा|वापस|खाता|खाते|खाते में|udhaar|udhar|baaki|baki|"
                            r"bakaya|hisaab|hisab|lauta|jama|wapas|khata|khate|balance|owe|credit|payment|paid back|"
                            r"account|ledger|deduct|subtract|कितना था|कितने थे|kitna tha|how much was)", re.I)
_LEDGER_WEAK = re.compile(r"(लिख|likh|दिए|diye|दे दो|de do|ले गया|le gaya|write|paid|जोड़|जोड|jod|घटा|ghata|हटा|hata|"
                          r"कम कर|kam kar|डाल|daal|dal|add|minus|remove|plus)", re.I)


def pending(shop: str = "demo"):
    token = SHOP.set(_safe_shop(shop))
    try:
        p = _load(PENDING, None)
        if p and now() - datetime.fromisoformat(p["ts"]) > timedelta(minutes=5):
            return None
        return p
    finally:
        SHOP.reset(token)


def confirm_reply(text: str, pend: dict):
    """If `text` answers a pending entry, return ledger_confirm args, else None (let the LLM handle it)."""
    if len(text.split()) > 8:
        return None
    # A different amount means a NEW instruction, not an answer ("Ramesh ko do sau aur likh do").
    nums = {Decimal(n) for n in re.findall(r"\d+(?:\.\d+)?", normalize_numbers(text).replace(",", ""))}
    if nums and Decimal(str(pend.get("amount", 0))) not in nums:
        return None
    yes, no = bool(_YES.search(text)), bool(_NO.search(text))
    if not yes and not no and len(text.split()) <= 2 and re.search(r"(^|\s)(जी|ji)(?=\s|$|[,.!?।])", text, re.I):
        yes = True        # "जी" on its own means yes; inside "रुको जी" / "नहीं जी" it is only politeness
    words = re.findall(r"[^\s,.!?।]+", text)
    keys = {_name_key(w) for w in words}

    def named(name):
        k = _name_key(name)
        return k in keys or any(difflib.SequenceMatcher(None, k, w).ratio() >= 0.85 for w in keys if w)

    picked = next((c for c in pend.get("candidates") or [] if named(c)), None)
    if picked:                                   # "Ramesh wala" -> the existing customer
        return {"answer": "yes", "person": picked}
    if _NEW.search(text) and not no:              # "naya grahak hai, Rakesh hi likho"
        return {"answer": "yes"}
    if named(pend["person"]) and not (yes or no):  # "Ramesh ka kitna baaki?" is a new question, not a yes
        return None
    if yes and not no:
        return {"answer": "yes"}
    if no and not yes:
        return {"answer": "no"}
    return None


def ledger_intent(text: str) -> bool:
    t = normalize_numbers(text)
    return bool(_LEDGER_STRONG.search(t)) or (bool(re.search(r"\d", t)) and bool(_LEDGER_WEAK.search(t)))


# ---------------------------------------------------------------- payment reminder (WhatsApp, no API)
@tool("payment_reminder",
      "Prepare a polite WhatsApp payment reminder for a customer who owes money (yaad dilana / message bhejna). "
      "Returns the message and a WhatsApp link the shopkeeper taps to send.",
      {"person": {"type": "string", "description": "customer name in English letters"},
       "lang": {"type": "string", "enum": ["hi", "en"], "description": "message language"}},
      required=["person"])
def payment_reminder(person, lang="hi"):
    from urllib.parse import quote

    book = _load(LEDGER, {})
    key = _find_person(book, person, create=False)
    e = book[key]
    bal = _balance(e)
    shop = env("SHOP_NAME", "")
    if lang == "en":
        msg = (f"Namaste {e['name']} ji, a gentle reminder from {shop or 'the shop'}: "
               f"{money(bal)} rupees is due on your account. Please pay when convenient. Thank you!")
    else:
        msg = (f"नमस्ते {e['name']} जी, {shop or 'दुकान'} से याद दिला रहे हैं: आपके खाते में "
               f"₹{money(bal)} बाकी है। सुविधा अनुसार चुका दीजिए। धन्यवाद!")
    return {"person": e["name"], "balance_due": money(bal), "message": msg,
            "whatsapp_url": "https://wa.me/?text=" + quote(msg)}
