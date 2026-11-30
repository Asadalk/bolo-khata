"""Long-conversation test builder with a ground-truth simulator.

Each conversation = >=100 messages in ONE speaking style (a Hindi dialect, Hinglish, English, ...). A simulator holds
the TRUE ledger and says, for every message, what the product must do. Wording comes from dialect_bank.json
(LLM-phrased, placeholders); *what is said* and *what must happen* come from the simulator.

Product spec the simulator encodes (the same rules the README states):
  - credit/payment for a KNOWN customer, amount <= 2000          -> executed at once
  - NEW customer (credit), UNKNOWN customer (payment), amount > 2000 -> read back, wait for yes/no
  - yes -> commit the waiting entries, no -> cancel; an unclear short reply -> same question again
  - a new instruction while a question is open cancels the question
  - several instructions in one sentence: the clear ones run now, the ones needing confirmation are read back together
  - pronoun ("uske 50 aur") -> the customer talked about last
  - questions (balance, total, today's summary, reminder) -> answered from the ledger, nothing changes
  - undo -> removes the last entry (the customer account stays)
  - missing name / missing amount -> asks, nothing changes;   small talk / mentions of a name or a number that are not
    about the book -> nothing changes
  python nlu/scenario.py     -> nlu/data/convs/<style>_<k>.jsonl
"""
import json
import os
import random
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "nlu" / "data"
CONV_DIR = DATA / "convs"

NAMES = [("रमेश", "Ramesh"), ("सुरेश", "Suresh"), ("राजू", "Raju"), ("मोहन", "Mohan"), ("गीता", "Geeta"),
         ("सीमा", "Seema"), ("अनिल", "Anil"), ("दीपक", "Deepak"), ("कविता", "Kavita"), ("पूजा", "Pooja"),
         ("संजय", "Sanjay"), ("मीना", "Meena"), ("अर्जुन", "Arjun"), ("हरीश", "Harish"), ("नीता", "Neeta"),
         ("विकास", "Vikas"), ("किरण", "Kiran"), ("बबलू", "Babloo"), ("शबनम", "Shabnam"), ("इमरान", "Imran"),
         ("गुरप्रीत", "Gurpreet"), ("लक्ष्मी", "Lakshmi"), ("जोसेफ", "Joseph"), ("फातिमा", "Fatima")]
SIMILAR_PAIR = (("रमेश", "Ramesh"), ("राकेश", "Rakesh"))

CREDITS = [50, 80, 100, 120, 150, 180, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 900, 1000, 1200, 1500]
LARGE = [2500, 3000, 4000, 5000]
PAYMENTS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 800, 1000]
ITEMS = {"dev": ["चावल", "आटा", "चीनी", "दूध", "तेल", "दाल"], "roman": ["rice", "atta", "sugar", "milk", "oil", "dal"]}
ITEMS_ROMAN_HI = ["chawal", "atta", "cheeni", "doodh", "tel", "daal"]

STYLE_LANG = {"indian_english": "en-IN", "casual_english_short": "en-IN"}
STYLE_DIGIT_P = {"terse_shopkeeper": 0.8, "indian_english": 0.85, "casual_english_short": 0.9}   # share of digits


# ------------------------------------------------------------------ number words
_HO = {1: "एक", 2: "दो", 3: "तीन", 4: "चार", 5: "पाँच", 6: "छह", 7: "सात", 8: "आठ", 9: "नौ"}
_HT = {10: "दस", 20: "बीस", 30: "तीस", 40: "चालीस", 50: "पचास", 60: "साठ", 70: "सत्तर", 80: "अस्सी", 90: "नब्बे"}
_RO = {1: "ek", 2: "do", 3: "teen", 4: "char", 5: "paanch", 6: "chhe", 7: "saat", 8: "aath", 9: "nau"}
_RT = {10: "das", 20: "bees", 30: "tees", 40: "chalis", 50: "pachas", 60: "saath", 70: "sattar", 80: "assi", 90: "nabbe"}
_EO = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def hindi_words(n: int, roman: bool = False) -> str:
    O, T = (_RO, _RT) if roman else (_HO, _HT)
    sau, hz = ("sau", "hazaar") if roman else ("सौ", "हज़ार")
    dedh, dhai, sadhe = ("dedh", "dhai", "saadhe") if roman else ("डेढ़", "ढाई", "साढ़े")
    if n % 10:
        return str(n)
    if n < 100:
        return T.get(n, str(n))
    th, rest = divmod(n, 1000)
    h, t = divmod(rest, 100)
    if n == 1500:
        return f"{dedh} {hz}"
    if n == 2500:
        return f"{dhai} {hz}"
    parts = []
    if th:
        parts.append(f"{O[th]} {hz}")
    if h:
        if not th and t == 50:
            parts.append(f"{dedh} {sau}" if h == 1 else (f"{dhai} {sau}" if h == 2 else f"{sadhe} {O[h]} {sau}"))
            return " ".join(parts)
        parts.append(f"{O[h]} {sau}")
    if t:
        parts.append(T[t])
    return " ".join(parts)


def english_words(n: int) -> str:
    if n % 100:
        return str(n)
    th, h = divmod(n, 1000)[0], (n % 1000) // 100
    parts = []
    if th:
        parts.append(f"{_EO[th]} thousand")
    if h:
        parts.append(f"{_EO[h]} hundred")
    return " ".join(parts)


def amount_text(n: int, style: str, script: str, rng: random.Random) -> str:
    if rng.random() < STYLE_DIGIT_P.get(style, 0.5):
        return str(n)
    if style in ("indian_english", "casual_english_short"):
        return english_words(n)
    return hindi_words(n, roman=(script == "roman"))


# ------------------------------------------------------------------ simulator
class Sim:
    def __init__(self):
        self.known: list[str] = []      # customer accounts that exist (an undo does not delete an account)
        self.entries: list[dict] = []   # {person, kind, amount}
        self.pending: list[dict] | None = None
        self.prev: str | None = None

    # --- ledger helpers
    def bal(self, p: str) -> int:
        return sum(e["amount"] * (1 if e["kind"] == "credit" else -1) for e in self.entries if e["person"] == p)

    def balances(self) -> dict:
        return {p: self.bal(p) for p in self.known}

    def total_due(self):
        pos = [b for b in self.balances().values() if b > 0]
        return sum(pos), len(pos)

    def summary(self):
        return (sum(e["amount"] for e in self.entries if e["kind"] == "credit"),
                sum(e["amount"] for e in self.entries if e["kind"] == "payment"))

    def _commit(self, p, kind, amt):
        if p not in self.known:
            self.known.append(p)
        self.entries.append({"person": p, "kind": kind, "amount": amt})

    def snapshot(self, kind, numbers=None):
        return {"kind": kind, "ledger": {p: b for p, b in self.balances().items()}, "known": list(self.known),
                "pending": [dict(x) for x in (self.pending or [])], "numbers": numbers or [], "prev": self.prev,
                "entries": len(self.entries), "_entries": [dict(e) for e in self.entries]}

    # --- messages
    def add(self, items):
        """items: [(person, kind, amount)] given in ONE message."""
        self.pending = None   # a new instruction cancels an open question
        nums, pend = [], []
        for p, kind, amt in items:
            reasons = []
            if p not in self.known:
                reasons.append("new" if kind == "credit" else "noaccount")
            if amt > 2000:
                reasons.append("large")
            self.prev = p
            if reasons:
                pend.append({"person": p, "kind": kind, "amount": amt})
            else:
                self._commit(p, kind, amt)
                b = self.bal(p)
                nums += [amt] + ([b] if b > 0 else [])
        self.pending = pend or None
        ran = len(items) - len(pend)
        kind = "MIXED" if (pend and ran) else ("CONFIRM" if pend else "EXEC")
        return self.snapshot(kind, nums)

    def yes(self):
        if not self.pending:
            return self.snapshot("NOOP")
        nums = []
        for e in self.pending:
            self._commit(e["person"], e["kind"], e["amount"])
            b = self.bal(e["person"])
            nums += [e["amount"]] + ([b] if b > 0 else [])
            self.prev = e["person"]
        self.pending = None
        return self.snapshot("EXEC", nums)

    def no(self):
        self.pending = None
        return self.snapshot("NOOP")

    def unclear(self, words: int):
        if self.pending and words <= 5:
            return self.snapshot("REASK")
        return self.snapshot("NOOP")

    def balance_q(self, p):
        self.pending = None
        self.prev = p
        b = self.bal(p) if p in self.known else 0
        return self.snapshot("ANSWER", [b] if b > 0 else [])

    def total_q(self):
        self.pending = None
        s, n = self.total_due()
        return self.snapshot("ANSWER", [s, n])

    def summary_q(self):
        self.pending = None
        g, r = self.summary()
        return self.snapshot("ANSWER", [g, r])

    def remind_q(self, p):
        self.pending = None
        self.prev = p
        b = self.bal(p)
        return self.snapshot("ANSWER", [b] if b > 0 else [])

    def undo(self):
        self.pending = None
        e = self.entries.pop()
        return self.snapshot("EXEC", [e["amount"]])

    def noop(self):
        return self.snapshot("NOOP")

    def ask_slot(self):
        self.pending = None
        return self.snapshot("ASKSLOT")


# ------------------------------------------------------------------ conversation builder
class Builder:
    def __init__(self, style: str, seed: int, bank: dict, script: str, n_min: int = 100):
        self.style, self.script, self.n_min = style, script, n_min
        self.rng = random.Random(seed)
        self.bank = bank[style]
        self.sim = Sim()
        self.turns: list[dict] = []
        self.pool = list(NAMES)
        self.rng.shuffle(self.pool)
        self.last_text = {}
        self.dev_roman = 0 if script == "dev" else 1
        self.lang = STYLE_LANG.get(style, "hi-IN")

    # --- helpers
    def new_name(self):
        if not self.pool:   # reuse names that do not have an account (their episodes were cancelled)
            self.pool = [n for n in NAMES if self.cname(n) not in self.sim.known]
            self.rng.shuffle(self.pool)
        return self.pool.pop()

    def cname(self, pair):          # canonical name for the sim, in the conversation's script
        return pair[self.dev_roman]

    def known_pairs(self):
        d = {}
        for p in self.sim.known:
            d[p] = p
        return list(self.sim.known)

    def phrase(self, mtype, **fills):
        cands = [s for s in self.bank.get(mtype, []) if s != self.last_text.get(mtype)]
        s = self.rng.choice(cands or self.bank[mtype])
        self.last_text[mtype] = s
        for k, v in fills.items():
            s = s.replace(f"<{k}>", str(v))
        return s

    def say(self, mtype, expect, **fills):
        text = self.phrase(mtype, **fills)
        exp = dict(expect)
        self.turns.append({"i": len(self.turns) + 1, "style": self.style, "type": mtype, "text": text, "lang": self.lang,
                           "expect": exp})

    def amt(self, n):
        return amount_text(n, self.style, self.script, self.rng)

    def item(self):
        if self.script == "roman":
            return self.rng.choice(ITEMS_ROMAN_HI if "english" not in self.style else ITEMS["roman"])
        return self.rng.choice(ITEMS["dev"])

    def owing(self, minimum=50):
        return [p for p in self.sim.known if self.sim.bal(p) >= minimum]

    # --- episodes (each appends 1-3 turns and keeps the simulator in step)
    def ep_new_credit_yes(self):
        p = self.cname(self.new_name()); a = self.rng.choice(CREDITS)
        self.say("credit", self.sim.add([(p, "credit", a)]), NAME=p, AMT=self.amt(a))
        self.say("yes", self.sim.yes())

    def ep_new_credit_no(self):
        p = self.cname(self.new_name()); a = self.rng.choice(CREDITS)
        self.say("credit", self.sim.add([(p, "credit", a)]), NAME=p, AMT=self.amt(a))
        self.say("no", self.sim.no())

    def ep_new_credit_unclear_yes(self):
        p = self.cname(self.new_name()); a = self.rng.choice(CREDITS)
        self.say("credit", self.sim.add([(p, "credit", a)]), NAME=p, AMT=self.amt(a))
        self.say("unclear", self.sim.noop())
        t = self.turns[-1]                       # expectation depends on the REAL word count of the rendered text
        t["expect"] = self.sim.unclear(len(t["text"].split()))
        self.say("yes", self.sim.yes())

    def ep_credit_existing(self):
        if not self.sim.known:
            return self.ep_new_credit_yes()
        p = self.rng.choice(self.sim.known); a = self.rng.choice(CREDITS)
        self.say("credit", self.sim.add([(p, "credit", a)]), NAME=p, AMT=self.amt(a))

    def ep_credit_items(self):
        if not self.sim.known:
            return self.ep_new_credit_yes()
        p = self.rng.choice(self.sim.known)
        q, r = self.rng.choice([1, 2, 3, 4, 5]), self.rng.choice([20, 30, 40, 50, 60, 80, 100, 120])
        self.say("credit_items", self.sim.add([(p, "credit", q * r)]), NAME=p, QTY=q, ITEM=self.item(), RATE=r)

    def ep_payment_existing(self):
        o = self.owing()
        if not o:
            return self.ep_credit_existing()
        p = self.rng.choice(o); b = self.sim.bal(p)
        a = self.rng.choice([x for x in PAYMENTS if x <= min(b, 2000)] or [50])
        self.say("payment", self.sim.add([(p, "payment", a)]), NAME=p, AMT=self.amt(a))

    def ep_large_credit(self):
        if self.sim.known and self.rng.random() < 0.6:
            p = self.rng.choice(self.sim.known)
        else:
            p = self.cname(self.new_name())
        a = self.rng.choice(LARGE)
        self.say("credit", self.sim.add([(p, "credit", a)]), NAME=p, AMT=self.amt(a))
        self.say("yes", self.sim.yes())

    def ep_no_account_payment(self):
        p = self.cname(self.new_name()); a = self.rng.choice([100, 200, 300, 500])
        self.say("payment", self.sim.add([(p, "payment", a)]), NAME=p, AMT=self.amt(a))
        self.say("no", self.sim.no())

    def ep_balance(self):
        if not self.sim.known:
            return self.ep_new_credit_yes()
        p = self.rng.choice(self.sim.known)
        self.say("balance", self.sim.balance_q(p), NAME=p)

    def ep_balance_unknown(self):
        p = self.cname(self.new_name())
        self.say("balance", self.sim.balance_q(p), NAME=p)
        # the system does not create the account, so it must not be 'known'
        self.sim.known = [k for k in self.sim.known if k != p]
        self.turns[-1]["expect"]["known"] = list(self.sim.known)
        self.turns[-1]["expect"]["ledger"] = dict(self.sim.balances())
        self.turns[-1]["expect"]["numbers"] = []

    def ep_total(self):
        self.say("total", self.sim.total_q())

    def ep_summary(self):
        self.say("summary", self.sim.summary_q())

    def ep_undo(self):
        if not self.sim.entries:
            return self.ep_credit_existing()
        self.say("undo", self.sim.undo())

    def ep_remind(self):
        o = self.owing()
        if not o:
            return self.ep_balance()
        p = self.rng.choice(o)
        self.say("remind", self.sim.remind_q(p), NAME=p)

    def ep_multi_pay_credit(self):
        o = self.owing(100)
        if not o or len(self.sim.known) < 2:
            return self.ep_credit_existing()
        p1 = self.rng.choice(o); p2 = self.rng.choice([k for k in self.sim.known if k != p1])
        a1 = self.rng.choice([x for x in PAYMENTS if x <= self.sim.bal(p1)] or [50]); a2 = self.rng.choice(CREDITS)
        self.say("multi_pay_credit", self.sim.add([(p1, "payment", a1), (p2, "credit", a2)]),
                 NAME=p1, AMT=self.amt(a1), NAME2=p2, AMT2=self.amt(a2))

    def ep_multi_credit_new(self):
        if not self.sim.known:
            return self.ep_new_credit_yes()
        p1 = self.rng.choice(self.sim.known); p2 = self.cname(self.new_name())
        a1, a2 = self.rng.choice(CREDITS), self.rng.choice(CREDITS)
        self.say("multi_credit_credit", self.sim.add([(p1, "credit", a1), (p2, "credit", a2)]),
                 NAME=p1, AMT=self.amt(a1), NAME2=p2, AMT2=self.amt(a2))
        self.say("yes", self.sim.yes())

    def ep_pron_credit(self):
        p = self.sim.prev
        if not p or p not in self.sim.known or self.sim.pending:
            return self.ep_credit_existing()
        a = self.rng.choice(CREDITS[:12])
        self.say("pron_credit", self.sim.add([(p, "credit", a)]), AMT=self.amt(a))

    def ep_pron_payment(self):
        p = self.sim.prev
        if not p or p not in self.sim.known or self.sim.pending or self.sim.bal(p) < 50:
            return self.ep_payment_existing()
        a = self.rng.choice([x for x in PAYMENTS if x <= min(self.sim.bal(p), 2000)] or [50])
        self.say("pron_payment", self.sim.add([(p, "payment", a)]), AMT=self.amt(a))

    def ep_pron_balance(self):
        p = self.sim.prev
        if not p or p not in self.sim.known or self.sim.pending:
            return self.ep_balance()
        self.say("pron_balance", self.sim.balance_q(p))

    def ep_chatter(self):
        self.say("chatter", self.sim.noop())

    def ep_chatter_name(self):
        p = self.rng.choice(self.sim.known) if self.sim.known and self.rng.random() < 0.7 else self.cname(self.new_name())
        self.say("chatter_name", self.sim.noop(), NAME=p)

    def ep_chatter_num(self):
        self.say("chatter_num", self.sim.noop(), AMT=self.amt(self.rng.choice(CREDITS)))

    def ep_missing_name(self):
        self.say("missing_name", self.sim.ask_slot(), AMT=self.amt(self.rng.choice(CREDITS)))

    def ep_missing_amt(self):
        p = self.rng.choice(self.sim.known) if self.sim.known else self.cname(self.new_name())
        self.say("missing_amt", self.sim.ask_slot(), NAME=p)

    def ep_orphan_yesno(self):
        self.say(self.rng.choice(["yes", "no"]), self.sim.noop())

    def ep_similar_no(self):
        pa, pb = self.cname(SIMILAR_PAIR[0]), self.cname(SIMILAR_PAIR[1])
        if pa not in self.sim.known or pb in self.sim.known:
            return self.ep_credit_existing()
        amt = self.rng.choice(CREDITS)
        self.say("credit", self.sim.add([(pb, "credit", amt)]), NAME=pb, AMT=self.amt(amt))
        self.say("no", self.sim.no())

    EPISODES = [("ep_new_credit_yes", 9), ("ep_new_credit_no", 3), ("ep_new_credit_unclear_yes", 3),
                ("ep_credit_existing", 12), ("ep_credit_items", 4), ("ep_payment_existing", 10),
                ("ep_large_credit", 3), ("ep_no_account_payment", 3), ("ep_balance", 9), ("ep_balance_unknown", 2),
                ("ep_total", 4), ("ep_summary", 4), ("ep_undo", 4), ("ep_remind", 3), ("ep_multi_pay_credit", 4),
                ("ep_multi_credit_new", 2), ("ep_pron_credit", 3), ("ep_pron_payment", 2), ("ep_pron_balance", 2),
                ("ep_chatter", 5), ("ep_chatter_name", 3), ("ep_chatter_num", 3), ("ep_missing_name", 2),
                ("ep_missing_amt", 2), ("ep_orphan_yesno", 2), ("ep_similar_no", 1)]

    def build(self):
        names, weights = zip(*self.EPISODES)
        # a few guaranteed openers so the ledger has customers
        self.ep_new_credit_yes(); self.ep_new_credit_yes(); self.ep_credit_existing()
        guard = 0
        while len(self.turns) < self.n_min and guard < 500:
            guard += 1
            getattr(self, self.rng.choices(names, weights)[0])()
        if self.sim.pending:           # never end with an open question
            self.say("no", self.sim.no())
        for k, t in enumerate(self.turns, 1):
            t["i"] = k
        return self.turns


def build_all(n_conv_per_style=2, n_min=100):
    bank = json.loads((DATA / os.environ.get("CONV_BANK", "dialect_bank.json")).read_text(encoding="utf-8"))
    from nlu.dialect_bank_gen import STYLES, TYPES
    conv_dir = DATA / os.environ["CONV_DIR"] if os.environ.get("CONV_DIR") else CONV_DIR
    conv_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for si, (style, (_, script)) in enumerate(STYLES.items()):
        missing = [t for t in TYPES if len(bank.get(style, {}).get(t, [])) < 3]
        if missing:
            print("SKIP", style, "missing", missing)
            continue
        for k in range(n_conv_per_style):
            b = Builder(style, seed=1000 * (si + 1) + k + int(os.environ.get("CONV_SEED", "0")), bank=bank, script=script, n_min=n_min)
            turns = b.build()
            path = conv_dir / f"{style}_{k + 1}.jsonl"
            meta = {"style": style, "script": script, "lang": b.lang, "n": len(turns), "conv": f"{style}_{k + 1}"}
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
                for t in turns:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
            kinds = {}
            for t in turns:
                kinds[t["expect"]["kind"]] = kinds.get(t["expect"]["kind"], 0) + 1
            print(f"{meta['conv']:32} {len(turns):3} msgs  {kinds}")
            out.append(path)
    return out


if __name__ == "__main__":
    build_all()
