"""The khata turn: understand (app/nlu.py) -> decide -> run tools -> reply from templates.

No model ever calculates or phrases a money statement: models only propose WHAT was asked; code checks it,
runs the tools (all maths in Decimal) and fills the reply templates with the tools' own numbers.

    handle(text, lang, shop, use_llm) -> {"kind": "ledger"|"chat", "events": [...], "reply": str}
    kind == "chat" means "not about the credit book" - the caller answers conversationally.
"""
import re
from contextlib import contextmanager
from datetime import datetime, timedelta
from decimal import Decimal

from . import nlu, rules, tools as T

READ_ONLY = {"balance", "total", "summary", "remind"}


@contextmanager
def _shop(shop: str):
    token = T.SHOP.set(T._safe_shop(shop))
    try:
        yield
    finally:
        T.SHOP.reset(token)


def known_customers(shop: str) -> list[str]:
    with _shop(shop):
        return [v["name"] for v in T._load(T.LEDGER, {}).values()]


def _state(shop: str, **update):
    with _shop(shop):
        st = T._load("state.json", {}) or {}
        if update:
            st.update(update)
            T._save("state.json", st)
        return st


def _load_plan(shop: str):
    with _shop(shop):
        p = T._load(T.PENDING, None)
    if not p:
        return None
    if datetime.now(T.IST) - datetime.fromisoformat(p["ts"]) > timedelta(minutes=5):
        return None
    if "plan" not in p:  # single entry saved by the older tool path
        p = {"plan": [{"op": "add", **{k: p[k] for k in ("person", "kind", "amount", "note") if k in p},
                       "reasons": p.get("reasons", []), "candidates": p.get("candidates", [])}], "ts": p["ts"]}
    return p


def _save_plan(shop: str, plan: list | None):
    with _shop(shop):
        T._save(T.PENDING, {"plan": plan, "ts": T.now().isoformat(timespec="seconds")} if plan else None)


def _checks(shop: str, person: str, kind: str, amount) -> tuple[list, list]:
    """Why an entry must be read back first: new customer / similar name / no account / large amount."""
    with _shop(shop):
        book = T._load(T.LEDGER, {})
        existing = T._match_person(book, person)
        reasons, similar = [], []
        if not existing:
            similar = T._similar_people(book, person)
            reasons.append("similar_name" if similar else ("no_account_payment" if kind == "payment" else "new_customer"))
        if Decimal(str(amount)) > T.CONFIRM_ABOVE:
            reasons.append("large_amount")
        return reasons, similar


# ------------------------------------------------------------------ replies (templates only)
def _amt(x) -> str:
    return rules._r(x)


def plan_question(plan: list, lang: str) -> str:
    en = lang == "en-IN"
    parts, notes = [], []
    for e in plan:
        if e["op"] == "undo":
            parts.append("remove the last entry" if en else "आखिरी एंट्री हटाऊँ")
            continue
        p, a = e["person"], _amt(e["amount"])
        if e["kind"] == "credit":
            parts.append(f"{a} rupees credit for {p}" if en else f"{p} को {a} रुपये उधार")
        else:
            parts.append(f"{a} rupees received from {p}" if en else f"{p} से {a} रुपये जमा")
        r = e.get("reasons", [])
        if e.get("candidates"):
            notes.append(f"is it {' or '.join(e['candidates'])}, or a new customer {p}?" if en else
                         f"{' या '.join(e['candidates'])}, या नए ग्राहक {p}?")
        elif "no_account_payment" in r:
            notes.append(f"{p} has no account; this opens one with an advance" if en else
                         f"{p} का कोई खाता नहीं है, नया खाता एडवांस के साथ खुलेगा")
        elif "new_customer" in r:
            notes.append(f"{p} is a new customer" if en else f"{p} नए ग्राहक हैं")
    joined = (" and " if en else " और ").join(parts)
    note = (" (" + "; ".join(notes) + ")") if notes else ""
    return (f"{joined[0].upper() + joined[1:]}{note}. Correct? Say yes or no." if en else
            f"{joined}{note}। सही है? हाँ या ना बोलिए।")


def _ask_line(a: dict, lang: str) -> str:
    en = lang == "en-IN"
    if a.get("person") in (None, "<prev>"):
        return ("Whose account?" if en else "किसके खाते में?") if a["intent"] in nlu.NEEDS_PERSON else ""
    return f"How much for {a['person']}?" if en else f"{a['person']} के कितने रुपये?"


# ------------------------------------------------------------------ confirmation of a pending plan
def _consistent(t: str, answer: str) -> bool:
    """A judge said yes/no, but the sentence also contains the OPPOSITE explicit word ("हौ, नक्को"): don't act."""
    return not (T._NO.search(t) if answer == "yes" else T._YES.search(t))


def _answer(text: str, plan: dict, use_llm: bool = False):
    """yes / no / a chosen candidate name, or None if this isn't an answer."""
    t = rules.fix_asr(text)
    entries = plan["plan"]
    if len(entries) == 1 and entries[0].get("op") == "add":
        a = T.confirm_reply(t, {"person": entries[0]["person"], "amount": entries[0]["amount"],
                                "candidates": entries[0].get("candidates") or []})
        if a:
            return a
    elif len(t.split()) <= 6:
        yes, no = bool(T._YES.search(t)), bool(T._NO.search(t))
        if yes != no:
            return {"answer": "yes" if yes else "no"}
    if len(t.split()) <= 5:  # short dialect answers ("बस छोड़ दो", "हव"): ask a judge, strictly
        if use_llm:
            acts = nlu.judge_llm(text) or []
            if len(acts) == 1 and acts[0]["intent"] in ("yes", "no") and _consistent(t, acts[0]["intent"]):
                return {"answer": acts[0]["intent"]}
            return None
        r = nlu._understand_offline(text, [], None, None)["actions"]
        if (r and r[0]["intent"] in ("yes", "no") and r[0].get("margin", 0) >= 0.15 and r[0].get("score", 0) >= 0.6
                and _consistent(t, r[0]["intent"])):
            return {"answer": r[0]["intent"]}
    return None


def _run_plan(shop: str, plan: dict, ans: dict, lang: str):
    _save_plan(shop, None)
    en = lang == "en-IN"
    if ans["answer"] != "yes":
        return [], "OK, nothing was recorded." if en else "ठीक है, कुछ नहीं लिखा।"
    events, lines = [], []
    with _shop(shop):
        for e in plan["plan"]:
            if e["op"] == "undo":
                res = T.run("ledger_undo", {}, shop=shop)
                events.append({"name": "ledger_undo", "args": {}, "result": res})
                lines.append(rules.reply("ledger_undo", {}, res, lang))
                continue
            res = {"ok": True, **T._commit(e, person_override=ans.get("person"))}
            events.append({"name": "ledger_confirm", "args": ans, "result": res})
            lines.append(rules.reply("ledger_confirm", {"person": e["person"]}, res, lang))
            _state(shop, prev=res.get("person"))
    return events, " ".join(lines)


# ------------------------------------------------------------------ main entry
def handle(text: str, lang: str, shop: str = "demo", use_llm: bool = True) -> dict:
    en = lang == "en-IN"
    plan = _load_plan(shop)
    if plan:
        ans = _answer(text, plan, use_llm)
        if ans:
            ev, reply = _run_plan(shop, plan, ans, lang)
            return {"kind": "ledger", "events": ev, "reply": reply}

    prev = _state(shop).get("prev")
    u = nlu.understand(text, known_customers(shop), prev, use_llm=use_llm)
    # a read-only answer nobody clearly asked for is still a wrong answer: only when the judges are sure
    acts = [a for a in u["actions"] if a["intent"] in nlu.LEDGER
            and not (a["intent"] in READ_ONLY and a.get("decision") == "confirm")]

    if not acts:
        if plan and len(rules.fix_asr(text).split()) <= 5:
            # a short unclear reply while a question is open ("हो हो हो"): ask the same question again
            return {"kind": "ledger", "events": [], "nlu": u,
                    "reply": ("Sorry, I didn't get that. " if en else "माफ़ कीजिए, समझ नहीं आया। ")
                    + plan_question(plan["plan"], lang)}
        if any(a["intent"] in ("yes", "no") for a in u["actions"]):
            return {"kind": "ledger", "events": [], "nlu": u,
                    "reply": "There is nothing waiting for a yes or no." if en else "अभी कुछ भी हाँ/ना के लिए बाकी नहीं है।"}
        return {"kind": "chat", "events": [], "nlu": u, "reply": ""}

    events, lines, new_plan = [], [], []
    if plan:  # the user moved on to a new instruction: the open question is dropped, and we say so
        _save_plan(shop, None)
        lines.append("The earlier question is cancelled." if en else "पिछला सवाल रद्द।")
    for a in acts:
        intent, person = a["intent"], a.get("person")
        if person == "<prev>":
            person = None
        if a["decision"] == "ask" or (intent in nlu.NEEDS_PERSON and not person):
            line = _ask_line({**a, "person": person}, lang)
            if line:
                lines.append(line)
            continue
        if intent in ("credit", "payment"):
            reasons, similar = _checks(shop, person, intent, a["amount"])
            if a["decision"] == "confirm":
                reasons.append("unsure")
            entry = {"op": "add", "person": person, "kind": intent, "amount": T.money(Decimal(str(a["amount"]))),
                     "note": "", "reasons": reasons, "candidates": similar}
            if reasons:
                new_plan.append(entry)
            else:
                with _shop(shop):
                    res = {"ok": True, **T._commit(entry)}
                events.append({"name": "ledger_add", "args": {k: entry[k] for k in ("person", "kind", "amount")},
                               "result": res})
                lines.append(rules.reply("ledger_add", {"person": person}, res, lang))
            _state(shop, prev=person)
        elif intent == "undo":
            if a["decision"] == "execute":
                res = T.run("ledger_undo", {}, shop=shop)
                events.append({"name": "ledger_undo", "args": {}, "result": res})
                lines.append(rules.reply("ledger_undo", {}, res, lang))
            else:
                new_plan.append({"op": "undo"})
        else:  # read-only: balance / total / summary / remind
            tool, args = {"balance": ("ledger_balance", {"person": person}), "total": ("ledger_balance", {}),
                          "summary": ("ledger_summary", {"day": "today"}),
                          "remind": ("payment_reminder", {"person": person, "lang": "en" if en else "hi"})}[intent]
            res = T.run(tool, args, shop=shop)
            events.append({"name": tool, "args": args, "result": res})
            if (intent == "balance" and res.get("ok") and res.get("history")
                    and re.search(r"(पहले|था|थी|थे|pehle|pahle|tha|before|earlier|previous)", text, re.I)):
                before, now = res["balance_before_last_entry"], res["balance_due"]   # both computed in code
                who = res.get("person", person)
                lines.append(f"Before the last entry {who} owed {_amt(before)} rupees; now {_amt(now)} rupees."
                             if en else f"{who} का आखिरी एंट्री से पहले {_amt(before)} रुपये बाकी था, अब {_amt(now)} रुपये है।")
            else:
                lines.append(rules.reply(tool, args, res, lang))
            if person:
                _state(shop, prev=res.get("person") or person)

    if new_plan:
        _save_plan(shop, new_plan)
        events.append({"name": "plan", "args": {}, "result": {"ok": False, "needs_confirmation": True,
                                                              "plan": new_plan}})
        lines.append(plan_question(new_plan, lang))
    return {"kind": "ledger", "events": events, "reply": " ".join(l for l in lines if l), "nlu": u}
