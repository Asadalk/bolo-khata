"""Run long-conversation tests against the khata brain and score every message.

  python nlu/run_convs.py --mode offline --run forced
  python nlu/run_convs.py --mode full    --run forced --convs 'standard_hindi_1,bhojpuri_1'

mode    offline = judges only (what the keyless Docker image does);  full = + local LLM judge (the live link)
run     forced  = after EVERY message the system's state is reset to the EXPECTED state, so each message is judged on
                  its own (clean per-message accuracy);
        free    = nothing is reset, mistakes carry forward (what a real session feels like)

Per message we check:  kind (execute / ask-to-confirm / answer / re-ask / ask-for-missing / nothing)
                       ledger after the message == true ledger          pending question == expected question
                       numbers spoken in the reply contain the expected ones      'prev' customer (for pronouns)
"""
import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TMP = tempfile.mkdtemp(prefix="convs_", dir=str(ROOT / "samples"))
os.environ["TOOLS_DATA_DIR"] = TMP

from app import khata, llm, tools as T  # noqa: E402

CONV_DIR = ROOT / "nlu" / "data" / "convs"
VERDICTS = ("exact", "cautious", "missed", "wrong_ask", "wrong_answer", "wrong_confirm", "wrong_write")
REASK = ("माफ़ कीजिए, समझ नहीं आया", "Sorry, I didn't get that")
ASKSLOT = ("किसके खाते में", "Whose account", "के कितने रुपये", "How much for")
READ_ONLY = {"ledger_balance", "ledger_summary", "payment_reminder"}


def sys_state(shop):
    with khata._shop(shop):
        book = T._load(T.LEDGER, {})
    entries, bal = [], {}
    for v in book.values():
        bal[v["name"]] = T._balance(v)
        for e in v["entries"]:
            entries.append((e["ts"], v["name"], e["kind"], float(e["amount"])))
    entries.sort()
    plan = khata._load_plan(shop)
    pend = []
    if plan:
        for e in plan["plan"]:
            pend.append({"person": e.get("person"), "kind": e.get("kind", e.get("op")),
                         "amount": float(e["amount"]) if "amount" in e else 0.0})
    prev = khata._state(shop).get("prev")
    return {"bal": bal, "entries": entries, "pending": pend, "has_pending": bool(plan), "prev": prev}


def find(names, target):
    return next((n for n in names if T.names_match(n, target)), None)


def ledger_ok(st, sim_exp):
    exp = sim_exp["ledger"]
    if len(st["entries"]) != sim_exp["entries"]:
        return False
    for p, b in exp.items():
        n = find(st["bal"], p)
        if n is None or Decimal(str(st["bal"][n])) != Decimal(b):
            return False
    for n, b in st["bal"].items():     # an account the simulator doesn't have
        if find(exp, n) is None:
            return False
    return True


def pending_ok(st, sim_exp):
    exp = sim_exp["pending"]
    got = st["pending"]
    if len(exp) != len(got):
        return False
    rest = list(got)
    for e in exp:
        hit = next((g for g in rest if g["kind"] == e["kind"] and abs(g["amount"] - float(e["amount"])) < 0.01
                    and T.names_match(g["person"], e["person"])), None)
        if hit is None:
            return False
        rest.remove(hit)
    return True


def numbers_in(text):
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))}


def classify(before, after, out):
    changed = before["entries"] != after["entries"]
    pend_new = after["has_pending"] and after["pending"] != before["pending"]
    reply = out.get("reply", "") or ""
    if changed and pend_new:
        return "MIXED"
    if changed:
        return "EXEC"
    if pend_new:
        return "CONFIRM"
    if before["has_pending"] and after["has_pending"] and reply.startswith(REASK):
        return "REASK"
    if out.get("kind") == "chat":
        return "NOOP"
    if any(e.get("name") in READ_ONLY for e in out.get("events", [])):
        return "ANSWER"
    if any(m in reply for m in ASKSLOT):
        return "ASKSLOT"
    return "NOOP"


def resync(shop, exp):
    """forced mode: put the system into the EXPECTED state (ledger, pending question, last customer)."""
    with khata._shop(shop):
        book = {}
        now = T.now()
        ents = exp["_entries"]
        for idx, e in enumerate(ents):
            ts = (now - timedelta(seconds=len(ents) - idx + 1)).isoformat(timespec="seconds")
            key = T._name_key(e["person"])
            book.setdefault(key, {"name": e["person"], "entries": []})["entries"].append(
                {"ts": ts, "kind": e["kind"], "amount": T.money(Decimal(e["amount"])), "note": ""})
        for p in exp["known"]:
            book.setdefault(T._name_key(p), {"name": p, "entries": []})
        T._save(T.LEDGER, book)
    if exp["pending"]:
        plan = []
        for e in exp["pending"]:
            reasons, similar = khata._checks(shop, e["person"], e["kind"], e["amount"])
            plan.append({"op": "add", "person": e["person"], "kind": e["kind"], "amount": T.money(Decimal(e["amount"])),
                         "note": "", "reasons": reasons, "candidates": similar})
        khata._save_plan(shop, plan)
    else:
        khata._save_plan(shop, None)
    khata._state(shop, prev=exp["prev"])


def _canon(name, names):
    return next((n for n in names if T.names_match(n, name)), name)


def _delta(after_entries, before_entries):
    """Multiset difference of ledger entries (person, kind, amount): what the message ADDED and REMOVED."""
    from collections import Counter
    a, b = Counter(after_entries), Counter(before_entries)
    return a - b, b - a


def verdict(before, after, exp, prev_exp, got, k_ok, l_ok, p_ok, n_ok):
    """exact | cautious (asked instead of acting: safe friction) | missed (did nothing / did not understand)
    | wrong_ask (asked or answered something not requested; the book is untouched)
    | wrong_answer (spoke a wrong number / wrong customer's figure)
    | wrong_write (CHANGED THE BOOK wrongly, or queued a confirmation for an entry nobody asked for)."""
    from collections import Counter
    if k_ok and l_ok and p_ok and n_ok:
        return "exact"
    names = list(exp["known"]) + [e["person"] for e in exp["pending"]] + list(prev_exp["known"])
    cur = [(e["person"], e["kind"], float(e["amount"])) for e in exp["_entries"]]
    old = [(e["person"], e["kind"], float(e["amount"])) for e in prev_exp["_entries"]]
    exp_add, exp_rem = _delta(cur, old)
    sys_cur = [(_canon(n, names), k, a) for _, n, k, a in after["entries"]]
    sys_old = [(_canon(n, names), k, a) for _, n, k, a in before["entries"]]
    sys_add, sys_rem = _delta(sys_cur, sys_old)
    safe_state = not (sys_add - exp_add) and not (sys_rem - exp_rem)
    legit = exp_add + _delta([(e["person"], e["kind"], float(e["amount"])) for e in exp["pending"]], [])[0]
    pend_sys = [(_canon(e["person"], names), e["kind"], float(e["amount"])) for e in after["pending"]
                if e["kind"] in ("credit", "payment")]
    safe_pend = not (Counter(pend_sys) - legit)
    if not safe_state:
        return "wrong_write"                     # the BOOK was changed wrongly
    if not safe_pend:
        return "wrong_confirm"                   # nothing saved, but it read back the WRONG entry for confirmation
    if k_ok and not n_ok:
        return "wrong_answer"
    if got in ("CONFIRM", "MIXED") and exp["kind"] in ("EXEC", "MIXED", "CONFIRM"):
        return "cautious"
    if got == "NOOP" and (exp["kind"] != "NOOP" or not p_ok):
        return "missed"
    if got == "REASK" and exp["kind"] == "NOOP":
        return "missed"                          # a 'no' it did not understand: it asked again
    if got in ("REASK", "ASKSLOT") and exp["kind"] in ("EXEC", "ANSWER", "CONFIRM", "MIXED"):
        return "cautious"
    return "wrong_ask"


def load_conv(path):
    lines = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return lines[0]["meta"], lines[1:]


def run_conv(path, mode, run):
    meta, turns = load_conv(path)
    shop = "c_" + meta["conv"]
    use_llm = mode == "full"
    recs = []
    prev_exp = {"known": [], "_entries": [], "pending": []}
    for t in turns:
        exp = t["expect"]
        before = sys_state(shop)
        t0 = time.perf_counter()
        try:
            out = khata.handle(t["text"], t["lang"], shop, use_llm=use_llm)
            err = None
        except Exception as e:  # a crash is a failed message, not a crashed run
            out, err = {"kind": "ledger", "events": [], "reply": ""}, f"{type(e).__name__}: {e}"
        ms = (time.perf_counter() - t0) * 1000
        after = sys_state(shop)
        got = classify(before, after, out)
        l_ok, p_ok = ledger_ok(after, exp), pending_ok(after, exp)
        prev_ok = (exp["prev"] is None and after["prev"] is None) or (
            exp["prev"] is not None and after["prev"] is not None and T.names_match(after["prev"], exp["prev"]))
        reply = out.get("reply", "") or ""
        n_ok = all(float(x) in numbers_in(reply) for x in exp["numbers"]) if exp["numbers"] else True
        # chat path replies are produced by the chat LLM later; a 'chat' turn has no numbers to check
        if out.get("kind") == "chat":
            n_ok = True
        k_ok = got == exp["kind"]
        verd = verdict(before, after, exp, prev_exp, got, k_ok, l_ok, p_ok, n_ok) if run == "forced" else (
            "exact" if (k_ok and l_ok and p_ok and n_ok) else "wrong")
        prev_exp = exp
        rec = {"verdict": verd, "conv": meta["conv"], "style": meta["style"], "i": t["i"], "type": t["type"], "text": t["text"],
               "expect": exp["kind"], "got": got, "kind_ok": k_ok, "ledger_ok": l_ok, "pending_ok": p_ok,
               "numbers_ok": n_ok, "prev_ok": prev_ok, "ok": k_ok and l_ok and p_ok and n_ok, "reply": reply[:160],
               "ms": round(ms), "err": err}
        recs.append(rec)
        if run == "forced":
            resync(shop, exp)
    return meta, recs


def summarize(recs, title):
    def agg(rows):
        n = len(rows)
        return n, *(sum(r[k] for r in rows) / n for k in ("ok", "kind_ok", "ledger_ok", "pending_ok", "numbers_ok"))

    def table(groups, name):
        print(f"\n{name:34} {'n':>5} {'ALL ok':>7} {'kind':>6} {'ledger':>7} {'pend':>6} {'nums':>6}")
        for g, rows in sorted(groups.items()):
            n, a, k, l, p, nu = agg(rows)
            print(f"{g:34} {n:5d} {a:7.1%} {k:6.1%} {l:7.1%} {p:6.1%} {nu:6.1%}")
        n, a, k, l, p, nu = agg([r for rs in groups.values() for r in rs])
        print(f"{'TOTAL':34} {n:5d} {a:7.1%} {k:6.1%} {l:7.1%} {p:6.1%} {nu:6.1%}")

    print(f"\n==================== {title} ====================")
    bs, bt, bc = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in recs:
        bs[r["style"]].append(r); bt[r["type"]].append(r); bc[r["conv"]].append(r)
    table(bs, "BY SPEAKING STYLE")
    table(bt, "BY MESSAGE TYPE")
    vc = defaultdict(int)
    for r in recs:
        vc[r["verdict"]] += 1
    n_all = len(recs)
    print("\nVERDICTS: " + " | ".join(f"{k} {vc[k]} ({vc[k] / n_all:.1%})" for k in VERDICTS))
    print("  exact = what the spec says | cautious = asked 'सही है?' instead of acting (safe friction) | missed = did nothing / did not understand")
    print("  wrong_ask = asked/answered something not requested (book untouched) | wrong_answer = spoke a wrong number | wrong_confirm = read back the wrong entry (nothing saved) | wrong_write = CHANGED THE BOOK WRONGLY")
    wrong_writes = sum(1 for r in recs if not r["ledger_ok"])
    print(f"\nconversations: {len(bc)} | messages: {len(recs)} | ledger WRONG after message: {wrong_writes} "
          f"({wrong_writes / len(recs):.1%}) | crashes: {sum(1 for r in recs if r['err'])} | "
          f"median {sorted(r['ms'] for r in recs)[len(recs) // 2]} ms/message")
    perfect = sum(1 for rows in bc.values() if all(r["ok"] for r in rows))
    print(f"conversations with EVERY message correct: {perfect}/{len(bc)}")
    firsts = []
    for c, rows in bc.items():
        bad = next((r["i"] for r in rows if not r["ledger_ok"]), None)
        firsts.append(bad or len(rows) + 1)
    print("first ledger divergence per conversation (message #; 101+ = never):", sorted(firsts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["offline", "full"], default="offline")
    ap.add_argument("--run", choices=["forced", "free"], default="forced")
    ap.add_argument("--convs", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--dir", default="")
    a = ap.parse_args()
    paths = sorted(Path(a.dir or CONV_DIR).glob("*.jsonl"))
    if a.convs:
        want = [x.strip() for x in a.convs.split(",") if x.strip()]
        paths = [p for p in paths if any(p.stem == w or p.stem.startswith(w) for w in want)]
    print(f"mode={a.mode} run={a.run} conversations={len(paths)} llm_available={llm.available()}", flush=True)
    allrecs = []
    out = Path(a.out or ROOT / "samples" / f"convs_{a.mode}_{a.run}.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for p in paths:
            meta, recs = run_conv(p, a.mode, a.run)
            allrecs += recs
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            ok = sum(r["ok"] for r in recs)
            print(f"  {meta['conv']:32} {ok:3d}/{len(recs)} ok  (ledger wrong: {sum(not r['ledger_ok'] for r in recs)})",
                  flush=True)
    summarize(allrecs, f"{a.mode.upper()} / {a.run.upper()}")
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
