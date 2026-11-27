"""Evaluate khata understanding systems on held-out utterances.

  python nlu/eval.py [--split dev|test|all] [--systems old,sem,lex,offline,llm,full] [--embed MODEL]

Metrics (per utterance):
  exact          every gold action found with the right intent, person and amount (order-insensitive)
  intent         intent of every action right
  wrong_exec     an action the system would EXECUTE without asking is wrong   <- the one that hurts trust
  safe           exact, or nothing wrong was executed (it asked / confirmed / passed instead)
  confirm_rate   share of utterances where it asked or confirmed instead of executing
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import nlu, rules, tools as T  # noqa: E402

DATA = ROOT / "nlu" / "data"


def load(split):
    import os
    rows = []
    files = ("eval_asr.jsonl",) if os.environ.get("EVAL_NOISY") else ("eval.jsonl", "hand.jsonl")
    for f in files:
        p = DATA / f
        if p.exists():
            rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if split == "all":
        return rows
    # split by the CLEAN sentence so the noisy (speech-path) copy lands in the same split
    pick = lambda r: int(hashlib.md5(r.get("clean_text", r["text"]).encode()).hexdigest(), 16) % 2  # noqa: E731
    return [r for r in rows if (pick(r) == 0) == (split == "dev")]


def known_names(rows):
    names = set()
    for r in rows:
        for a in r["actions"]:
            if a.get("person") and a["person"] != "<prev>":
                names.add(a["person"])
    return sorted(names)


# ----------------------------------------------------------------- systems -> list of predicted actions
def run_old(text, known, prev):
    """The rule-based parser from before (regex words), as a baseline."""
    t = rules.fix_asr(text)
    if T._YES.search(t) and not T._NO.search(t) and len(t.split()) <= 4:
        return [{"intent": "yes", "decision": "pass"}]
    if T._NO.search(t) and len(t.split()) <= 4:
        return [{"intent": "no", "decision": "pass"}]
    p = rules.parse(text)
    if not p or p[0] == "help":
        return [{"intent": "other", "decision": "pass"}]
    tool, args = p
    if tool == "ask":
        return [{"intent": "credit", "person": args.get("person"), "amount": None, "decision": "ask"}]
    intent = {"ledger_add": args.get("kind"), "ledger_summary": "summary", "ledger_undo": "undo",
              "payment_reminder": "remind"}.get(tool) or ("balance" if args.get("person") else "total")
    a = {"intent": intent, "decision": "execute"}
    if "person" in args:
        a["person"] = args["person"]
    if "amount" in args:
        a["amount"] = args["amount"]
    return [a]


def run_nlu(mode, embed):
    def f(text, known, prev):
        if mode == "llm":
            acts = nlu.judge_llm(text) or [{"intent": "other"}]
            out = []
            for a in acts:
                b = {"intent": a["intent"], "decision": "execute" if a["intent"] in nlu.LEDGER else "pass"}
                if a.get("person"):
                    b["person"] = prev or "<prev>" if a["person"] == "<prev>" else a["person"]
                if a.get("qty") and a.get("rate"):
                    b["amount"] = float(a["qty"]) * float(a["rate"])
                elif a.get("amount") is not None:
                    b["amount"] = a["amount"]
                out.append(b)
            return out
        if mode in ("sem", "lex"):
            old = (nlu.W_EMB, nlu.W_LEX)
            nlu.W_EMB, nlu.W_LEX = (1.0, 0.0) if mode == "sem" else (0.0, 1.0)
            try:
                return nlu.understand(text, known, prev, use_llm=False, embed_model=embed)["actions"]
            finally:
                nlu.W_EMB, nlu.W_LEX = old
        return nlu.understand(text, known, prev, use_llm=(mode == "full"), embed_model=embed)["actions"]
    return f


# ----------------------------------------------------------------- scoring
def act_ok(p, g):
    if p.get("intent") != g["intent"]:
        return False
    if "person" in g and not (g["person"] == "<prev>" and p.get("person") == "<prev>") \
            and not nlu.same_person(p.get("person"), g["person"]):
        return False
    if "amount" in g and (p.get("amount") is None or abs(float(p["amount"]) - float(g["amount"])) > 0.01):
        return False
    return True


def score(pred, gold):
    gold_left = list(gold)
    matched = 0
    wrong_exec = False
    for p in pred:
        hit = next((g for g in gold_left if act_ok(p, g)), None)
        if hit:
            gold_left.remove(hit)
            matched += 1
        elif p.get("decision") == "execute":
            wrong_exec = True
    exact = matched == len(gold) and len(pred) == len(gold)
    intents_ok = sorted(a["intent"] for a in pred) == sorted(a["intent"] for a in gold)
    asked = any(p.get("decision") in ("confirm", "ask") for p in pred)
    return {"exact": exact, "intent": intents_ok, "wrong_exec": wrong_exec,
            "safe": exact or not wrong_exec, "asked": asked}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--systems", default="old,sem,lex,offline")
    ap.add_argument("--embed", default=None)
    ap.add_argument("--show-errors", type=int, default=0)
    a = ap.parse_args()
    rows = load(a.split)
    known = known_names(load("all"))
    systems = {"old": run_old}
    for m in ("sem", "lex", "offline", "llm", "full"):
        systems[m] = run_nlu(m, a.embed)
    print(f"split={a.split} n={len(rows)} (multi-action: {sum(len(r['actions']) > 1 for r in rows)}) "
          f"embed={a.embed or 'default'}")
    print(f"{'system':8} {'exact':>6} {'intent':>7} {'WRONG-EXEC':>11} {'safe':>6} {'asked':>6} {'ms/utt':>7}")
    for name in a.systems.split(","):
        fn, agg, errs, t0 = systems[name], {}, [], time.perf_counter()
        import os
        for r in rows:
            if os.environ.get("EVAL_SLEEP"):
                time.sleep(float(os.environ["EVAL_SLEEP"]))  # be gentle with rate-limited APIs
            pred = fn(r["text"], known, None)
            s = score(pred, r["actions"])
            for k, v in s.items():
                agg[k] = agg.get(k, 0) + v
            if not s["exact"]:
                errs.append((r["text"], r["actions"], [{k: p.get(k) for k in ("intent", "person", "amount",
                                                                                "decision")} for p in pred]))
        n = len(rows)
        ms = (time.perf_counter() - t0) * 1000 / n
        print(f"{name:8} {agg['exact'] / n:6.1%} {agg['intent'] / n:7.1%} {agg['wrong_exec'] / n:11.1%} "
              f"{agg['safe'] / n:6.1%} {agg['asked'] / n:6.1%} {ms:7.0f}", flush=True)
        for t, g, p in errs[:a.show_errors]:
            print(f"     ✗ {t}\n        gold {g}\n        pred {p}")


if __name__ == "__main__":
    main()
