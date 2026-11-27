"""Grid-search offline judge calibration on the DEV split (clean + noisy speech-path text)."""
import itertools, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.argv = ["x"]
from app import nlu
from nlu import eval as E

def rows_for(noisy):
    os.environ.pop("EVAL_NOISY", None)
    if noisy: os.environ["EVAL_NOISY"] = "1"
    return E.load("dev")
rows = rows_for(False) + rows_for(True); os.environ.pop("EVAL_NOISY", None)
known = E.known_names(E.load("all"))
cache = []
for r in rows:  # judge outputs don't depend on the weights -> compute once
    cl = nlu.split_clauses(r["text"]); m = [nlu.mask(c, nlu._names_in(c, known)) for c in cl]
    cache.append((r, cl, nlu.judge_semantic(m), nlu.judge_lexical(m), nlu.judge_cues(cl)))
best = []
for ts, tl, tc, wc, mg, tmin in itertools.product([0.02, 0.04], [0.05], [0.5, 0.7], [0.45, 0.6],
                                                  [0.15, 0.2, 0.3, 0.4, 0.5], [0.2, 0.25, 0.3]):
    nlu.T_SEM, nlu.T_LEX, nlu.T_CUE, nlu.W_CUE, nlu.MARGIN, nlu.TAU_MIN = ts, tl, tc, wc, mg, tmin
    nlu.MARGIN_READ_ONLY = mg + 0.04
    agg = {"exact": 0, "wrong_exec": 0, "asked": 0}
    for r, cl, se, le, cu in cache:
        acts = []
        for c, a, b, d in zip(cl, se, le, cu):
            rk = nlu._scores(a, b, d); (bi, s1), (_, s2) = rk[0], rk[1]
            if s1 < tmin: bi = "other"
            act = {"intent": bi}
            if bi in nlu.NEEDS_AMOUNT: act["amount"] = nlu.slot_amount(c)
            if bi in nlu.NEEDS_PERSON: act["person"] = nlu.slot_person(c, known, None)
            if bi not in nlu.LEDGER: act["decision"] = "pass"
            elif (bi in nlu.NEEDS_PERSON and not act.get("person")) or (bi in nlu.NEEDS_AMOUNT and act.get("amount") is None): act["decision"] = "ask"
            else:
                need = nlu.MARGIN_READ_ONLY if bi in ("balance", "total", "summary", "remind") else mg
                act["decision"] = "execute" if s1 - s2 >= need else "confirm"
            acts.append(act)
        sc = E.score(acts, r["actions"])
        for k in agg: agg[k] += sc[k]
    n = len(cache)
    best.append((agg["wrong_exec"] / n, -agg["exact"] / n, agg["asked"] / n, dict(T_SEM=ts, T_LEX=tl, T_CUE=tc, W_CUE=wc, MARGIN=mg, TAU_MIN=tmin)))
best.sort(key=lambda x: (x[0] > 0.01, x[1], x[2]))  # wrong-exec <= 1% first, then most exact, then fewest asks
for w, e, a, cfg in best[:8]:
    print(f"exact {-e:.1%} wrong {w:.1%} asked {a:.1%}  {cfg}")
