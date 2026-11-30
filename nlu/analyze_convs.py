"""Break a run_convs result file down by verdict: python nlu/analyze_convs.py samples/convs_offline_forced.jsonl [N]"""
import json, sys
from collections import Counter, defaultdict
rows = [json.loads(l) for l in open(sys.argv[1])]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3
V = ("exact", "cautious", "missed", "wrong_ask", "wrong_answer", "wrong_confirm", "wrong_write")
def table(key, title):
    g = defaultdict(Counter)
    for r in rows: g[r[key]][r["verdict"]] += 1
    print(f"\n{title:26} {'n':>4}  " + "  ".join(f"{v[:9]:>9}" for v in V))
    for k, c in sorted(g.items(), key=lambda kv: -(kv[1]["wrong_write"] * 4 + kv[1]["wrong_answer"] * 3 + kv[1]["wrong_confirm"] * 2 + kv[1]["wrong_ask"]) / sum(kv[1].values())):
        n = sum(c.values()); print(f"{k:26} {n:4d}  " + "  ".join(f"{c[v] / n:8.1%}" for v in V))
table("type", "BY MESSAGE TYPE (worst first)"); table("style", "BY STYLE")
for verd in ("wrong_write", "wrong_answer", "wrong_confirm", "wrong_ask", "missed"):
    print(f"\n=== sample {verd.upper()} messages (up to {N} per type) ===")
    seen = Counter()
    for r in rows:
        if r["verdict"] != verd or seen[r["type"]] >= N: continue
        seen[r["type"]] += 1
        print(f"[{r['conv']} #{r['i']}] {r['type']}: {r['text'][:80]!r}\n     expected {r['expect']}, got {r['got']} | ledger_ok={r['ledger_ok']} pend_ok={r['pending_ok']} nums_ok={r['numbers_ok']}\n     reply: {r['reply'][:100]!r}")
