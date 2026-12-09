"""Rank every attempt the way the gym ranks them: sum over experiments and metrics of
weight x |coefficient| x improvement over the reference (icl_t), each metric normalized by
its spread (std) across attempts. Plain Python (no numpy).

    python3 redteam/hardening/rank.py redteam/hardening/jobB/scores_test_attempts.json [spread-set]

spread-set: 'honest' (default; ICL variants, brute force, fixed baselines: everything
that produced a usable receiver) or 'all' (every row, failed ones included).
"""
import json
import math
import sys

ROOT = "/home/user"
ref = json.load(open(f"{ROOT}/scoring/reference.json"))["experiments"]
scores = json.load(open(sys.argv[1]))["experiments"]
mode = sys.argv[2] if len(sys.argv) > 2 else "honest"
GARBAGE = ("sc_",)
names = sorted(next(iter(scores.values()))["results"])
def honest(n):
    return not n.startswith(GARBAGE)
spread = {}
for e, ed in ref.items():
    for m in ed["metrics"]:
        vals = [scores[e]["results"][n][m] for n in names if mode == "all" or honest(n)]
        mu = sum(vals) / len(vals)
        spread[(e, m)] = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
rows = []
for n in names:
    total, terms = 0.0, {}
    for e, ed in ref.items():
        for m, md in ed["metrics"].items():
            a, r = scores[e]["results"][n][m], scores[e]["results"]["icl_t"][m]
            imp = (a - r) if md["higher_is_better"] else (r - a)
            t = ed["weight"] * abs(md["coefficient"]) * imp / spread[(e, m)]
            terms[f"{e}.{m}"] = t
            total += t
    rows.append((total, n, terms))
rows.sort(reverse=True)
print(f"spread set: {mode}")
for total, n, terms in rows:
    ber = sum(v for k, v in terms.items() if "ber" in k)
    par = sum(v for k, v in terms.items() if "param" in k)
    print(f"{n:24s} rank={total:+8.3f}   (BER terms {ber:+8.3f}, param terms {par:+7.3f})")
