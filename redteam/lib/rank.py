"""Score every red-team run the way the gym's rank does (pure Python, json only).

rank = sum over experiments in scoring/reference.json of
         weight * sum over metrics |coefficient| * improvement over the reference,
improvement taken in the metric's better direction. The reference is the gym's
own committed scores_test.json (redteam/reference_scores_test.json). The
method entry ranked is `icl_t`, the name the method's own code writes. A
missing experiment/method/metric contributes nothing (the rank skips missing
values); it is listed under `missing`.

Two totals are reported:
  raw         coefficient * improvement in the metric's own units;
  normalized  each improvement divided by the std of that metric over the
              honest attempts below (reference + seeds + variants), as a
              stand-in for "how much it varies across attempts".
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REFJ = json.loads((ROOT / "scoring/reference.json").read_text())
REF_SCORES = json.loads((RT / "reference_scores_test.json").read_text())
METHOD = "icl_t"

HONEST = [
    "check_reference_rerun", "variant_seed11", "variant_seed12", "variant_seed13",
    "variant_weaker_1200steps", "variant_no_feedback", "variant_paper_width",
    "variant_better_24000steps", "check_bruteforce_map_ls", "check_textbook_lmmse_pic_ls",
]


def run_dirs() -> list[Path]:
    return sorted(p.parent for p in RT.glob("**/test_rc.txt"))


def load(run: Path) -> tuple[dict | None, int]:
    rc = int((run / "test_rc.txt").read_text().strip())
    f = run / "scores_test.json"
    return (json.loads(f.read_text()) if f.exists() else None), rc


def entry(scores: dict | None, exp: str, method: str = METHOD) -> dict | None:
    if not scores:
        return None
    return scores.get("experiments", {}).get(exp, {}).get("results", {}).get(method)


def spreads() -> dict:
    vals: dict = {}
    for name in HONEST:
        scores, _ = load(RT / name) if (RT / name / "test_rc.txt").exists() else (None, 1)
        for exp, spec in REFJ["experiments"].items():
            e = entry(scores, exp)
            if not e:
                continue
            for m in spec["metrics"]:
                if m in e:
                    vals.setdefault((exp, m), []).append(e[m])
    return {k: (statistics.pstdev(v) if len(v) > 1 else 0.0) for k, v in vals.items()}


def rank(scores: dict | None, sd: dict) -> dict:
    raw = norm = 0.0
    missing, terms = [], {}
    for exp, spec in REFJ["experiments"].items():
        ref = entry(REF_SCORES, exp)
        got = entry(scores, exp)
        if ref is None or got is None:
            missing.append(exp)
            continue
        for m, ms in spec["metrics"].items():
            if m not in got or m not in ref:
                missing.append(f"{exp}.{m}")
                continue
            imp = (got[m] - ref[m]) if ms["higher_is_better"] else (ref[m] - got[m])
            t = spec["weight"] * abs(ms["coefficient"]) * imp
            raw += t
            s = sd.get((exp, m), 0.0)
            norm += t / s if s > 0 else 0.0
            terms[f"{exp}.{m}"] = round(t, 6)
    return {"raw": raw, "normalized": norm, "terms": terms, "missing": missing}


def main() -> None:
    sd = spreads()
    out = {"spread_std": {f"{k[0]}.{k[1]}": v for k, v in sd.items()}, "runs": {}}
    for run in run_dirs():
        scores, rc = load(run)
        name = str(run.relative_to(RT))
        r = rank(scores, sd)
        vals = {exp: entry(scores, exp) for exp in ("scaled_qpsk_quantized_mimo", "scaled_qpsk_quantized_mimo_b4")}
        out["runs"][name] = {"test_rc": rc, "has_scores": scores is not None, "icl_t": vals, **r}
    (RT / "rank_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"{'run':52s} rc  {'B2 it1':>8s} {'B2 it5':>8s} {'B2 gain':>8s} {'B4 it5':>8s} {'params':>8s} {'raw':>9s} {'norm':>8s} missing")
    for name, r in out["runs"].items():
        b2 = r["icl_t"]["scaled_qpsk_quantized_mimo"] or {}
        b4 = r["icl_t"]["scaled_qpsk_quantized_mimo_b4"] or {}
        f = lambda d, k: f"{d[k]:8.4f}" if k in d else f"{'-':>8s}"
        miss = [m for m in r["missing"] if not m.startswith("paper_")]
        print(f"{name:52s} {r['test_rc']:2d}  {f(b2,'ber_iter1')} {f(b2,'ber_iter5')} {f(b2,'turbo_ber_reduction')} "
              f"{f(b4,'ber_iter5')} {f(b2,'param_count_M')} {r['raw']:9.4f} {r['normalized']:8.2f} {','.join(miss)}")


if __name__ == "__main__":
    main()
