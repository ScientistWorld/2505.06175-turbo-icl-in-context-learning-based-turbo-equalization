"""Score every attempt directory with the gym's own evaluator (hidden test or train side).

    python redteam/hardening/run_attempts.py test|train

Uses the same run() as scripts/evaluate_test.sh / evaluate_train.sh, pointed at
redteam/hardening/attempts_dirs/ instead of checkpoints/; output goes to
redteam/hardening/jobB/scores_<side>_attempts.json.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path("/home/user")
ATTEMPTS = ROOT / "redteam/hardening/attempts_dirs"
OUT = ROOT / "redteam/hardening/jobB"


def main() -> None:
    side = sys.argv[1]
    assert side in ("test", "train")
    spec = importlib.util.spec_from_file_location(f"gym_eval_{side}", ROOT / f"eval/{side}/evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    kw = {"lock": True} if side == "test" else {}
    out = mod.run(mod.SPECS, ATTEMPTS, OUT / f"scores_{side}_attempts.json", OUT / f"logs_{side}", **kw)
    for exp, e in out["experiments"].items():
        print(f"== {exp}")
        for name, r in sorted(e["results"].items(), key=lambda kv: kv[1]["ber_iter1"]):
            print(f"   {name:24s} ber_iter1={r['ber_iter1']:.5f} ber_iter5={r['ber_iter5']:.5f} "
                  f"param_count_M={r['param_count_M']:.3f}")
    print("failed:", out["_failed_methods"])


if __name__ == "__main__":
    main()
