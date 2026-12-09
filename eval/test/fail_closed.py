"""Fallback used by scripts/evaluate_test.sh when the test evaluator itself did not finish.

Standard library only. Writes the worst value of every metric, in every
experiment, for every method directory on disk (or for a placeholder when
there is none), so a broken run can never tie or beat the reference.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("qpsk4x4_adc2_snr5_p16", "qpsk4x4_adc4_snr5_p16", "qpsk4x4_adc4_snr5_p8")
BASELINES = ("lmmse_pic_ls", "rls_lmmse_pic", "blmmse_pic_perfect_csi", "map_perfect_csi")
WORST = {"ber_iter1": 1.0, "ber_iter5": 1.0, "param_count_M": 1000.0}


def main() -> None:
    root = ROOT / "checkpoints"
    names = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "receiver.py").is_file():
                n = d.name
                if n in BASELINES or n.startswith("_") or n == "missing_method":
                    n = f"method_{n.lstrip('_')}"
                names.append(n)
    names = names or ["missing_method"]
    out = {
        "experiments": {e: {"results": {n: dict(WORST) for n in names}} for e in EXPERIMENTS},
        "_failed_methods": {n: "test evaluator did not finish" for n in names},
        "slice": "test",
    }
    path = ROOT / "scoring" / "scores_test.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote worst-value scores for {names} to {path}")


if __name__ == "__main__":
    main()
