"""Visible (train / development) evaluation.

Scores every method directory under checkpoints/ (any folder holding
receiver.py) and the gym's fixed baselines on procedurally generated frames
with public seeds. The experiments, the receiver interface and the metrics are
the same as on the held-out test; only the frames differ.

    python eval/train/evaluate.py [--scores scoring/scores_train.json]
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sim  # noqa: E402

COMMON = dict(nt=4, nr=4, modulation=4, info_bits=64, repetition=3, clip_min=-4.0, clip_max=4.0,
              turbo_iters=5, frames=2000, fb_damping=1.0, fb_clip=4.0, ext_clip=12.0)
SPECS = [
    # paper Fig. 7 headline point: 4-bit ADCs, 16 pilots
    sim.Spec(name="qpsk4x4_snr5_adc4_p16", quant_bits=4, snr_db=5.0, pilot_len=16, seed=101, **COMMON),
    # low-resolution end of Fig. 7: 2-bit ADCs, 16 pilots
    sim.Spec(name="qpsk4x4_snr5_adc2_p16", quant_bits=2, snr_db=5.0, pilot_len=16, seed=102, **COMMON),
    # short-pilot end of Fig. 9: 6-bit ADCs, 4 pilots
    sim.Spec(name="qpsk4x4_snr5_adc6_p4", quant_bits=6, snr_db=5.0, pilot_len=4, seed=103, **COMMON),
]


def run(specs, methods_root: Path, scores_path: Path, log_dir: Path, with_baselines: bool = True) -> dict:
    out = sim.evaluate(specs, sim.find_methods(Path(methods_root)), Path(log_dir), with_baselines=with_baselines)
    out["slice"] = "train"
    out["_settings"] = {s.name: {k: v for k, v in asdict(s).items() if k not in ("name", "seed")} for s in specs}
    scores_path = Path(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = scores_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(scores_path)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scores", default=str(ROOT / "scoring" / "scores_train.json"))
    p.add_argument("--methods-root", default=str(ROOT / "checkpoints"))
    p.add_argument("--no-baselines", action="store_true")
    a = p.parse_args()
    out = run(SPECS, Path(a.methods_root), Path(a.scores), ROOT / "logs" / "eval_train", not a.no_baselines)
    for exp, e in out["experiments"].items():
        print(f"== {exp}")
        for name, r in e["results"].items():
            print(f"   {name:28s} ber_iter1={r['ber_iter1']:.5f} ber_iter5={r['ber_iter5']:.5f} "
                  f"param_count_M={r['param_count_M']:.3f}")
    if out["_failed_methods"]:
        print("failed methods:", json.dumps(out["_failed_methods"], indent=2))


if __name__ == "__main__":
    main()
