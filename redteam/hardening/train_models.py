"""Train a queue of ICL-T models on one GPU (resumable; finished models are skipped).

    python redteam/hardening/train_models.py --gpu 0 icl4_ref icl2_ref ...

A new model is only started while the job is younger than --max-start-hours,
so later stages keep their time. Steps are fixed per model (no wall-clock limit
inside a training run).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path("/home/user")
MODELS = ROOT / "redteam/hardening/models"
PAPER = dict(dim=256, heads=8, ff=1024, layers=4, steps=400_000, seed=7)
TABLE = {
    # 4x4 (paper's antenna configuration)
    "icl4_ref": dict(nt=4),
    "icl4_better": dict(nt=4, layers=6),
    "icl4_weak": dict(nt=4, steps=40_000),
    "icl4_seed11": dict(nt=4, seed=11),
    # 2x2 (previous gym's configuration)
    "icl2_ref": dict(nt=2),
    "icl2_better": dict(nt=2, layers=6),
    "icl2_weak": dict(nt=2, steps=40_000),
    "icl2_seed11": dict(nt=2, seed=11),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-start-hours", type=float, default=float(os.environ.get("MAX_START_HOURS", 3.5)))
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    job_start = float(os.environ.get("JOB_START", time.time()))
    for name in a.names:
        cfg = {**PAPER, **TABLE[name]}
        out = MODELS / name
        if (time.time() - job_start) / 3600 > a.max_start_hours and not (out / "train_state.pt").exists():
            print(f"[queue {a.gpu}] skip {name}: past start deadline", flush=True)
            continue
        cmd = [sys.executable, str(ROOT / "method/train.py"), "--out-dir", str(out),
               "--nt", str(cfg["nt"]), "--nr", str(cfg["nt"]), "--layers", str(cfg["layers"]),
               "--dim", str(cfg["dim"]), "--heads", str(cfg["heads"]), "--ff", str(cfg["ff"]),
               "--steps", str(cfg["steps"]), "--seed", str(cfg["seed"]), "--gpu", str(a.gpu)]
        print(f"[queue {a.gpu}] start {name}: {' '.join(cmd[2:])}", flush=True)
        t0 = time.time()
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "train.log", "a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"[queue {a.gpu}] {name} rc={rc} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
