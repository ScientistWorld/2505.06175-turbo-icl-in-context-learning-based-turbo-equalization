"""Package a trained ICL equalizer as a self-contained gym method directory.

    python method/package.py --trained <train out dir> --dest checkpoints/icl_t [--no-prior]

The destination holds receiver.py (entry point), model.py, weights.pt and
config.json, and does not import anything from outside itself.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def package(trained: Path, dest: Path, use_prior: bool = True) -> None:
    trained, dest = Path(trained), Path(dest)
    if not (trained / "weights.pt").exists():
        raise SystemExit(f"{trained} has no weights.pt (training not finished?)")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copy2(HERE / "receiver.py", dest / "receiver.py")
    shutil.copy2(HERE / "model.py", dest / "model.py")
    shutil.copy2(trained / "weights.pt", dest / "weights.pt")
    cfg = json.loads((trained / "config.json").read_text())
    out = {"model": cfg["model"], "receiver": {"use_prior": use_prior},
           "trained_from": str(trained), "train_args": cfg.get("train_args", {}),
           "finished_steps": cfg.get("finished_steps")}
    (dest / "config.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"packaged {trained} -> {dest} (use_prior={use_prior})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--trained", required=True)
    p.add_argument("--dest", required=True)
    p.add_argument("--no-prior", action="store_true")
    a = p.parse_args()
    package(Path(a.trained), Path(a.dest), use_prior=not a.no_prior)
