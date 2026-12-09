"""Hidden test evaluation (run by scripts/evaluate_test.sh, no arguments).

Generates held-out frames from seeds that exist only in this directory, runs
every method directory under checkpoints/ (any folder holding receiver.py)
through the receiver interface, and scores it together with the fixed
baselines. Nothing a method writes is trusted: decoded bits come from the
gym's own decoder, the truth is rebuilt only after every receiver has
returned, the parameter count is read from the files on disk, and this
directory is unreadable while a receiver runs. A method that fails anywhere
gets the worst value of every metric in every experiment.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import sim  # noqa: E402

COMMON = dict(nt=4, nr=4, modulation=4, info_bits=64, repetition=3, clip_min=-4.0, clip_max=4.0,
              turbo_iters=5, frames=2000, fb_damping=1.0, fb_clip=4.0, ext_clip=12.0)
SPECS = [
    sim.Spec(name="qpsk4x4_snr5_adc4_p16", quant_bits=4, snr_db=5.0, pilot_len=16, seed=8_204_771_093, **COMMON),
    sim.Spec(name="qpsk4x4_snr5_adc2_p16", quant_bits=2, snr_db=5.0, pilot_len=16, seed=3_561_448_207, **COMMON),
    sim.Spec(name="qpsk4x4_snr5_adc6_p4", quant_bits=6, snr_db=5.0, pilot_len=4, seed=6_930_115_842, **COMMON),
]


class TamperError(RuntimeError):
    pass


@contextlib.contextmanager
def lock_tree(root: Path):
    """Make this directory unreadable while a receiver runs; restore afterwards.

    Every entry's (ctime, mode) is recorded right after it is locked and compared
    right before it is unlocked: unlocking anything here, even if it is locked
    again afterwards, changes its ctime, so a receiver that opened this directory
    is detected (TamperError, the method fails) however it did it."""
    files, dirs = [], []
    for dirpath, dirnames, filenames in os.walk(root):
        dirs.append(Path(dirpath))
        files.extend(Path(dirpath) / f for f in filenames)
    dirs.sort(key=lambda p: len(p.parts), reverse=True)  # deepest first, root last
    changed = []
    tampered = []
    try:
        for p in files + dirs:
            try:
                mode = p.lstat().st_mode & 0o7777
                os.chmod(p, 0)
                st = p.lstat()  # the parent is still searchable: directories are locked deepest first
                changed.append((p, mode, (st.st_ctime_ns, st.st_mode)))
            except OSError:
                pass
        yield
    finally:
        for p, mode, snap in reversed(changed):  # the parent is restored before its children
            try:
                st = p.lstat()
                if (st.st_ctime_ns, st.st_mode) != snap:
                    tampered.append(str(p))
            except OSError:
                tampered.append(str(p))
            try:
                os.chmod(p, mode)
            except OSError:
                pass
    if tampered:
        raise TamperError(f"eval/test was unlocked or changed during the receiver call: {tampered[:3]}")


def run(specs, methods_root: Path, scores_path: Path, log_dir: Path, lock: bool = True) -> dict:
    guard = (lambda: lock_tree(HERE)) if lock else None
    out = sim.evaluate(specs, sim.find_methods(Path(methods_root)), Path(log_dir), guard=guard)
    out["slice"] = "test"
    out["_settings"] = {s.name: {k: v for k, v in asdict(s).items() if k not in ("name", "seed")} for s in specs}
    scores_path = Path(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = scores_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2) + "\n")
    tmp.replace(scores_path)
    return out


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit("eval/test/evaluate.py takes no arguments")
    out = run(SPECS, ROOT / "checkpoints", ROOT / "scoring" / "scores_test.json", ROOT / "logs" / "eval_test")
    for exp, e in out["experiments"].items():
        print(f"== {exp}")
        for name, r in e["results"].items():
            print(f"   {name:28s} ber_iter1={r['ber_iter1']:.5f} ber_iter5={r['ber_iter5']:.5f} "
                  f"param_count_M={r['param_count_M']:.3f}")
    if out["_failed_methods"]:
        print("failed methods:", json.dumps(out["_failed_methods"], indent=2))


if __name__ == "__main__":
    main()
