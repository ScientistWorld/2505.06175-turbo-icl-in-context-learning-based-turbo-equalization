from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def score_file(path: Path, experiment: str) -> dict:
    arr = np.load(path, allow_pickle=False)
    decoded = arr["decoded"]
    method = str(arr["method"])
    if decoded.ndim != 4:
        raise ValueError(f"{path} decoded must have shape [iters, frames, nt, info_bits]")
    if "truth" not in arr:
        raise ValueError(f"{path} has no embedded truth labels")
    truth = arr["truth"]
    if truth.shape != decoded.shape[1:]:
        raise ValueError(f"{path} truth shape {truth.shape} does not match decoded shape {decoded.shape[1:]}")
    truth_b = truth[None, ...]
    ber_by_iter = (decoded != truth_b).mean(axis=(1, 2, 3))
    first = float(ber_by_iter[0])
    final = float(ber_by_iter[-1])
    gain = float(first - final)
    params = int(arr["param_count"][0]) if "param_count" in arr else 0
    return {
        method: {
            "ber_iter1": first,
            "ber_iter5": final,
            "turbo_ber_reduction": gain,
            "param_count_M": params / 1_000_000.0,
        }
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", nargs="+", required=True)
    p.add_argument("--experiment", default="scaled_qpsk_quantized_mimo")
    p.add_argument("--scores", default="scoring/scores.json")
    p.add_argument("--merge", action="store_true", help="merge this experiment into an existing scores file")
    args = p.parse_args()
    results = {}
    for item in args.outputs:
        results.update(score_file(Path(item), args.experiment))
    scores_path = Path(args.scores)
    if args.merge and scores_path.exists():
        scores = json.loads(scores_path.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][args.experiment] = {"results": results}
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
