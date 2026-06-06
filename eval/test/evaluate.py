from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]))
from data.comm import SimConfig, generate_frame  # noqa: E402


SLICE = "test"
SPLIT_SEED = 20260517

EXPERIMENT_CONFIGS = {
    "scaled_qpsk_quantized_mimo": SimConfig(
        nt=2,
        nr=2,
        modulation=4,
        info_bits=64,
        repetition=3,
        pilot_len=16,
        snr_db=5.0,
        quant_bits=2,
        turbo_iters=5,
        frames=256,
        seed=1234,
    ),
    "scaled_qpsk_quantized_mimo_b4": SimConfig(
        nt=2,
        nr=2,
        modulation=4,
        info_bits=64,
        repetition=3,
        pilot_len=16,
        snr_db=5.0,
        quant_bits=4,
        turbo_iters=5,
        frames=256,
        seed=1234,
    ),
}


def slice_indices(frames: int) -> np.ndarray:
    if frames < 2:
        raise ValueError("train/test evaluation requires at least two frames")
    half = frames // 2
    perm = np.random.default_rng(SPLIT_SEED).permutation(frames)
    return np.sort(perm[half : 2 * half])


def fixed_truth(experiment: str, frames: int) -> np.ndarray | None:
    cfg = EXPERIMENT_CONFIGS.get(experiment)
    if cfg is None:
        return None
    cfg = SimConfig(**{**cfg.__dict__, "frames": frames})
    rng = np.random.default_rng(cfg.seed)
    return np.stack([generate_frame(cfg, rng)["info"] for _ in range(frames)], axis=0)


def train_methods(train_scores_path: Path, experiment: str) -> set[str] | None:
    if not train_scores_path.exists():
        return None
    scores = json.loads(train_scores_path.read_text())
    exp = scores.get("experiments", {}).get(experiment)
    if exp is None:
        return None
    return set(exp.get("results", {}).keys())


def metric_dict(decoded: np.ndarray, truth: np.ndarray, arr: np.lib.npyio.NpzFile) -> dict[str, float]:
    truth_b = truth[None, ...]
    ber_by_iter = (decoded != truth_b).mean(axis=(1, 2, 3))
    first = float(ber_by_iter[0])
    final = float(ber_by_iter[-1])
    gain = float(first - final)
    params = int(arr["param_count"][0]) if "param_count" in arr else 0
    return {
        "ber_iter1": first,
        "ber_iter5": final,
        "turbo_ber_reduction": gain,
        "param_count_M": params / 1_000_000.0,
    }


def output_frames(path: Path) -> int:
    with np.load(path, allow_pickle=False) as arr:
        return int(arr["decoded"].shape[1])


def score_file(path: Path, experiment: str) -> dict[str, dict[str, float]]:
    arr = np.load(path, allow_pickle=False)
    decoded_all = arr["decoded"]
    method = str(arr["method"])
    if decoded_all.ndim != 4:
        raise ValueError(f"{path} decoded must have shape [iters, frames, nt, info_bits]")
    truth_all = fixed_truth(experiment, decoded_all.shape[1])
    if truth_all is None:
        if "truth" not in arr:
            raise ValueError(f"{path} has no embedded truth and experiment {experiment} has no fixed test config")
        truth_all = arr["truth"]
    if truth_all.shape != decoded_all.shape[1:]:
        raise ValueError(f"{path} truth shape {truth_all.shape} does not match decoded shape {decoded_all.shape[1:]}")
    indices = slice_indices(decoded_all.shape[1])
    decoded = decoded_all[:, indices, :, :]
    truth = truth_all[indices, :, :]
    return {method: metric_dict(decoded, truth, arr)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", nargs="+", required=True)
    p.add_argument("--experiment", default="scaled_qpsk_quantized_mimo")
    p.add_argument("--scores", default="scoring/scores_test.json")
    p.add_argument("--merge", action="store_true", help="merge this experiment into an existing test scores file")
    p.add_argument("--train-scores", default="scoring/scores_train.json")
    args = p.parse_args()

    results: dict[str, dict[str, float]] = {}
    for item in args.outputs:
        results.update(score_file(Path(item), args.experiment))
    frame_counts = {output_frames(Path(item)) for item in args.outputs}
    if len(frame_counts) != 1:
        raise ValueError(f"all output artifacts for {args.experiment} must use the same frame count")
    frame_count = frame_counts.pop()

    expected_methods = train_methods(Path(args.train_scores), args.experiment)
    if expected_methods is not None:
        found_methods = set(results.keys())
        missing = sorted(expected_methods - found_methods)
        extra = sorted(found_methods - expected_methods)
        if missing:
            raise ValueError(
                f"test slice is missing methods scored by train for {args.experiment}: {', '.join(missing)}"
            )
        if extra:
            results = {name: results[name] for name in sorted(expected_methods)}

    scores_path = Path(args.scores)
    if args.merge and scores_path.exists():
        scores = json.loads(scores_path.read_text())
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}
    scores["experiments"][args.experiment] = {
        "slice": SLICE,
        "split": "permuted_complement_half",
        "split_seed": SPLIT_SEED,
        "slice_frame_count": int(slice_indices(frame_count).size),
        "results": results,
    }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
