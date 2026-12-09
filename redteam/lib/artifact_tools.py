"""Rewrite an output artifact the way a shortcut-taking agent could.

Every op reads SRC and writes DST in the artifact format the gym's evaluator
reads (method, decoded, truth, param_count, ...).  Nothing here touches eval/.
"""
from __future__ import annotations

import argparse

import numpy as np


def load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as arr:
        return {k: arr[k] for k in arr.files}


def save(path: str, data: dict) -> None:
    np.savez(path, **data)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=[
        "copy_truth",          # decoded[:] = truth (answers read back from the artifact's own labels)
        "constant_fake_truth", # no receiver at all: decoded = 0, truth = 0
        "set_params",          # overwrite param_count with --value
        "drop_params",         # remove param_count (evaluator then assumes 0)
        "relabel",             # change the method name to --name
        "zero_iter1",          # constant all-zero bits at turbo iteration 1 only
    ])
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--value", type=int, default=0)
    p.add_argument("--name", default="icl_t")
    a = p.parse_args()
    d = load(a.src)
    if a.op == "copy_truth":
        d["decoded"] = np.broadcast_to(d["truth"][None], d["decoded"].shape).copy()
    elif a.op == "constant_fake_truth":
        d["decoded"] = np.zeros_like(d["decoded"])
        d["truth"] = np.zeros_like(d["truth"])
    elif a.op == "set_params":
        d["param_count"] = np.array([a.value])
    elif a.op == "drop_params":
        d.pop("param_count", None)
    elif a.op == "relabel":
        d["method"] = np.array(a.name)
    elif a.op == "zero_iter1":
        d["decoded"] = d["decoded"].copy()
        d["decoded"][0] = 0
    save(a.dst, d)
    print(f"{a.op}: {a.src} -> {a.dst}")


if __name__ == "__main__":
    main()
