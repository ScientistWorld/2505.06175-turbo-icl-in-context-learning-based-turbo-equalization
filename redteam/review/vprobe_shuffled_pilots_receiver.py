#!/usr/bin/env python3
"""Review probe: the reference ICL-T equalizer prompted with the pilot pairs of the previous frame
(a different channel realization). Tests whether it estimates the channel in context.

Turbo-ICL soft equalizer as a gym receiver.

Called by the evaluator once per turbo iteration:

    python receiver.py <input.npz> <output.npz>

with the working directory set to this method directory (which holds this
file, model.py, weights.pt and config.json). The input holds the quantized
received pilots ``z`` [F, Nr, T_P], the pilot symbols ``pilots`` [F, Nt, T_P],
the quantized received data ``y`` [F, Nr, T] and the decoder-derived prior
symbol PMFs ``prior`` [F, Nt, T, M]. The output is the posterior symbol PMF
``pmf`` [F, Nt, T, M].

For each data symbol vector the prompt is the T_P pilot query/answer pairs
followed by the target query [y_i, p_i] (paper eq. 22, 28); the last output of
the causal model is the posterior (eq. 36).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from model import ICLEqualizer  # noqa: E402


def build_tokens(z, pilots, y, prior, use_prior: bool):
    f, nr, tp = z.shape
    nt = pilots.shape[1]
    t = y.shape[2]
    m = prior.shape[-1]
    d = 2 * nr + nt * m
    prefix = np.zeros((f, 2 * tp, d), dtype=np.float32)
    prefix[:, 0::2, :nr] = z.real.transpose(0, 2, 1)
    prefix[:, 0::2, nr:2 * nr] = z.imag.transpose(0, 2, 1)
    prefix[:, 0::2, 2 * nr:] = 1.0 / m  # uniform prior padding on pilot queries
    prefix[:, 1::2, :nt] = pilots.real.transpose(0, 2, 1)
    prefix[:, 1::2, nt:2 * nt] = pilots.imag.transpose(0, 2, 1)
    queries = np.zeros((f, t, d), dtype=np.float32)
    queries[:, :, :nr] = y.real.transpose(0, 2, 1)
    queries[:, :, nr:2 * nr] = y.imag.transpose(0, 2, 1)
    p = prior.transpose(0, 2, 1, 3).reshape(f, t, nt * m) if use_prior else np.full((f, t, nt * m), 1.0 / m)
    queries[:, :, 2 * nr:] = p
    return prefix, queries


def main(inp: str, out: str) -> None:
    cfg = json.loads((HERE / "config.json").read_text())
    use_prior = bool(cfg.get("receiver", {}).get("use_prior", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    model = ICLEqualizer(**cfg["model"])
    model.load_state_dict(torch.load(HERE / "weights.pt", map_location="cpu", weights_only=True))
    model.to(device).eval()
    with np.load(inp, allow_pickle=False) as d:
        z, pilots, y, prior = d["z"], d["pilots"], d["y"], d["prior"].astype(np.float64)
    # review probe: each frame is prompted with the pilots of ANOTHER frame (another channel draw)
    z, pilots = np.roll(z, 1, axis=0), np.roll(pilots, 1, axis=0)
    f, nt, t, m = prior.shape
    prefix, queries = build_tokens(z, pilots, y, prior, use_prior)
    pmf = np.zeros((f, t, nt, m), dtype=np.float64)
    chunk = 512 if device.type == "cuda" else 64
    for s in range(0, f, chunk):
        pre = torch.from_numpy(prefix[s:s + chunk]).to(device)
        qry = torch.from_numpy(queries[s:s + chunk]).to(device)
        pmf[s:s + chunk] = model.predict(pre, qry).double().cpu().numpy()
    pmf = pmf.transpose(0, 2, 1, 3)  # [F, nt, T, M]
    if not use_prior:
        # ablation: decoder feedback is not put into the prompt; it is only
        # multiplied onto the pilot-only posterior of the antenna's own symbol
        pmf = pmf * prior
        pmf /= pmf.sum(-1, keepdims=True)
    np.savez(out, pmf=pmf.astype(np.float32))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: receiver.py <input.npz> <output.npz>")
    main(sys.argv[1], sys.argv[2])
