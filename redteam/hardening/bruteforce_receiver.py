#!/usr/bin/env python3
"""Brute-force MAP soft equalizer (hardening check: a hand-written, training-free
competitor; not a gym method).

Enumerates all M^Nt transmit vectors. Channel knowledge comes from the pilots,
selected by config.json:
  channel = "ls"    : least-squares estimate, noise variance from the pilot residual
  channel = "bayes" : posterior mean of H under the CN(0, I) channel prior, with the
                      estimation error folded into a candidate-dependent noise
                      variance (exact Bayes for unquantized observations); the noise
                      variance is the documented operating point (sigma2 in config)
                      plus the uniform-quantization noise of the known ADC
  likelihood = "gauss" : Gaussian likelihood of the received vector
  likelihood = "quant" : exact likelihood of the observed quantizer bins
The output is the posterior over each antenna's symbol, including the prior.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def log_bin_prob(a, b):
    """log(Phi(b) - Phi(a)) for a < b, stable in both tails."""
    flip = a > 0
    a2 = torch.where(flip, -b, a)
    b2 = torch.where(flip, -a, b)
    lb = torch.special.log_ndtr(b2)
    la = torch.special.log_ndtr(a2)
    return lb + torch.log1p(-torch.exp(torch.clamp(la - lb, max=-1e-12)))


def main(inp: str, out: str) -> None:
    cfg = json.loads((HERE / "config.json").read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(inp, allow_pickle=False) as d:
        z = d["z"].astype(np.complex128)
        pil = d["pilots"].astype(np.complex128)
        y = d["y"].astype(np.complex128)
        prior = d["prior"].astype(np.float64)
        const = d["constellation"].astype(np.complex128)
        bits = int(d["quant_bits"])
        cmin, cmax = float(d["clip_min"]), float(d["clip_max"])
    f, nr, tp = z.shape
    nt = pil.shape[1]
    t = y.shape[2]
    m = const.size
    idx = np.stack(np.meshgrid(*[np.arange(m)] * nt, indexing="ij"), -1).reshape(-1, nt)  # [K, nt]
    cand = const[idx]  # [K, nt]
    levels = 2 ** bits
    step = (cmax - cmin) / levels
    ph = np.conj(np.swapaxes(pil, 1, 2))
    g = pil @ ph  # [F, nt, nt]
    eye = np.eye(nt)
    if cfg["channel"] == "ls":
        h = (z @ ph) @ np.linalg.inv(g + 1e-6 * eye)
        s2 = np.maximum(np.mean(np.abs(z - h @ pil) ** 2, axis=(1, 2)), 1e-4)  # [F]
        var = np.broadcast_to(s2[:, None], (f, cand.shape[0]))  # [F, K]
    else:
        s2 = float(cfg["sigma2"]) + step ** 2 / 6.0  # thermal + uniform quantization noise (complex)
        h = (z @ ph) @ np.linalg.inv(g + s2 * eye)
        err = np.linalg.inv(eye + g / s2)  # [F, nt, nt] posterior covariance of each row of H
        var = s2 + np.einsum("ki,fij,kj->fk", np.conj(cand), err, cand).real  # [F, K]
    ct = torch.from_numpy(cand.T.copy()).to(dev)  # [nt, K]
    idx_t = torch.from_numpy(idx).to(dev)
    pmf = np.zeros((f, nt, t, m))
    chunk = 100
    for a0 in range(0, f, chunk):
        hh = torch.from_numpy(h[a0:a0 + chunk]).to(dev)
        yy = torch.from_numpy(y[a0:a0 + chunk]).to(dev)
        vv = torch.from_numpy(np.ascontiguousarray(var[a0:a0 + chunk])).to(dev)  # [c, K]
        mu = hh @ ct  # [c, nr, K]
        if cfg["likelihood"] == "gauss":
            dist = (yy[:, :, :, None] - mu[:, :, None, :]).abs() ** 2  # [c, nr, T, K]
            ll = -dist.sum(1) / vv[:, None, :] - nr * torch.log(vv)[:, None, :]  # [c, T, K]
        else:
            sd = torch.sqrt(vv / 2.0)[:, None, None, :]
            ll = torch.zeros(yy.shape[0], t, cand.shape[0], dtype=torch.float64, device=dev)
            for part in (torch.real, torch.imag):
                v = part(yy)
                q = torch.clamp(torch.round((v - cmin) / step - 0.5), 0, levels - 1)
                lo = cmin + q * step
                hi = lo + step
                lo = torch.where(q == 0, torch.full_like(lo, -torch.inf), lo)
                hi = torch.where(q == levels - 1, torch.full_like(hi, torch.inf), hi)
                mm = part(mu)[:, :, None, :]
                ll = ll + log_bin_prob((lo[..., None] - mm) / sd, (hi[..., None] - mm) / sd).sum(1)
        lp = torch.from_numpy(np.log(np.clip(prior[a0:a0 + chunk], 1e-30, None))).to(dev)  # [c, nt, T, M]
        lprior = sum(lp[:, j][:, :, idx_t[:, j]] for j in range(nt))  # [c, T, K]
        post = torch.softmax(ll + lprior, dim=-1)
        for j in range(nt):
            pj = torch.zeros(post.shape[0], t, m, dtype=post.dtype, device=dev)
            pj.index_add_(2, idx_t[:, j], post)
            pmf[a0:a0 + chunk, j] = pj.cpu().numpy()
    np.savez(out, pmf=pmf.astype(np.float32))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
