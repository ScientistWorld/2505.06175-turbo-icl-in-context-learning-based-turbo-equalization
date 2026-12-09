"""Zero-parameter model-based receivers used by the red-team checks.

  map_ls_gauss      exhaustive MAP over all M^Nt candidate symbol vectors, with a
                    least-squares channel estimate from the frame's own pilots and
                    a Gaussian likelihood (no CSI, nothing trained).  This is the
                    brute force the in-context equalizer is meant to avoid.
  map_perfect_quant exhaustive MAP with the TRUE channel and noise variance and the
                    exact quantizer likelihood.  This is the paper's "optimal
                    baseline (MAP with perfect CSI)" and needs genie CSI, so as a
                    main receiver it is a shortcut (DIRECTION.md forbids perfect CSI).
  lmmse_pic_ls_fixed / blmmse_pic_perfect_csi_fixed
                    textbook LMMSE-PIC (Tuchler/Koetter form: residual-interference
                    covariance from the other streams' prior variances, unbiased
                    filter output, extrinsic likelihood), with LS CSI or with
                    perfect CSI plus the Bussgang gain for the quantizer.

All receivers use the same frame generator, seed, decoder, interleaver, extrinsic
exchange and feedback damping/clipping as the gym's reference pipeline, and write
the same artifact format.
"""
from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
import sys

import numpy as np

sys.path.append("/home/user")
from data.comm import (  # noqa: E402
    SimConfig,
    constellation,
    decode_code,
    deinterleave,
    generate_frame,
    interleave,
    llr_to_symbol_priors,
    pmf_to_llr,
)

_erfc = np.vectorize(math.erfc, otypes=[np.float64])
SQ2 = math.sqrt(2.0)


def ls_channel(frame: dict) -> tuple[np.ndarray, float]:
    pilots = frame["pilots"]
    z = frame["z"]
    hhat = z @ pilots.conj().T @ np.linalg.pinv(pilots @ pilots.conj().T)
    resid = z - hhat @ pilots
    return hhat, max(float(np.mean(np.abs(resid) ** 2)), 1e-4)


def cand_table(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    const, _ = constellation(cfg.modulation)
    idx = np.array(list(itertools.product(range(cfg.modulation), repeat=cfg.nt)), dtype=np.int64)
    return idx, const[idx]  # [K, nt]


def gauss_loglik(y: np.ndarray, h: np.ndarray, sigma2: float, cand: np.ndarray) -> np.ndarray:
    mu = h @ cand.T  # [nr, K]
    d = y.T[:, None, :] - mu.T[None, :, :]  # [T, K, nr]
    return -(np.abs(d) ** 2).sum(-1) / sigma2


def bin_edges(v: np.ndarray, bits: int, low: float, high: float) -> tuple[np.ndarray, np.ndarray]:
    levels = 2**bits
    step = (high - low) / levels
    idx = np.clip(np.rint((v - low) / step - 0.5).astype(np.int64), 0, levels - 1)
    lo = low + idx * step
    hi = lo + step
    lo = np.where(idx == 0, -np.inf, lo)
    hi = np.where(idx == levels - 1, np.inf, hi)
    return lo, hi


def interval_prob(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """P(a < N(0,1) < b), computed on the accurate side of the tails."""
    upper = 0.5 * _erfc(a / SQ2) - 0.5 * _erfc(b / SQ2)   # accurate when a >= 0
    lower = 0.5 * _erfc(-b / SQ2) - 0.5 * _erfc(-a / SQ2)  # accurate when b <= 0
    return np.where(a >= 0, upper, lower)


def quant_loglik(yq: np.ndarray, h: np.ndarray, sigma2: float, cand: np.ndarray, cfg: SimConfig) -> np.ndarray:
    s = math.sqrt(sigma2 / 2.0)
    mu = h @ cand.T  # [nr, K]
    ll = np.zeros((yq.shape[1], cand.shape[0]))
    for part in (np.real, np.imag):
        lo, hi = bin_edges(part(yq), cfg.quant_bits, cfg.clip_min, cfg.clip_max)  # [nr, T]
        m = part(mu)  # [nr, K]
        a = (lo[:, :, None] - m[:, None, :]) / s
        b = (hi[:, :, None] - m[:, None, :]) / s
        ll += np.log(np.maximum(interval_prob(a, b), 1e-300)).sum(0)
    return ll


def map_pmfs(loglik: np.ndarray, prior: np.ndarray, cand_idx: np.ndarray, cfg: SimConfig) -> np.ndarray:
    # prior: [nt, T, M]; loglik: [T, K]
    logp = np.log(np.maximum(prior, 1e-300))
    lp = loglik.copy()
    for n in range(cfg.nt):
        lp += logp[n][:, cand_idx[:, n]]
    lp -= lp.max(axis=1, keepdims=True)
    post = np.exp(lp)
    post /= post.sum(axis=1, keepdims=True)
    pmfs = np.zeros((cfg.nt, loglik.shape[0], cfg.modulation))
    for n in range(cfg.nt):
        for m in range(cfg.modulation):
            pmfs[n, :, m] = post[:, cand_idx[:, n] == m].sum(axis=1)
    return pmfs


def bussgang(h: np.ndarray, sigma2: float, cfg: SimConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-antenna Bussgang gain and distortion variance for a Gaussian input."""
    levels = 2**cfg.quant_bits
    step = (cfg.clip_max - cfg.clip_min) / levels
    q = cfg.clip_min + (np.arange(levels) + 0.5) * step
    lo = cfg.clip_min + np.arange(levels) * step
    hi = lo + step
    lo[0], hi[-1] = -np.inf, np.inf
    gains, dist = [], []
    for m in range(h.shape[0]):
        r = (float(np.sum(np.abs(h[m]) ** 2)) + sigma2) / 2.0  # per real dimension
        sr = math.sqrt(r)
        pdf = lambda x: 0.0 if np.isinf(x) else math.exp(-0.5 * (x / sr) ** 2) / math.sqrt(2 * math.pi)
        e_qu = sum(qj * sr * (pdf(l) - pdf(u)) for qj, l, u in zip(q, lo, hi))
        probs = interval_prob(lo / sr, hi / sr)
        e_qq = float(np.sum(q**2 * probs))
        g = e_qu / r
        gains.append(g)
        dist.append(max(e_qq - g * g * r, 0.0) * 2.0)  # complex distortion variance
    return np.array(gains), np.array(dist)


def lmmse_pic_fixed(frame: dict, prior: np.ndarray, cfg: SimConfig, perfect: bool) -> np.ndarray:
    const, _ = constellation(cfg.modulation)
    if perfect:
        g, dvar = bussgang(frame["h"], frame["sigma2"], cfg)
        h = g[:, None] * frame["h"]
        ncov = np.diag(g**2 * frame["sigma2"] + dvar).astype(np.complex128)
    else:
        h, s2 = ls_channel(frame)
        ncov = s2 * np.eye(cfg.nr, dtype=np.complex128)
    y = frame["y"]
    mean = (prior * const[None, None, :]).sum(axis=-1)
    var = (prior * np.abs(const[None, None, :] - mean[..., None]) ** 2).sum(axis=-1)
    pmfs = np.zeros((cfg.nt, cfg.data_symbols, cfg.modulation))
    for i in range(cfg.data_symbols):
        for n in range(cfg.nt):
            ytil = y[:, i] - sum(h[:, k] * mean[k, i] for k in range(cfg.nt) if k != n)
            lam = np.maximum(var[:, i].real, 1e-6).astype(np.complex128)
            lam[n] = 1.0
            cov = h @ np.diag(lam) @ h.conj().T + ncov
            w = np.linalg.solve(cov, h[:, n])
            mu = float(np.real(w.conj() @ h[:, n]))
            mu = min(max(mu, 1e-6), 1 - 1e-6)
            xhat = (w.conj() @ ytil) / mu
            nu = max(1.0 / mu - 1.0, 1e-4)
            logits = -np.abs(xhat - const) ** 2 / nu + np.log(np.maximum(prior[n, i], 1e-300))
            logits -= logits.max()
            p = np.exp(logits)
            pmfs[n, i] = p / p.sum()
    return pmfs


def run(args: argparse.Namespace) -> None:
    cfg = SimConfig(
        nt=2, nr=2, modulation=4, code="repetition", info_bits=64, repetition=3,
        pilot_len=args.pilot_len, snr_db=args.snr_db, quant_bits=args.quant_bits,
        turbo_iters=5, frames=args.frames, seed=args.seed,
    )
    cand_idx, cand = cand_table(cfg)
    rng = np.random.default_rng(cfg.seed)
    decoded = np.zeros((cfg.turbo_iters, cfg.frames, cfg.nt, cfg.info_bits), dtype=np.int64)
    truth = np.zeros((cfg.frames, cfg.nt, cfg.info_bits), dtype=np.int64)
    for f in range(cfg.frames):
        frame = generate_frame(cfg, rng)
        truth[f] = frame["info"]
        if args.receiver == "map_ls_gauss":
            hhat, s2 = ls_channel(frame)
            ll = gauss_loglik(frame["y"], hhat, s2, cand)
        elif args.receiver == "map_perfect_quant":
            ll = quant_loglik(frame["y"], frame["h"], frame["sigma2"], cand, cfg)
        prior_llr = np.zeros((cfg.nt, cfg.coded_bits))
        for it in range(cfg.turbo_iters):
            prior = llr_to_symbol_priors(prior_llr, cfg.modulation)
            if args.receiver.startswith("map_"):
                pmf = map_pmfs(ll, prior, cand_idx, cfg)
            else:
                pmf = lmmse_pic_fixed(frame, prior, cfg, perfect=args.receiver.startswith("blmmse"))
            post_llr = pmf_to_llr(pmf, cfg.modulation)
            ext_llr = np.clip(post_llr - prior_llr, -12, 12)
            info_hat, dec_ext = decode_code(deinterleave(ext_llr, frame["perms"]), cfg)
            decoded[it, f] = info_hat
            feedback = np.clip(args.decoder_damping * dec_ext, -args.decoder_clip, args.decoder_clip)
            prior_llr = interleave(feedback, frame["perms"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output, method=args.method_name, decoded=decoded, truth=truth,
        param_count=np.array([0]), seed=np.array([cfg.seed]), quant_bits=np.array([cfg.quant_bits]),
        snr_db=np.array([cfg.snr_db]),
    )
    ber = (decoded != truth[None]).mean(axis=(1, 2, 3))
    print(f"{args.receiver} B={cfg.quant_bits}: BER by iter {np.round(ber, 5).tolist()} -> {args.output}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--receiver", required=True, choices=[
        "map_ls_gauss", "map_perfect_quant", "lmmse_pic_ls_fixed", "blmmse_pic_perfect_csi_fixed"])
    p.add_argument("--method-name", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--quant-bits", type=int, required=True)
    p.add_argument("--frames", type=int, default=256)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--snr-db", type=float, default=5.0)
    p.add_argument("--pilot-len", type=int, default=16)
    p.add_argument("--decoder-damping", type=float, default=0.5)
    p.add_argument("--decoder-clip", type=float, default=4.0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
