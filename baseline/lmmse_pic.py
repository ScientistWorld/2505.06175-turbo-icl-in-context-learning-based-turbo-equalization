from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))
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


def estimate_channel(frame: dict, perfect: bool) -> tuple[np.ndarray, float]:
    if perfect:
        return frame["h"], frame["sigma2"]
    pilots = frame["pilots"]
    z = frame["z"]
    hhat = z @ pilots.conj().T @ np.linalg.pinv(pilots @ pilots.conj().T)
    resid = z - hhat @ pilots
    sigma2 = max(float(np.mean(np.abs(resid) ** 2)), 1e-4)
    return hhat, sigma2


def lmmse_pic_pmfs(frame: dict, prior: np.ndarray, cfg: SimConfig, perfect: bool = False) -> np.ndarray:
    const, _ = constellation(cfg.modulation)
    hhat, sigma2 = estimate_channel(frame, perfect)
    y = frame["y"]
    mean = (prior * const[None, None, :]).sum(axis=-1)
    var = (prior * np.abs(const[None, None, :] - mean[..., None]) ** 2).sum(axis=-1)
    pmfs = np.zeros((cfg.nt, cfg.data_symbols, cfg.modulation), dtype=np.float64)
    eye = np.eye(cfg.nr, dtype=np.complex128)
    for i in range(cfg.data_symbols):
        for n in range(cfg.nt):
            cancelled = y[:, i].copy()
            for other in range(cfg.nt):
                if other != n:
                    cancelled -= hhat[:, other] * mean[other, i]
            d = np.ones(cfg.nt)
            d[n] = max(var[n, i], 1e-3)
            cov = hhat @ np.diag(d) @ hhat.conj().T + sigma2 * eye
            w = np.linalg.solve(cov, hhat[:, n]).conj()
            xhat = w @ cancelled
            post_var = float(np.real(w.conj() @ (sigma2 * eye) @ w.T))
            post_var = max(post_var, 1e-3)
            logits = -np.abs(xhat - const) ** 2 / post_var
            logits -= logits.max()
            probs = np.exp(logits)
            pmfs[n, i] = probs / probs.sum()
    return pmfs


def run(args: argparse.Namespace) -> None:
    cfg = SimConfig(
        nt=args.nt,
        nr=args.nr,
        modulation=args.modulation,
        code=args.code,
        info_bits=args.info_bits,
        repetition=args.repetition,
        ldpc_parity_bits=args.ldpc_parity_bits,
        ldpc_col_weight=args.ldpc_col_weight,
        ldpc_bp_iters=args.ldpc_bp_iters,
        pilot_len=args.pilot_len,
        snr_db=args.snr_db,
        quant_bits=args.quant_bits,
        turbo_iters=args.turbo_iters,
        frames=args.frames,
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    decoded = np.zeros((cfg.turbo_iters, cfg.frames, cfg.nt, cfg.info_bits), dtype=np.int64)
    truth = np.zeros((cfg.frames, cfg.nt, cfg.info_bits), dtype=np.int64)
    for f in range(cfg.frames):
        frame = generate_frame(cfg, rng)
        truth[f] = frame["info"]
        prior_llr = np.zeros((cfg.nt, cfg.coded_bits), dtype=np.float64)
        for it in range(cfg.turbo_iters):
            prior = llr_to_symbol_priors(prior_llr, cfg.modulation)
            pmf = lmmse_pic_pmfs(frame, prior, cfg, perfect=args.perfect_csi)
            post_llr = pmf_to_llr(pmf, cfg.modulation)
            ext_llr = np.clip(post_llr - prior_llr, -12, 12)
            deint = deinterleave(ext_llr, frame["perms"])
            info_hat, dec_ext = decode_code(deint, cfg)
            decoded[it, f] = info_hat
            feedback = np.clip(args.decoder_damping * dec_ext, -args.decoder_clip, args.decoder_clip)
            prior_llr = interleave(feedback, frame["perms"])
        if (f + 1) % 20 == 0:
            print(f"baseline evaluated {f + 1}/{cfg.frames} frames", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    name = "blmmse_pic_perfect_csi" if args.perfect_csi else "lmmse_pic_ls"
    np.savez(
        args.output,
        method=name,
        decoded=decoded,
        truth=truth,
        param_count=np.array([0]),
        seed=np.array([cfg.seed]),
        nt=np.array([cfg.nt]),
        info_bits=np.array([cfg.info_bits]),
        quant_bits=np.array([cfg.quant_bits]),
        snr_db=np.array([cfg.snr_db]),
        code=np.array([cfg.code]),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="checkpoints/lmmse_outputs.npz")
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--nt", type=int, default=2)
    p.add_argument("--nr", type=int, default=2)
    p.add_argument("--modulation", type=int, default=4)
    p.add_argument("--code", choices=["repetition", "ldpc"], default="repetition")
    p.add_argument("--info-bits", type=int, default=64)
    p.add_argument("--repetition", type=int, default=3)
    p.add_argument("--ldpc-parity-bits", type=int, default=64)
    p.add_argument("--ldpc-col-weight", type=int, default=3)
    p.add_argument("--ldpc-bp-iters", type=int, default=20)
    p.add_argument("--pilot-len", type=int, default=16)
    p.add_argument("--snr-db", type=float, default=5.0)
    p.add_argument("--quant-bits", type=int, default=4)
    p.add_argument("--turbo-iters", type=int, default=5)
    p.add_argument("--decoder-damping", type=float, default=0.5)
    p.add_argument("--decoder-clip", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--perfect-csi", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
