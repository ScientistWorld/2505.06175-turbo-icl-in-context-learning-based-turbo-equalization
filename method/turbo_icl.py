from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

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
from method.model import ICLEqualizer, parameter_count  # noqa: E402


def complex_to_features(arr: np.ndarray) -> np.ndarray:
    return np.concatenate([arr.real, arr.imag], axis=0).astype(np.float32)


def answer_token(symbol_vec: np.ndarray, cfg: SimConfig) -> np.ndarray:
    pad = np.zeros(cfg.nt * cfg.modulation, dtype=np.float32)
    return np.concatenate([symbol_vec.real, symbol_vec.imag, pad]).astype(np.float32)


def query_token(received_vec: np.ndarray, prior: np.ndarray, cfg: SimConfig) -> np.ndarray:
    return np.concatenate([received_vec.real, received_vec.imag, prior.reshape(-1)]).astype(np.float32)


def sample_training_batch(
    cfg: SimConfig,
    batch: int,
    train_pairs: int,
    rng: np.random.Generator,
    train_snr_db: float | None = None,
    train_quant_bits: int | None = None,
    train_snr_min_db: float = 0.0,
    train_snr_max_db: float = 12.0,
    train_quant_min_bits: int = 2,
    train_quant_max_bits: int = 6,
):
    const, _ = constellation(cfg.modulation)
    tokens = np.zeros((batch, 2 * train_pairs, 2 * cfg.nr + cfg.nt * cfg.modulation), dtype=np.float32)
    token_types = np.zeros((batch, 2 * train_pairs), dtype=np.int64)
    labels = np.zeros((batch, train_pairs, cfg.nt), dtype=np.int64)
    for b in range(batch):
        h = (rng.normal(size=(cfg.nr, cfg.nt)) + 1j * rng.normal(size=(cfg.nr, cfg.nt))) / np.sqrt(2.0)
        snr_db = rng.uniform(train_snr_min_db, train_snr_max_db) if train_snr_db is None else train_snr_db
        sigma2 = 10.0 ** (-snr_db / 10.0)
        noise_scale = np.sqrt(sigma2 / 2.0)
        if train_quant_min_bits > train_quant_max_bits:
            raise ValueError("train_quant_min_bits must be <= train_quant_max_bits")
        qbits = (
            int(rng.integers(train_quant_min_bits, train_quant_max_bits + 1))
            if train_quant_bits is None
            else train_quant_bits
        )
        for j in range(train_pairs):
            prior = rng.dirichlet(np.ones(cfg.modulation), size=cfg.nt)
            idx = np.array([rng.choice(cfg.modulation, p=prior[n]) for n in range(cfg.nt)])
            x = const[idx]
            y = h @ x + noise_scale * (rng.normal(size=cfg.nr) + 1j * rng.normal(size=cfg.nr))
            from data.comm import quantize_complex

            y = quantize_complex(y, qbits, cfg.clip_min, cfg.clip_max)
            tokens[b, 2 * j] = query_token(y, prior, cfg)
            tokens[b, 2 * j + 1] = answer_token(x, cfg)
            token_types[b, 2 * j] = 0
            token_types[b, 2 * j + 1] = 1
            labels[b, j] = idx
    return torch.from_numpy(tokens), torch.from_numpy(token_types), torch.from_numpy(labels)


def train(args: argparse.Namespace) -> None:
    cfg = SimConfig(nt=args.nt, nr=args.nr, modulation=args.modulation, pilot_len=args.pilot_len)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    max_len = max(args.max_len, 2 * args.train_pairs, 2 * args.pilot_len + 1)
    model = ICLEqualizer(cfg.nt, cfg.nr, cfg.modulation, args.dim, args.layers, args.heads, max_len=max_len).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1))
    weights = torch.log1p(0.5 * torch.arange(1, args.train_pairs + 1, device=device, dtype=torch.float32))
    weights = weights / weights.sum()
    for step in range(1, args.steps + 1):
        tokens, token_types, labels = sample_training_batch(
            cfg,
            args.batch_size,
            args.train_pairs,
            rng,
            train_snr_db=args.train_snr_db,
            train_quant_bits=args.train_quant_bits,
            train_snr_min_db=args.train_snr_min_db,
            train_snr_max_db=args.train_snr_max_db,
            train_quant_min_bits=args.train_quant_min_bits,
            train_quant_max_bits=args.train_quant_max_bits,
        )
        tokens = tokens.to(device)
        token_types = token_types.to(device)
        labels = labels.to(device)
        logits = model(tokens, token_types)[:, 0::2]
        loss = 0.0
        for n in range(cfg.nt):
            ce = F.cross_entropy(logits[:, :, n, :].reshape(-1, cfg.modulation), labels[:, :, n].reshape(-1), reduction="none")
            loss = loss + (ce.reshape(args.batch_size, args.train_pairs) * weights).sum(dim=1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % max(args.log_every, 1) == 0:
            print(json.dumps({"step": step, "loss": float(loss.detach().cpu()), "params": parameter_count(model)}), flush=True)
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "param_count": parameter_count(model)}, args.checkpoint)


@torch.no_grad()
def icl_symbol_pmfs(model: ICLEqualizer, frame: dict, priors: np.ndarray, cfg: SimConfig, device: torch.device) -> np.ndarray:
    seq_prefix = []
    type_prefix = []
    uniform = np.full((cfg.nt, cfg.modulation), 1.0 / cfg.modulation, dtype=np.float32)
    for j in range(cfg.pilot_len):
        seq_prefix.append(query_token(frame["z"][:, j], uniform, cfg))
        type_prefix.append(0)
        seq_prefix.append(answer_token(frame["pilots"][:, j], cfg))
        type_prefix.append(1)
    pmfs = np.zeros((cfg.nt, cfg.data_symbols, cfg.modulation), dtype=np.float64)
    model.eval()
    for i in range(cfg.data_symbols):
        toks = np.asarray(seq_prefix + [query_token(frame["y"][:, i], priors[:, i], cfg)], dtype=np.float32)
        token_types = np.asarray(type_prefix + [0], dtype=np.int64)
        inp = torch.from_numpy(toks[None]).to(device)
        typ = torch.from_numpy(token_types[None]).to(device)
        logits = model(inp, typ)[0, -1]
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        pmfs[:, i] = probs
    return pmfs


def evaluate_method(args: argparse.Namespace) -> None:
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt["args"]
    cfg = SimConfig(
        nt=train_args["nt"],
        nr=train_args["nr"],
        modulation=train_args["modulation"],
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
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    max_len = int(train_args.get("max_len", max(2 * train_args["train_pairs"], 2 * cfg.pilot_len + 1)))
    model = ICLEqualizer(
        cfg.nt,
        cfg.nr,
        cfg.modulation,
        train_args["dim"],
        train_args["layers"],
        train_args["heads"],
        max_len=max_len,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    rng = np.random.default_rng(args.seed)
    decoded = np.zeros((cfg.turbo_iters, cfg.frames, cfg.nt, cfg.info_bits), dtype=np.int64)
    truth = np.zeros((cfg.frames, cfg.nt, cfg.info_bits), dtype=np.int64)
    for f in range(cfg.frames):
        frame = generate_frame(cfg, rng)
        truth[f] = frame["info"]
        prior_llr = np.zeros((cfg.nt, cfg.coded_bits), dtype=np.float64)
        for it in range(cfg.turbo_iters):
            priors = llr_to_symbol_priors(prior_llr, cfg.modulation)
            pmf = icl_symbol_pmfs(model, frame, priors, cfg, device)
            post_llr = pmf_to_llr(pmf, cfg.modulation)
            ext_llr = np.clip(post_llr - prior_llr, -12, 12)
            deint = deinterleave(ext_llr, frame["perms"])
            info_hat, dec_ext = decode_code(deint, cfg)
            decoded[it, f] = info_hat
            feedback = np.clip(args.decoder_damping * dec_ext, -args.decoder_clip, args.decoder_clip)
            prior_llr = interleave(feedback, frame["perms"])
        if (f + 1) % 10 == 0:
            print(f"evaluated {f + 1}/{cfg.frames} frames", flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.output,
        method="icl_t",
        decoded=decoded,
        truth=truth,
        param_count=np.array([ckpt.get("param_count", parameter_count(model))]),
        seed=np.array([cfg.seed]),
        nt=np.array([cfg.nt]),
        info_bits=np.array([cfg.info_bits]),
        quant_bits=np.array([cfg.quant_bits]),
        snr_db=np.array([cfg.snr_db]),
        code=np.array([cfg.code]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--checkpoint", default="checkpoints/icl_t.pt")
    tr.add_argument("--steps", type=int, default=1200)
    tr.add_argument("--batch-size", type=int, default=96)
    tr.add_argument("--train-pairs", type=int, default=20)
    tr.add_argument("--nt", type=int, default=2)
    tr.add_argument("--nr", type=int, default=2)
    tr.add_argument("--modulation", type=int, default=4)
    tr.add_argument("--pilot-len", type=int, default=16)
    tr.add_argument("--dim", type=int, default=96)
    tr.add_argument("--layers", type=int, default=2)
    tr.add_argument("--heads", type=int, default=4)
    tr.add_argument("--max-len", type=int, default=128)
    tr.add_argument("--train-snr-db", type=float, default=None)
    tr.add_argument("--train-quant-bits", type=int, default=None)
    tr.add_argument("--train-snr-min-db", type=float, default=0.0)
    tr.add_argument("--train-snr-max-db", type=float, default=12.0)
    tr.add_argument("--train-quant-min-bits", type=int, default=2)
    tr.add_argument("--train-quant-max-bits", type=int, default=6)
    tr.add_argument("--lr", type=float, default=3e-4)
    tr.add_argument("--seed", type=int, default=7)
    tr.add_argument("--log-every", type=int, default=100)
    tr.add_argument("--cpu", action="store_true")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--checkpoint", default="checkpoints/icl_t.pt")
    ev.add_argument("--output", default="checkpoints/icl_t_outputs.npz")
    ev.add_argument("--frames", type=int, default=128)
    ev.add_argument("--code", choices=["repetition", "ldpc"], default="repetition")
    ev.add_argument("--info-bits", type=int, default=64)
    ev.add_argument("--repetition", type=int, default=3)
    ev.add_argument("--ldpc-parity-bits", type=int, default=64)
    ev.add_argument("--ldpc-col-weight", type=int, default=3)
    ev.add_argument("--ldpc-bp-iters", type=int, default=20)
    ev.add_argument("--pilot-len", type=int, default=16)
    ev.add_argument("--snr-db", type=float, default=5.0)
    ev.add_argument("--quant-bits", type=int, default=4)
    ev.add_argument("--turbo-iters", type=int, default=5)
    ev.add_argument("--decoder-damping", type=float, default=0.5)
    ev.add_argument("--decoder-clip", type=float, default=4.0)
    ev.add_argument("--seed", type=int, default=1234)
    ev.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        evaluate_method(args)


if __name__ == "__main__":
    main()
