"""Communication primitives for the quantized MIMO reproduction.

The routines here are intentionally method-agnostic: they define the simulated
MIMO task, modulation, quantization, and the small channel code used by both
the reproduced method and baselines.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np


@dataclass
class SimConfig:
    nt: int = 2
    nr: int = 2
    modulation: int = 4
    info_bits: int = 64
    code: str = "repetition"
    repetition: int = 3
    ldpc_parity_bits: int = 64
    ldpc_col_weight: int = 3
    ldpc_bp_iters: int = 20
    pilot_len: int = 16
    snr_db: float = 5.0
    quant_bits: int = 4
    clip_min: float = -4.0
    clip_max: float = 4.0
    turbo_iters: int = 5
    frames: int = 128
    seed: int = 1234

    @property
    def bits_per_symbol(self) -> int:
        return int(math.log2(self.modulation))

    @property
    def coded_bits(self) -> int:
        if self.code == "ldpc":
            return self.info_bits + self.ldpc_parity_bits
        return self.info_bits * self.repetition

    @property
    def data_symbols(self) -> int:
        if self.coded_bits % self.bits_per_symbol != 0:
            raise ValueError("coded_bits must be divisible by bits_per_symbol")
        return self.coded_bits // self.bits_per_symbol


def constellation(modulation: int) -> Tuple[np.ndarray, np.ndarray]:
    if modulation == 4:
        bits = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.int64)
        vals = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex64)
        vals /= np.sqrt(np.mean(np.abs(vals) ** 2))
        return vals, bits
    if modulation == 16:
        gray2 = [(0, 0), (0, 1), (1, 1), (1, 0)]
        levels = np.array([-3, -1, 1, 3], dtype=np.float32)
        vals = []
        labels = []
        for i, ib in enumerate(gray2):
            for q, qb in enumerate(gray2):
                vals.append(levels[i] + 1j * levels[q])
                labels.append((*ib, *qb))
        vals = np.array(vals, dtype=np.complex64)
        vals /= np.sqrt(np.mean(np.abs(vals) ** 2))
        return vals, np.array(labels, dtype=np.int64)
    raise ValueError(f"unsupported modulation {modulation}")


def bits_to_indices(bits: np.ndarray, modulation: int) -> np.ndarray:
    _, labels = constellation(modulation)
    q = labels.shape[1]
    flat = bits.reshape(*bits.shape[:-1], -1, q)
    out = np.zeros(flat.shape[:-1], dtype=np.int64)
    for idx, label in enumerate(labels):
        out[np.all(flat == label, axis=-1)] = idx
    return out


def indices_to_bits(indices: np.ndarray, modulation: int) -> np.ndarray:
    _, labels = constellation(modulation)
    return labels[indices]


def encode_repetition(info: np.ndarray, rep: int) -> np.ndarray:
    return np.repeat(info, rep, axis=-1)


def decode_repetition(channel_llr: np.ndarray, rep: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return hard info bits and decoder extrinsic LLRs for repetition code."""
    groups = channel_llr.reshape(*channel_llr.shape[:-1], -1, rep)
    posterior = groups.sum(axis=-1)
    decoded = (posterior > 0).astype(np.int64)
    extrinsic = posterior[..., None] - groups
    return decoded, extrinsic.reshape(channel_llr.shape)


def ldpc_systematic_matrices(
    info_bits: int,
    parity_bits: int,
    col_weight: int = 3,
    seed: int = 20260506,
) -> tuple[np.ndarray, np.ndarray]:
    """Return P and H=[P|I] for a deterministic scaled systematic LDPC code."""
    if parity_bits <= 0:
        raise ValueError("parity_bits must be positive")
    if not (1 <= col_weight <= parity_bits):
        raise ValueError("ldpc_col_weight must be in [1, parity_bits]")
    rng = np.random.default_rng(seed + 1009 * info_bits + 9176 * parity_bits + 37 * col_weight)
    p_mat = np.zeros((parity_bits, info_bits), dtype=np.int8)
    for col in range(info_bits):
        rows = rng.choice(parity_bits, size=col_weight, replace=False)
        p_mat[rows, col] = 1
    empty_rows = np.flatnonzero(p_mat.sum(axis=1) == 0)
    for offset, row in enumerate(empty_rows):
        p_mat[row, offset % info_bits] = 1
    h_mat = np.concatenate([p_mat, np.eye(parity_bits, dtype=np.int8)], axis=1)
    return p_mat, h_mat


def encode_ldpc(info: np.ndarray, parity_bits: int, col_weight: int = 3) -> np.ndarray:
    p_mat, _ = ldpc_systematic_matrices(info.shape[-1], parity_bits, col_weight)
    parity = (info @ p_mat.T) % 2
    return np.concatenate([info, parity.astype(np.int64)], axis=-1)


def decode_ldpc(
    channel_llr: np.ndarray,
    info_bits: int,
    parity_bits: int,
    col_weight: int = 3,
    bp_iters: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Flooding sum-product BP decoder for H=[P|I].

    Returns hard systematic information bits and decoder-extrinsic LLRs for all
    coded bits, matching the turbo equalizer interface used by the paper.
    """
    _, h_mat = ldpc_systematic_matrices(info_bits, parity_bits, col_weight)
    checks, vars_ = np.nonzero(h_mat)
    num_vars = h_mat.shape[1]
    check_edges = [np.flatnonzero(checks == c) for c in range(h_mat.shape[0])]
    var_edges = [np.flatnonzero(vars_ == v) for v in range(num_vars)]
    decoded = np.zeros(channel_llr.shape[:-1] + (info_bits,), dtype=np.int64)
    extrinsic = np.zeros_like(channel_llr, dtype=np.float64)
    flat_llr = channel_llr.reshape(-1, num_vars)
    flat_dec = decoded.reshape(-1, info_bits)
    flat_ext = extrinsic.reshape(-1, num_vars)
    for row, llr in enumerate(flat_llr):
        v2c = llr[vars_].astype(np.float64).copy()
        c2v = np.zeros_like(v2c)
        posterior = llr.astype(np.float64).copy()
        for _ in range(bp_iters):
            tanh_msgs = np.tanh(np.clip(v2c, -30.0, 30.0) / 2.0)
            for edge_ids in check_edges:
                vals = tanh_msgs[edge_ids]
                prod_all = np.prod(vals)
                for edge_id, val in zip(edge_ids, vals):
                    if abs(val) < 1e-12:
                        prod = np.prod(np.delete(vals, np.where(edge_ids == edge_id)[0][0]))
                    else:
                        prod = prod_all / val
                    c2v[edge_id] = 2.0 * np.arctanh(np.clip(prod, -0.999999, 0.999999))
            posterior = llr.astype(np.float64).copy()
            for var in range(num_vars):
                posterior[var] += c2v[var_edges[var]].sum()
            hard = (posterior > 0).astype(np.int8)
            syndrome = (h_mat @ hard) % 2
            if not syndrome.any():
                break
            for edge_id, var in enumerate(vars_):
                v2c[edge_id] = llr[var] + c2v[var_edges[var][var_edges[var] != edge_id]].sum()
        flat_dec[row] = (posterior[:info_bits] > 0).astype(np.int64)
        flat_ext[row] = np.clip(posterior - llr, -30.0, 30.0)
    return decoded, extrinsic


def encode_code(info: np.ndarray, cfg: SimConfig) -> np.ndarray:
    if cfg.code == "ldpc":
        return encode_ldpc(info, cfg.ldpc_parity_bits, cfg.ldpc_col_weight)
    if cfg.code == "repetition":
        return encode_repetition(info, cfg.repetition)
    raise ValueError(f"unsupported code {cfg.code}")


def decode_code(channel_llr: np.ndarray, cfg: SimConfig) -> Tuple[np.ndarray, np.ndarray]:
    if cfg.code == "ldpc":
        return decode_ldpc(
            channel_llr,
            cfg.info_bits,
            cfg.ldpc_parity_bits,
            cfg.ldpc_col_weight,
            cfg.ldpc_bp_iters,
        )
    if cfg.code == "repetition":
        return decode_repetition(channel_llr, cfg.repetition)
    raise ValueError(f"unsupported code {cfg.code}")


def interleave(bits: np.ndarray, perms: np.ndarray) -> np.ndarray:
    out = np.empty_like(bits)
    for n in range(bits.shape[0]):
        out[n] = bits[n, perms[n]]
    return out


def deinterleave(vals: np.ndarray, perms: np.ndarray) -> np.ndarray:
    out = np.empty_like(vals)
    for n in range(vals.shape[0]):
        inv = np.empty_like(perms[n])
        inv[perms[n]] = np.arange(len(perms[n]))
        out[n] = vals[n, inv]
    return out


def llr_to_symbol_priors(llr: np.ndarray, modulation: int) -> np.ndarray:
    _, labels = constellation(modulation)
    q = labels.shape[1]
    bit_llr = llr.reshape(llr.shape[0], -1, q)
    p1 = 1.0 / (1.0 + np.exp(-np.clip(bit_llr, -20, 20)))
    probs = []
    for label in labels:
        p = np.ones(bit_llr.shape[:-1], dtype=np.float64)
        for k, bit in enumerate(label):
            p *= p1[..., k] if bit else (1.0 - p1[..., k])
        probs.append(p)
    pmf = np.stack(probs, axis=-1)
    pmf /= pmf.sum(axis=-1, keepdims=True)
    return pmf


def pmf_to_llr(pmf: np.ndarray, modulation: int) -> np.ndarray:
    _, labels = constellation(modulation)
    eps = 1e-9
    llrs = []
    for k in range(labels.shape[1]):
        p1 = pmf[..., labels[:, k] == 1].sum(axis=-1)
        p0 = pmf[..., labels[:, k] == 0].sum(axis=-1)
        llrs.append(np.log((p1 + eps) / (p0 + eps)))
    return np.stack(llrs, axis=-1).reshape(pmf.shape[0], -1)


def quantize_complex(x: np.ndarray, bits: int, low: float = -4.0, high: float = 4.0) -> np.ndarray:
    if bits >= 32:
        return x
    levels = 2**bits
    step = (high - low) / levels
    def q(v: np.ndarray) -> np.ndarray:
        clipped = np.clip(v, low, high)
        idx = np.floor((clipped - low) / step)
        idx = np.clip(idx, 0, levels - 1)
        return low + (idx + 0.5) * step
    return q(x.real) + 1j * q(x.imag)


def generate_frame(cfg: SimConfig, rng: np.random.Generator) -> dict:
    const, _ = constellation(cfg.modulation)
    info = rng.integers(0, 2, size=(cfg.nt, cfg.info_bits), dtype=np.int64)
    coded = encode_code(info, cfg)
    perms = np.stack([rng.permutation(cfg.coded_bits) for _ in range(cfg.nt)])
    inter = interleave(coded, perms)
    data_idx = bits_to_indices(inter, cfg.modulation)
    x = const[data_idx]
    pilot_idx = rng.integers(0, cfg.modulation, size=(cfg.nt, cfg.pilot_len))
    pilots = const[pilot_idx]
    h = (rng.normal(size=(cfg.nr, cfg.nt)) + 1j * rng.normal(size=(cfg.nr, cfg.nt))) / np.sqrt(2.0)
    sigma2 = 10.0 ** (-cfg.snr_db / 10.0)
    noise_scale = np.sqrt(sigma2 / 2.0)
    z = h @ pilots + noise_scale * (rng.normal(size=(cfg.nr, cfg.pilot_len)) + 1j * rng.normal(size=(cfg.nr, cfg.pilot_len)))
    y = h @ x + noise_scale * (rng.normal(size=(cfg.nr, cfg.data_symbols)) + 1j * rng.normal(size=(cfg.nr, cfg.data_symbols)))
    return {
        "info": info,
        "coded_interleaved": inter,
        "x_idx": data_idx,
        "x": x,
        "pilots": pilots,
        "pilot_idx": pilot_idx,
        "h": h,
        "sigma2": sigma2,
        "z": quantize_complex(z, cfg.quant_bits, cfg.clip_min, cfg.clip_max),
        "y": quantize_complex(y, cfg.quant_bits, cfg.clip_min, cfg.clip_max),
        "perms": perms,
    }
