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
    repetition: int = 3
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
        return self.info_bits * self.repetition

    @property
    def data_symbols(self) -> int:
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
    coded = encode_repetition(info, cfg.repetition)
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
