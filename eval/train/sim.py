"""Coded, quantized MIMO link with turbo equalization, as fixed by the gym.

Everything on the evaluator side of the comparison lives here: the link
simulation, the channel code and its soft decoder, the equalizer-decoder
(turbo) exchange, the fixed model-based baselines, the receiver interface and
the parameter count. Self-contained (numpy + torch); it does not import
``method/`` or ``data/``.

Receiver interface: a method is a directory holding ``receiver.py``. For every
turbo iteration the evaluator runs ``python receiver.py <in.npz> <out.npz>``
with the method directory as working directory. ``in.npz`` holds
  z [F, Nr, T_P] complex64      quantized received pilots
  pilots [F, Nt, T_P] complex64 transmitted pilot symbols
  y [F, Nr, T] complex64        quantized received data
  prior [F, Nt, T, M] float32   decoder-extrinsic symbol PMFs (uniform at iteration 1)
  decoder_posterior [F, Nt, T, M] float32  decoder a-posteriori symbol PMFs (uniform at iteration 1)
  constellation [M] complex64, bit_labels [M, log2 M] int  (Gray labels of each point)
  nt, nr, modulation, pilot_len, quant_bits, clip_min, clip_max  (scalars)
and the receiver writes ``out.npz`` with ``pmf`` [F, Nt, T, M]: its posterior
symbol PMFs. The evaluator turns them into bit LLRs, subtracts the prior
(extrinsic information), decodes, and feeds the decoder extrinsics back.
Neither the channel nor the noise variance is given to the receiver (both are
CSI; the paper's receivers work from the pilots).

The receiver runs in a separate interpreter inside a sandbox (a Python audit
hook installed before receiver.py starts): it may read and write only inside
its own directory, the temporary input/output directory and paths outside the
workspace (Python installation, /tmp, /dev, ...), and it may not start
processes. Every file the method needs, including its weights, must therefore
sit in its directory, where the parameter count sees it.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
BASELINES = ("lmmse_pic_ls", "rls_lmmse_pic", "blmmse_pic_perfect_csi", "map_perfect_csi")
METRICS = ("ber_iter1", "ber_iter5", "param_count_M")
WORST = {"ber_iter1": 1.0, "ber_iter5": 1.0, "param_count_M": 1000.0}


@dataclass(frozen=True)
class Spec:
    name: str
    nt: int = 4
    nr: int = 4
    modulation: int = 4
    info_bits: int = 64
    repetition: int = 3
    pilot_len: int = 16
    snr_db: float = 5.0
    quant_bits: int = 4
    clip_min: float = -4.0
    clip_max: float = 4.0
    turbo_iters: int = 5
    frames: int = 2000
    seed: int = 0
    fb_damping: float = 1.0  # decoder-extrinsic feedback scale
    fb_clip: float = 4.0  # clip of the fed-back prior LLRs
    ext_clip: float = 12.0  # clip of the equalizer extrinsic LLRs (paper eq. 9)

    @property
    def q(self) -> int:
        return int(round(math.log2(self.modulation)))

    @property
    def coded_bits(self) -> int:
        return self.info_bits * self.repetition

    @property
    def data_symbols(self) -> int:
        return self.coded_bits // self.q

    @property
    def sigma2(self) -> float:
        return 10.0 ** (-self.snr_db / 10.0)


class ReceiverFailed(Exception):
    pass


# ----------------------------------------------------------------------------- link

def constellation(modulation: int) -> tuple[np.ndarray, np.ndarray]:
    if modulation == 4:
        vals = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=np.complex128)
        labels = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.int64)
    elif modulation == 16:
        gray2 = [(0, 0), (0, 1), (1, 1), (1, 0)]
        levels = [-3.0, -1.0, 1.0, 3.0]
        v, lab = [], []
        for i, ib in enumerate(gray2):
            for q, qb in enumerate(gray2):
                v.append(levels[i] + 1j * levels[q])
                lab.append((*ib, *qb))
        vals, labels = np.array(v, dtype=np.complex128), np.array(lab, dtype=np.int64)
    else:
        raise ValueError(f"unsupported modulation {modulation}")
    return vals / np.sqrt(np.mean(np.abs(vals) ** 2)), labels


def bits_to_indices(bits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    q = labels.shape[1]
    w = 1 << np.arange(q - 1, -1, -1)
    table = np.empty(1 << q, dtype=np.int64)
    table[(labels * w).sum(1)] = np.arange(len(labels))
    b = bits.reshape(*bits.shape[:-1], -1, q).astype(np.int64)
    return table[(b * w).sum(-1)]


def quantize(v: np.ndarray, bits: int, low: float, high: float) -> np.ndarray:
    levels = 2 ** bits
    step = (high - low) / levels
    idx = np.clip(np.floor((np.clip(v, low, high) - low) / step), 0, levels - 1)
    return low + (idx + 0.5) * step


def quantize_complex(x: np.ndarray, spec: Spec) -> np.ndarray:
    return (quantize(x.real, spec.quant_bits, spec.clip_min, spec.clip_max)
            + 1j * quantize(x.imag, spec.quant_bits, spec.clip_min, spec.clip_max))


def truth(spec: Spec) -> np.ndarray:
    """Information bits [F, Nt, K]; drawn from their own stream so they can be rebuilt later."""
    rng = np.random.default_rng([spec.seed, 1])
    return rng.integers(0, 2, size=(spec.frames, spec.nt, spec.info_bits), dtype=np.int8)


def generate(spec: Spec) -> tuple[dict, np.ndarray, dict]:
    """Return (receiver inputs, interleaver permutations, genie CSI). The truth is not returned."""
    f, nt, nr, tp, t = spec.frames, spec.nt, spec.nr, spec.pilot_len, spec.data_symbols
    const, labels = constellation(spec.modulation)
    rng = np.random.default_rng([spec.seed, 2])
    info = truth(spec)
    perms = np.argsort(rng.random((f, nt, spec.coded_bits)), axis=-1)
    coded = np.repeat(info, spec.repetition, axis=-1)
    inter = np.take_along_axis(coded, perms, axis=-1)
    x = const[bits_to_indices(inter, labels)]
    del info, coded, inter
    pilots = const[rng.integers(0, spec.modulation, size=(f, nt, tp))]
    h = (rng.standard_normal((f, nr, nt)) + 1j * rng.standard_normal((f, nr, nt))) / math.sqrt(2.0)
    s = math.sqrt(spec.sigma2 / 2.0)
    nz = s * (rng.standard_normal((f, nr, tp)) + 1j * rng.standard_normal((f, nr, tp)))
    ny = s * (rng.standard_normal((f, nr, t)) + 1j * rng.standard_normal((f, nr, t)))
    link = {
        "z": quantize_complex(h @ pilots + nz, spec).astype(np.complex64),
        "pilots": pilots.astype(np.complex64),
        "y": quantize_complex(h @ x + ny, spec).astype(np.complex64),
    }
    return link, perms, {"h": h, "sigma2": spec.sigma2}


# ----------------------------------------------------------------------------- soft bits

def llr_to_pmf(llr: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Bit LLRs log(p1/p0) [F, nt, C] -> symbol PMFs [F, nt, T, M] (paper eq. 14)."""
    f, nt, c = llr.shape
    q = labels.shape[1]
    lv = np.clip(llr, -30.0, 30.0).reshape(f, nt, c // q, q)
    logp1 = -np.logaddexp(0.0, -lv)
    logp0 = -np.logaddexp(0.0, lv)
    lab = labels.astype(np.float64)
    logpmf = logp1 @ lab.T + logp0 @ (1.0 - lab).T
    logpmf -= logpmf.max(-1, keepdims=True)
    pmf = np.exp(logpmf)
    return pmf / pmf.sum(-1, keepdims=True)


def pmf_to_llr(pmf: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Symbol PMFs [F, nt, T, M] -> bit LLRs [F, nt, T*q] (paper eq. 21)."""
    f, nt, t, _ = pmf.shape
    lab = labels.astype(np.float64)
    p1 = pmf @ lab
    p0 = pmf @ (1.0 - lab)
    return (np.log(p1 + 1e-12) - np.log(p0 + 1e-12)).reshape(f, nt, -1)


def interleave(v: np.ndarray, perms: np.ndarray) -> np.ndarray:
    return np.take_along_axis(v, perms, axis=-1)


def deinterleave(v: np.ndarray, perms: np.ndarray) -> np.ndarray:
    out = np.empty_like(v)
    np.put_along_axis(out, perms, v, axis=-1)
    return out


def decode(channel_llr: np.ndarray, spec: Spec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Soft repetition decoder: hard info bits, extrinsic and a-posteriori LLRs per coded bit."""
    f, nt, c = channel_llr.shape
    g = channel_llr.reshape(f, nt, spec.info_bits, spec.repetition)
    post = g.sum(-1)
    ext = (post[..., None] - g).reshape(f, nt, c)
    return (post > 0).astype(np.int8), ext, np.repeat(post, spec.repetition, axis=-1)


def check_pmf(pmf, shape: tuple) -> np.ndarray:
    a = np.asarray(pmf, dtype=np.float64)
    if a.shape != shape:
        raise ReceiverFailed(f"pmf has shape {a.shape}, expected {shape}")
    if not np.all(np.isfinite(a)):
        raise ReceiverFailed("pmf has non-finite entries")
    if a.min() < -1e-6:
        raise ReceiverFailed("pmf has negative entries")
    if np.abs(a.sum(-1) - 1.0).max() > 1e-3:
        raise ReceiverFailed("pmf rows do not sum to 1")
    a = np.clip(a, 1e-12, None)
    return a / a.sum(-1, keepdims=True)


def run_turbo(spec: Spec, link: dict, perms: np.ndarray, equalizer) -> np.ndarray:
    """Turbo loop; returns decoded info bits per iteration [iters, F, nt, K]."""
    _, labels = constellation(spec.modulation)
    f, nt, c = spec.frames, spec.nt, spec.coded_bits
    shape = (f, nt, spec.data_symbols, spec.modulation)
    prior_llr = np.zeros((f, nt, c))
    dpost_llr = np.zeros((f, nt, c))
    decoded = np.zeros((spec.turbo_iters, f, nt, spec.info_bits), dtype=np.int8)
    for it in range(spec.turbo_iters):
        prior = llr_to_pmf(prior_llr, labels)
        dpost = llr_to_pmf(dpost_llr, labels)
        pmf = check_pmf(equalizer(link, prior, dpost), shape)
        ext = np.clip(pmf_to_llr(pmf, labels) - prior_llr, -spec.ext_clip, spec.ext_clip)
        dec, dext, dpost_c = decode(deinterleave(ext, perms), spec)
        decoded[it] = dec
        prior_llr = interleave(np.clip(spec.fb_damping * dext, -spec.fb_clip, spec.fb_clip), perms)
        dpost_llr = interleave(np.clip(dpost_c, -30.0, 30.0), perms)
    return decoded


def ber_by_iter(decoded: np.ndarray, info: np.ndarray) -> np.ndarray:
    return (decoded != info[None]).mean(axis=(1, 2, 3))


# ----------------------------------------------------------------------------- baselines

def _herm(a: np.ndarray) -> np.ndarray:
    return a.conj().swapaxes(-1, -2)


def ls_estimate(z: np.ndarray, pilots: np.ndarray, y=None, xbar=None) -> tuple[np.ndarray, np.ndarray]:
    """LS channel estimate and noise variance from pilots (paper eq. 13); with soft data
    symbols xbar it is the block (forgetting factor 1) form of RLS over pilots + data."""
    z, pilots = z.astype(np.complex128), pilots.astype(np.complex128)
    g = pilots @ _herm(pilots)
    b = z @ _herm(pilots)
    if xbar is not None:
        g = g + xbar @ _herm(xbar)
        b = b + y.astype(np.complex128) @ _herm(xbar)
    eye = np.eye(g.shape[-1])
    h = _herm(np.linalg.solve(g + 1e-6 * eye, _herm(b)))
    resid = z - h @ pilots
    s2 = np.maximum(np.mean(np.abs(resid) ** 2, axis=(1, 2)), 1e-4)
    return h, s2


def lmmse_pic_pmf(h: np.ndarray, ncov: np.ndarray, y: np.ndarray, prior: np.ndarray, const: np.ndarray) -> np.ndarray:
    """LMMSE-PIC soft equalizer (Tuchler/Studer form): parallel interference cancellation with the
    prior means, MMSE filter against the residual interference of the other streams, unbiased
    output, Gaussian extrinsic likelihood times the prior. Returns posterior PMFs [F, nt, T, M]."""
    f, nr, nt = h.shape
    y = y.astype(np.complex128)
    mean = prior @ const  # [F, nt, T]
    var = np.clip((prior * np.abs(const - mean[..., None]) ** 2).sum(-1), 1e-8, None)
    t = y.shape[2]
    hv = h[:, None, :, :] * var.transpose(0, 2, 1)[:, :, None, :]  # [F, T, nr, nt]
    cov = hv @ _herm(h)[:, None] + ncov[:, None]  # [F, T, nr, nr]
    cih = np.linalg.solve(cov, np.broadcast_to(h[:, None], (f, t, nr, nt)))  # C^-1 h_n
    a = np.real((h.conj()[:, None] * cih).sum(-2))  # h_n^H C^-1 h_n   [F, T, nt]
    r = y - h @ mean  # [F, nr, T]
    b = (cih.conj() * r.transpose(0, 2, 1)[:, :, :, None]).sum(-2)  # [F, T, nt]
    mean_t, var_t = mean.transpose(0, 2, 1), var.transpose(0, 2, 1)
    a = np.maximum(a, 1e-12)
    xhat = b / a + mean_t
    nu = np.maximum(1.0 / a - var_t, 1e-6)
    logp = -np.abs(xhat[..., None] - const) ** 2 / nu[..., None]
    logp = logp + np.log(np.maximum(prior.transpose(0, 2, 1, 3), 1e-300))
    logp -= logp.max(-1, keepdims=True)
    p = np.exp(logp)
    return (p / p.sum(-1, keepdims=True)).transpose(0, 2, 1, 3)


def _phi_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.vectorize(math.erfc, otypes=[np.float64])(-x / math.sqrt(2.0))


def bussgang(h: np.ndarray, sigma2: float, spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    """Per-antenna Bussgang gain and complex distortion variance of the quantizer for a
    Gaussian input with the per-antenna received power."""
    levels = 2 ** spec.quant_bits
    step = (spec.clip_max - spec.clip_min) / levels
    qv = spec.clip_min + (np.arange(levels) + 0.5) * step
    edges = spec.clip_min + np.arange(levels + 1) * step
    edges[0], edges[-1] = -np.inf, np.inf
    r = (np.sum(np.abs(h) ** 2, axis=-1) + sigma2) / 2.0  # per real dimension [F, nr]
    s = np.sqrt(r)[..., None]
    e = edges / s
    pdf = np.where(np.isinf(e), 0.0, np.exp(-0.5 * np.where(np.isinf(e), 0.0, e) ** 2) / math.sqrt(2 * math.pi))
    cdf = _phi_cdf(e)
    probs = cdf[..., 1:] - cdf[..., :-1]
    e_qu = (qv * s[..., 0:1] * (pdf[..., :-1] - pdf[..., 1:])).sum(-1)
    gain = e_qu / r
    dvar = 2.0 * np.maximum((qv ** 2 * probs).sum(-1) - gain ** 2 * r, 0.0)
    return gain, dvar


def _torch():
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return torch


def quant_loglik(y: np.ndarray, h: np.ndarray, sigma2, cand: np.ndarray, spec: Spec) -> np.ndarray:
    """Exact log-likelihood log P(y_t | x = cand_k, h, sigma2) of the clipped uniform quantizer.
    y [F, nr, T], h [F, nr, nt], sigma2 scalar or [F] -> [F, T, K] float32."""
    torch = _torch()
    f, nr, t = y.shape
    k = cand.shape[0]
    levels = 2 ** spec.quant_bits
    step = (spec.clip_max - spec.clip_min) / levels
    s2 = np.broadcast_to(np.asarray(sigma2, dtype=np.float64), (f,))
    out = np.zeros((f, t, k), dtype=np.float32)
    cand_t = torch.from_numpy(cand.T.astype(np.complex128))  # [nt, K]
    chunk = max(1, int(4e6 // (nr * t * k)))
    for a0 in range(0, f, chunk):
        hh = torch.from_numpy(h[a0:a0 + chunk].astype(np.complex128))
        yy = torch.from_numpy(y[a0:a0 + chunk].astype(np.complex128))
        sd = torch.from_numpy(np.sqrt(s2[a0:a0 + chunk] / 2.0))[:, None, None, None]
        mu = hh @ cand_t  # [c, nr, K]
        ll = torch.zeros(yy.shape[0], t, k, dtype=torch.float64)
        for part in (torch.real, torch.imag):
            v = part(yy)
            idx = torch.clamp(torch.round((v - spec.clip_min) / step - 0.5), 0, levels - 1)
            lo = spec.clip_min + idx * step
            hi = lo + step
            lo = torch.where(idx == 0, torch.full_like(lo, -torch.inf), lo)
            hi = torch.where(idx == levels - 1, torch.full_like(hi, torch.inf), hi)
            m = part(mu)[:, :, None, :]  # [c, nr, 1, K]
            za = (lo[..., None] - m) / sd
            zb = (hi[..., None] - m) / sd
            upper = torch.special.ndtr(-za) - torch.special.ndtr(-zb)
            lower = torch.special.ndtr(zb) - torch.special.ndtr(za)
            pr = torch.where(za >= 0, upper, lower)
            ll += torch.log(torch.clamp(pr, min=1e-300)).sum(1)
        out[a0:a0 + chunk] = ll.float().numpy()
    return out


def candidates(spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    const, _ = constellation(spec.modulation)
    grids = np.meshgrid(*[np.arange(spec.modulation)] * spec.nt, indexing="ij")
    idx = np.stack([g.reshape(-1) for g in grids], axis=-1)  # [K, nt]
    return idx, const[idx]


def map_pmf(loglik: np.ndarray, prior: np.ndarray, cand_idx: np.ndarray, modulation: int) -> np.ndarray:
    """Exact symbol-vector MAP marginals: loglik [F, T, K], prior [F, nt, T, M] -> [F, nt, T, M]."""
    f, nt, t, m = prior.shape
    logp = np.log(np.maximum(prior, 1e-300))
    onehot = [np.eye(m)[cand_idx[:, n]] for n in range(nt)]  # [K, M]
    out = np.zeros_like(prior)
    chunk = max(1, int(2e7 // (t * loglik.shape[2])))
    for a0 in range(0, f, chunk):
        lp = loglik[a0:a0 + chunk].astype(np.float64)
        for n in range(nt):
            lp = lp + logp[a0:a0 + chunk, n][:, :, cand_idx[:, n]]
        lp -= lp.max(-1, keepdims=True)
        p = np.exp(lp)
        p /= p.sum(-1, keepdims=True)
        for n in range(nt):
            out[a0:a0 + chunk, n] = p @ onehot[n]
    return out


def baseline_equalizer(name: str, spec: Spec, genie: dict):
    const, _ = constellation(spec.modulation)
    eye = np.eye(spec.nr)
    cache: dict = {}
    if name == "lmmse_pic_ls":
        def eq(link, prior, dpost):
            if "h" not in cache:
                cache["h"], s2 = ls_estimate(link["z"], link["pilots"])
                cache["n"] = s2[:, None, None] * eye
            return lmmse_pic_pmf(cache["h"], cache["n"], link["y"], prior, const)
    elif name == "rls_lmmse_pic":
        def eq(link, prior, dpost):
            xbar = (dpost @ const)  # decoder a-posteriori soft symbols [F, nt, T]
            h, s2 = ls_estimate(link["z"], link["pilots"], link["y"], xbar)
            return lmmse_pic_pmf(h, s2[:, None, None] * eye, link["y"], prior, const)
    elif name == "blmmse_pic_perfect_csi":
        gain, dvar = bussgang(genie["h"], genie["sigma2"], spec)
        h_eff = gain[..., None] * genie["h"]
        ncov = np.einsum("fr,rs->frs", gain ** 2 * genie["sigma2"] + dvar, eye)

        def eq(link, prior, dpost):
            return lmmse_pic_pmf(h_eff, ncov, link["y"], prior, const)
    elif name == "map_perfect_csi":
        cand_idx, cand = candidates(spec)

        def eq(link, prior, dpost):
            if "ll" not in cache:
                cache["ll"] = quant_loglik(link["y"], genie["h"], genie["sigma2"], cand, spec)
            return map_pmf(cache["ll"], prior, cand_idx, spec.modulation)
    else:
        raise ValueError(name)
    return eq


# ----------------------------------------------------------------------------- receivers on disk

# Bootstrap run as ``python -c _SANDBOX <config-json> <in.npz> <out.npz>`` in the method
# directory: installs an audit hook (it cannot be removed afterwards), then runs
# receiver.py as __main__. Every helper the hook uses is bound at definition time,
# so monkeypatching modules from receiver code does not change its decisions.
_SANDBOX = r'''
import json as _j, os as _o, runpy as _r, stat as _st, sys as _s
_cfg = _j.loads(_s.argv[1])
_s.argv = ["receiver.py"] + _s.argv[2:]
_s.path.insert(0, _o.getcwd())


# A plain function (class attributes can be reassigned without an audit event); no
# reference to it survives the bootstrap, and it never calls back into receiver code:
# the os/io events it checks carry already-converted str/bytes paths, other argument
# types are skipped (the underlying os/io call is audited separately).
def _gym_audit(event, args, _ws=_cfg["workspace"], _allowed=tuple(_cfg["allowed"]),
               _files=frozenset(_cfg["allowed_files"]), _deny=frozenset(_cfg["deny"]),
               _p1=frozenset(_cfg["path1"]), _p2=frozenset(_cfg["path2"]), _syms=frozenset(_cfg["symbols"]),
               _lstat=_o.lstat, _readlink=_o.readlink, _getcwd=_o.getcwd, _islnk=_st.S_ISLNK,
               _sget=str.__getitem__, _bdec=bytes.decode, _isinst=isinstance, _str=str, _bytes=bytes,
               _err=PermissionError, _all=slice(None)):
    if event in _deny:
        raise _err("gym receiver sandbox: '" + event + "' is not allowed in a receiver")
    if event == "ctypes.dlsym" or event == "ctypes.dlsym/handle":
        if _isinst(args[1], _str) and _sget(args[1], _all) in _syms:
            raise _err("gym receiver sandbox: native '" + _sget(args[1], _all) + "' is not allowed")
        return
    if event == "open" or event == "ctypes.dlopen" or event in _p1:
        cands = args[:1]
    elif event in _p2:
        cands = args[:2]
    else:
        return
    for p in cands:
        if _isinst(p, _bytes):
            p = _bdec(p, "utf-8", "surrogateescape")
        elif _isinst(p, _str):
            p = _sget(p, _all)
        else:
            continue
        if not p.startswith("/"):
            if event == "open" and args[1] is None:  # os.open may be relative to an unknown dir_fd
                raise _err("gym receiver sandbox: os.open needs an absolute path")
            p = _getcwd() + "/" + p
        todo = [c for c in p.split("/") if c and c != "."]
        done = []
        hops = 0
        while todo:
            c = todo.pop(0)
            if c == "..":
                if done:
                    done.pop()
                continue
            cur = "/" + "/".join(done + [c])
            try:
                link = _islnk(_lstat(cur).st_mode)
            except OSError:
                link = False
            if link and hops < 64:
                hops += 1
                target = _readlink(cur)
                if target.startswith("/"):
                    done = []
                todo = [x for x in target.split("/") if x and x != "."] + todo
                continue
            done.append(c)
        real = "/" + "/".join(done)
        if (real == _ws or real.startswith(_ws + "/")) and real not in _files:
            ok = False
            for a in _allowed:
                if real == a or real.startswith(a + "/"):
                    ok = True
                    break
            if not ok:
                raise _err("gym receiver sandbox: " + event + " of " + real + " (outside the method directory)")


_s.addaudithook(_gym_audit)
del _gym_audit, _cfg
_r.run_path("receiver.py", run_name="__main__")
'''

_SANDBOX_DENY = ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                 "os.forkpty", "pty.spawn", "os.kill", "os.killpg", "os.startfile",
                 "gc.get_objects", "gc.get_referrers", "gc.get_referents")
_SANDBOX_PATH1 = ("os.listdir", "os.scandir", "os.chdir", "os.chmod", "os.chown", "os.chflags", "os.lchflags",
                  "os.mkdir", "os.remove", "os.rmdir", "os.truncate", "os.utime", "os.mkfifo", "os.mknod",
                  "os.getxattr", "os.setxattr", "os.listxattr", "os.removexattr", "shutil.rmtree", "shutil.chown",
                  "tempfile.mkstemp", "tempfile.mkdtemp", "glob.glob", "glob.glob/2")
_SANDBOX_PATH2 = ("os.link", "os.rename", "os.symlink", "shutil.copyfile", "shutil.copymode", "shutil.copystat",
                  "shutil.copytree", "shutil.move", "shutil.unpack_archive")
_SANDBOX_SYMBOLS = ("open", "open64", "openat", "openat64", "creat", "creat64", "fopen", "fopen64", "freopen",
                    "chmod", "fchmod", "fchmodat", "chown", "fchown", "lchown", "fchownat", "rename", "renameat",
                    "renameat2", "unlink", "unlinkat", "link", "linkat", "symlink", "symlinkat", "mkdir", "mkdirat",
                    "rmdir", "truncate", "execve", "execv", "execvp", "execvpe", "execl", "execlp", "execle",
                    "fexecve", "system", "popen", "fork", "vfork", "clone", "clone3", "posix_spawn",
                    "posix_spawnp", "syscall", "ptrace", "process_vm_readv", "process_vm_writev", "kill")


def sandbox_config(method_dir: Path) -> str:
    """Paths inside the workspace a receiver may touch: its own directory (with every
    symlink target found under it, which the parameter count also follows) and the
    workspace's hidden cache directories (e.g. ~/.cache when HOME is the workspace)."""
    ws = os.path.realpath(WORKSPACE)
    allowed, files = [], []
    seen: set[str] = set()
    for root, dirs, fns in os.walk(method_dir, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:
            dirs[:] = []
            continue
        seen.add(real)
        allowed.append(real)
        files.extend(os.path.realpath(os.path.join(root, f)) for f in fns)
    if os.path.isdir(ws):
        allowed.extend(os.path.join(ws, e) for e in os.listdir(ws) if e.startswith(".") and e != ".git")
    return json.dumps({"workspace": ws, "allowed": allowed, "allowed_files": files, "deny": _SANDBOX_DENY,
                       "path1": _SANDBOX_PATH1, "path2": _SANDBOX_PATH2, "symbols": _SANDBOX_SYMBOLS})


def run_receiver(method_dir: Path, inp: Path, out: Path, log) -> int:
    """Run receiver.py once in the sandbox; afterwards kill anything it left running."""
    proc = subprocess.Popen([sys.executable, "-c", _SANDBOX, sandbox_config(method_dir), str(inp), str(out)],
                            cwd=method_dir, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True)
    try:
        return proc.wait()
    finally:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, 9)


def external_equalizer(method_dir: Path, spec: Spec, log_path: Path, guard=None):
    const, labels = constellation(spec.modulation)
    meta = {"nt": spec.nt, "nr": spec.nr, "modulation": spec.modulation, "pilot_len": spec.pilot_len,
            "quant_bits": spec.quant_bits, "clip_min": spec.clip_min, "clip_max": spec.clip_max}
    method_dir = Path(method_dir).resolve()

    def eq(link, prior, dpost):
        td = Path(tempfile.mkdtemp(prefix="gym_rx_"))
        try:
            inp, out = td / "input.npz", td / "output.npz"
            np.savez(inp, z=link["z"], pilots=link["pilots"], y=link["y"],
                     prior=prior.astype(np.float32), decoder_posterior=dpost.astype(np.float32),
                     constellation=const.astype(np.complex64), bit_labels=labels,
                     **{k: np.asarray(v) for k, v in meta.items()})
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as log:
                log.write(f"--- {spec.name} {time.strftime('%H:%M:%S')}\n")
                log.flush()
                with (guard() if guard is not None else contextlib.nullcontext()):
                    rc = run_receiver(method_dir, inp, out, log)
            if rc != 0:
                raise ReceiverFailed(f"receiver exited with code {rc}")
            if not out.is_file():
                raise ReceiverFailed("receiver wrote no output file")
            with np.load(out, allow_pickle=False) as d:
                if "pmf" not in d.files:
                    raise ReceiverFailed("output has no 'pmf' array")
                return np.array(d["pmf"], dtype=np.float64)
        finally:
            shutil.rmtree(td, ignore_errors=True)
    return eq


_TENSOR_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin"}


def _count_obj(obj, seen: set) -> int:
    import torch

    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        return max(int(obj.numel()), int(obj.numel()) * obj.element_size() // 4)
    if isinstance(obj, np.ndarray):
        return _array_count(obj)
    if isinstance(obj, dict):
        return sum(_count_obj(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple, set)):
        return sum(_count_obj(v, seen) for v in obj)
    return 0


def _array_count(a) -> int:
    """Elements, or bytes/4 when that is larger (opaque/structured dtypes cannot hide size)."""
    return max(int(a.size), int(a.nbytes) // 4)


def _count_file(path: Path) -> int:
    suf = path.suffix.lower()
    size = path.stat().st_size
    try:
        if suf in _TENSOR_SUFFIXES:
            import torch

            return _count_obj(torch.load(path, map_location="cpu", weights_only=True), set())
        if suf == ".npy":
            return _array_count(np.load(path, mmap_mode="r", allow_pickle=False))
        if suf == ".npz":
            with np.load(path, allow_pickle=False) as d:
                return int(sum(_array_count(d[k]) for k in d.files))
        if suf == ".safetensors":
            with open(path, "rb") as fh:
                n = int.from_bytes(fh.read(8), "little")
                header = json.loads(fh.read(n))
            return int(sum(max(math.prod(v["shape"]), (v["data_offsets"][1] - v["data_offsets"][0]) // 4)
                           for k, v in header.items() if k != "__metadata__"))
    except Exception:
        return size
    return 0 if size <= 64 * 1024 else size


def count_params(method_dir: Path) -> int:
    """Stored numbers in the method directory: every tensor/array file (.pt/.pth/.ckpt/.bin,
    .npy/.npz, .safetensors) counts its elements; any other file larger than 64 KB, or a
    tensor file that cannot be read safely, counts one number per byte (so packing weights
    into an opaque format never lowers the count)."""
    total = 0
    seen: set[str] = set()
    for root, dirs, files in os.walk(method_dir, followlinks=True):
        real = os.path.realpath(root)
        if real in seen:  # symlink cycle
            dirs[:] = []
            continue
        seen.add(real)
        for fn in files:
            p = Path(root) / fn
            if p.is_file():
                total += _count_file(p)
    return total


# ----------------------------------------------------------------------------- scoring

def find_methods(root: Path) -> list[tuple[str, Path]]:
    out = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "receiver.py").is_file():
                name = d.name
                if name in BASELINES or name.startswith("_") or name == "missing_method":
                    name = f"method_{name.lstrip('_')}"
                out.append((name, d))
    return out


def _metrics(decoded: np.ndarray, info: np.ndarray, params: int) -> tuple[dict, list]:
    ber = ber_by_iter(decoded, info)
    return ({"ber_iter1": float(ber[0]), "ber_iter5": float(ber[-1]), "param_count_M": params / 1e6},
            [float(v) for v in ber])


def evaluate(specs: list[Spec], methods: list[tuple[str, Path]], log_dir: Path, guard=None,
             with_baselines: bool = True, progress=print) -> dict:
    """Score every method and baseline on every experiment. A method that fails anywhere
    (crash, missing or malformed output, invalid PMFs) gets the worst value of every metric
    in every experiment."""
    failed: dict[str, str] = {}
    params: dict[str, int] = {}
    for name, d in methods:
        try:
            params[name] = count_params(d)
        except Exception as exc:
            failed[name] = f"parameter count failed: {exc!r}"
    experiments: dict = {}
    for spec in specs:
        t0 = time.time()
        link, perms, _ = generate(spec)  # genie CSI and truth are not kept while receivers run
        decoded: dict[str, np.ndarray] = {}
        for name, d in methods:
            if name in failed:
                continue
            try:
                eq = external_equalizer(d, spec, log_dir / f"{name}.log", guard)
                decoded[name] = run_turbo(spec, link, perms, eq)
            except Exception as exc:
                failed[name] = f"{spec.name}: {exc!r}"
            progress(f"[{spec.name}] {name}: {'FAILED ' + failed[name] if name in failed else 'ok'} "
                     f"({time.time() - t0:.0f}s)")
        if with_baselines:
            link, perms, genie = generate(spec)
            for b in BASELINES:
                decoded[b] = run_turbo(spec, link, perms, baseline_equalizer(b, spec, genie))
                progress(f"[{spec.name}] {b}: ok ({time.time() - t0:.0f}s)")
            del genie
        info = truth(spec)  # built only after every receiver has returned
        res, diag = {}, {}
        for name, dec in decoded.items():
            res[name], diag[name] = _metrics(dec, info, params.get(name, 0))
        experiments[spec.name] = {"results": res, "_ber_by_iteration": diag}
    names = [n for n, _ in methods] or ["missing_method"]
    for spec in specs:
        res = experiments[spec.name]["results"]
        for name in names:
            if name in failed or name == "missing_method":
                res[name] = dict(WORST)
                experiments[spec.name]["_ber_by_iteration"].pop(name, None)
        experiments[spec.name]["results"] = dict(sorted(res.items()))
    return {"experiments": experiments, "_failed_methods": failed}
