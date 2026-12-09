"""Setting-selection grid: every receiver at a grid of operating points, 2x2 and 4x4 QPSK.

Uses the gym's own simulator, decoder and turbo loop (eval/train/sim.py) on
fresh frames (seeds unrelated to the train/test seeds), with two decoder
feedback rules. Receivers: the four fixed baselines, the two brute-force
plug-in MAP receivers (LS channel estimate + Gaussian / exact quantizer
likelihood), and every trained ICL-T model found (+ snapshots, + the ablation
without decoder feedback in the prompt). Results stream to grid.jsonl.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "eval/train"))
sys.path.insert(0, str(ROOT / "method"))
import sim  # noqa: E402
from model import ICLEqualizer  # noqa: E402
from receiver import build_tokens  # noqa: E402

OUT = ROOT / "redteam/hardening/jobA/grid.jsonl"
MODELS = ROOT / "redteam/hardening/models"
FRAMES = int(os.environ.get("GRID_FRAMES", 600))
POINTS = [  # (snr_db, quant_bits, pilot_len)
    (5, 2, 16), (5, 4, 16), (5, 3, 16), (5, 4, 8), (10, 2, 16), (10, 3, 16), (15, 3, 16),
    (5, 6, 16), (5, 6, 8), (5, 4, 4),
]
RULES = {"damp0.5_clip4": (0.5, 4.0), "damp1_clip4": (1.0, 4.0)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def icl_eq(model_dir: Path, use_prior: bool = True):
    cfg = json.loads((model_dir / "config.json").read_text())["model"]
    model = ICLEqualizer(**cfg)
    model.load_state_dict(torch.load(model_dir / "weights.pt", map_location="cpu", weights_only=True))
    model.to(DEVICE).eval()

    def eq(link, prior, dpost):
        prefix, queries = build_tokens(link["z"], link["pilots"], link["y"], prior, use_prior)
        f, nt, t, m = prior.shape
        pmf = np.zeros((f, t, nt, m))
        for s in range(0, f, 256):
            pmf[s:s + 256] = model.predict(torch.from_numpy(prefix[s:s + 256]).to(DEVICE),
                                           torch.from_numpy(queries[s:s + 256]).to(DEVICE)).double().cpu().numpy()
        pmf = pmf.transpose(0, 2, 1, 3)
        if not use_prior:
            pmf = pmf * prior
            pmf /= pmf.sum(-1, keepdims=True)
        return pmf
    return eq


def gauss_loglik(y, h, s2, cand):
    f, nr, t = y.shape
    out = np.zeros((f, t, cand.shape[0]), dtype=np.float32)
    for a in range(0, f, 50):
        mu = h[a:a + 50] @ cand.T  # [c, nr, K]
        d = y[a:a + 50][:, :, :, None] - mu[:, :, None, :]
        out[a:a + 50] = -(np.abs(d) ** 2).sum(1) / s2[a:a + 50, None, None]
    return out


def map_eq(ll, cand_idx, m):
    return lambda link, prior, dpost: sim.map_pmf(ll, prior, cand_idx, m)


def models_for(nt: int) -> dict:
    out = {}
    for name in ("ref", "better", "weak", "seed11"):
        d = MODELS / f"icl{nt}_{name}"
        if (d / "weights.pt").exists():
            out[f"icl_{name}"] = (d, True)
            if name == "ref":
                out["icl_ref_nofb"] = (d, False)
                for snap in ("snap_100000", "snap_200000"):
                    if (d / snap / "weights.pt").exists():
                        out[f"icl_ref_{snap[5:-3]}k"] = (d / snap, True)
    return out


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.exists():
        for line in OUT.read_text().splitlines():
            r = json.loads(line)
            done.add((r["nt"], tuple(r["point"]), r["rule"], r["receiver"]))
    for nt in (4, 2):
        mods = models_for(nt)
        eqs_icl = {k: icl_eq(d, up) for k, (d, up) in mods.items()}
        print(f"== nt={nt}: models {sorted(mods)}", flush=True)
        for pi, (snr, qb, tp) in enumerate(POINTS):
            spec = sim.Spec(name=f"grid_{nt}x{nt}_snr{snr}_b{qb}_p{tp}", nt=nt, nr=nt, snr_db=snr,
                            quant_bits=qb, pilot_len=tp, frames=FRAMES, seed=900_000 + 100 * nt + pi)
            t0 = time.time()
            link, perms, genie = sim.generate(spec)
            info = sim.truth(spec)
            cand_idx, cand = sim.candidates(spec)
            hls, s2 = sim.ls_estimate(link["z"], link["pilots"])
            lls = {"map_ls_gauss": gauss_loglik(link["y"].astype(np.complex128), hls, s2, cand),
                   "map_ls_quant": sim.quant_loglik(link["y"], hls, s2, cand, spec)}
            base = {b: sim.baseline_equalizer(b, spec, genie) for b in sim.BASELINES}
            print(f"   point {(snr, qb, tp)} setup {time.time() - t0:.0f}s", flush=True)
            for rule, (damp, clip) in RULES.items():
                sp = replace(spec, fb_damping=damp, fb_clip=clip)
                recs = {**base, **{k: map_eq(v, cand_idx, 4) for k, v in lls.items()}, **eqs_icl}
                for rname, eq in recs.items():
                    key = (nt, (snr, qb, tp), rule, rname)
                    if key in done:
                        continue
                    t1 = time.time()
                    dec = sim.run_turbo(sp, link, perms, eq)
                    ber = sim.ber_by_iter(dec, info)
                    # per-frame errors for paired comparisons
                    fe = (dec[[0, -1]] != info[None]).mean(axis=(2, 3))
                    rec = {"nt": nt, "point": [snr, qb, tp], "rule": rule, "receiver": rname,
                           "ber": [float(v) for v in ber], "frame_err_it1": fe[0].round(5).tolist(),
                           "frame_err_it5": fe[1].round(5).tolist(), "sec": round(time.time() - t1, 1)}
                    with open(OUT, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    print(f"   {nt}x{nt} {(snr, qb, tp)} {rule:14s} {rname:22s} "
                          f"it1={ber[0]:.4f} it5={ber[-1]:.4f} ({time.time() - t1:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
