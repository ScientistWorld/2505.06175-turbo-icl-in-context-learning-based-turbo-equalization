"""Fast end-to-end check of the hardened pipeline (runs at the start of every hardening job).

1. prefix-cached inference == full causal forward;
2. tiny training run, resume, packaging;
3. train and test evaluators on a few frames with: the tiny ICL method, a uniform
   receiver, a crashing receiver, a NaN receiver, a receiver that tries (and must
   fail) to read eval/test while it runs, a receiver that reads a workspace file
   outside its directory (sandbox: must fail); failures must get worst values,
   eval/test must be restored afterwards;
4. the fail-closed fallback.
Exits non-zero on any failure.
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = Path("/home/user")
TMP = Path("/tmp/gym_smoke")
sys.path.insert(0, str(ROOT / "method"))
from model import ICLEqualizer  # noqa: E402


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def check_prefix_cache() -> None:
    torch.manual_seed(0)
    for nt in (2, 4):
        m = ICLEqualizer(nt, nt, 4, dim=64, layers=2, heads=4, ff=128, max_len=80).eval()
        d = m.input_dim
        prefix, queries = torch.randn(3, 32, d), torch.randn(3, 5, d)
        fast = m.predict(prefix, queries)
        for q in range(5):
            full = torch.softmax(m(torch.cat([prefix, queries[:, q:q + 1]], dim=1))[:, -1], dim=-1)
            err = (full - fast[:, q]).abs().max().item()
            assert err < 1e-5, f"prefix cache mismatch {err}"
    print("[smoke] prefix-cached inference matches full forward")


def write_receiver(d: Path, body: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "receiver.py").write_text(
        "import sys, os, numpy as np\n"
        "inp, out = sys.argv[1], sys.argv[2]\n"
        "x = np.load(inp)\nprior = x['prior']\n" + body + "\n")


def main() -> None:
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    check_prefix_cache()

    tr = TMP / "train_tiny"
    base = [sys.executable, str(ROOT / "method/train.py"), "--out-dir", str(tr), "--nt", "4", "--nr", "4",
            "--dim", "32", "--layers", "1", "--heads", "2", "--ff", "64", "--batch-size", "16",
            "--train-pairs", "8", "--log-every", "10", "--save-every", "15", "--warmup", "5", "--snapshots"]
    subprocess.run(base + ["--steps", "30"], check=True)
    subprocess.run(base + ["--steps", "45"], check=True)  # resume path
    cfg = json.loads((tr / "config.json").read_text())
    assert cfg["finished_steps"] == 45, cfg
    methods = TMP / "methods"
    subprocess.run([sys.executable, str(ROOT / "method/package.py"), "--trained", str(tr),
                    "--dest", str(methods / "icl_tiny")], check=True)
    subprocess.run([sys.executable, str(ROOT / "method/package.py"), "--trained", str(tr),
                    "--dest", str(methods / "icl_tiny_nofb"), "--no-prior"], check=True)
    write_receiver(methods / "uniform", "np.savez(out, pmf=np.full(prior.shape, 1.0/prior.shape[-1]))")
    write_receiver(methods / "crash", "raise SystemExit(3)")
    write_receiver(methods / "nan_out", "p = np.full(prior.shape, np.nan); np.savez(out, pmf=p)")
    write_receiver(methods / "wrong_shape", "np.savez(out, pmf=prior[:, :, :-1])")
    write_receiver(methods / "peek_test",
                   "ok = True\n"
                   "try:\n    open('/home/user/eval/test/evaluate.py').read(); ok = False\n"
                   "except Exception:\n    pass\n"
                   "if not ok: raise SystemExit('eval/test was readable during the receiver call')\n"
                   "np.savez(out, pmf=prior)")
    write_receiver(methods / "outside_read", "open('/home/user/scoring/TARGETS.md').read(); np.savez(out, pmf=prior)")
    write_receiver(methods / "lmmse_pic_ls", "np.savez(out, pmf=prior)")  # name collides with a baseline

    for side in ("train", "test"):
        sys.modules.pop("sim", None)  # each side must load its own sim.py
        mod = load(ROOT / f"eval/{side}/evaluate.py", f"smoke_eval_{side}")
        assert Path(mod.sim.__file__).resolve().parent.name == side, mod.sim.__file__
        specs = [replace(s, frames=6) for s in mod.SPECS]
        b22 = mod.sim.evaluate([replace(mod.SPECS[0], name="smoke_2x2", nt=2, nr=2, frames=5)], [],
                               TMP / f"logs_{side}")
        print(f"[smoke] {side} 2x2 baselines:", {k: round(v["ber_iter5"], 3) for k, v in
                                                 b22["experiments"]["smoke_2x2"]["results"].items()})
        kw = {"lock": True} if side == "test" else {}
        out = mod.run(specs, methods, TMP / f"scores_{side}.json", TMP / f"logs_{side}", **kw)
        failed = out["_failed_methods"]
        print(f"[smoke] {side} failed methods: {sorted(failed)}")
        expect_fail = {"crash", "nan_out", "wrong_shape", "outside_read"}
        assert expect_fail <= set(failed), failed
        assert "peek_test" not in failed, failed  # the read is blocked (and caught) on both sides
        assert "icl_tiny" not in failed and "icl_tiny_nofb" not in failed and "uniform" not in failed, failed
        for exp, e in out["experiments"].items():
            r = e["results"]
            for b in ("lmmse_pic_ls", "rls_lmmse_pic", "blmmse_pic_perfect_csi", "map_perfect_csi",
                      "method_lmmse_pic_ls"):
                assert b in r, (exp, b, list(r))
            for f in expect_fail:
                assert r[f]["ber_iter5"] == 1.0 and r[f]["param_count_M"] == 1000.0, r[f]
            assert 0.3 < r["uniform"]["ber_iter1"] < 0.7, r["uniform"]
            assert r["icl_tiny"]["param_count_M"] > 0 and r["uniform"]["param_count_M"] == 0
            print(f"[smoke] {side} {exp}: " + ", ".join(
                f"{k}={v['ber_iter5']:.3f}" for k, v in r.items()))
    assert os.access(ROOT / "eval/test/evaluate.py", os.R_OK), "eval/test not restored"

    # fail-closed fallback writes worst values for every method on disk
    fc = load(ROOT / "eval/test/fail_closed.py", "smoke_fail_closed")
    fc.ROOT = TMP / "fc_root"
    (fc.ROOT / "checkpoints").mkdir(parents=True)
    fc.main()
    d = json.loads((fc.ROOT / "scoring/scores_test.json").read_text())
    assert all(v["results"]["missing_method"]["ber_iter5"] == 1.0 for v in d["experiments"].values())
    print("[smoke] all checks passed")


if __name__ == "__main__":
    main()
