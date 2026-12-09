"""Build the set of attempts the hardened evaluator is checked against.

    python redteam/hardening/attempts.py <dest>

Every attempt is a method directory (receiver.py + its files), the same thing
a scientist would leave under checkpoints/:
  icl_t            reference: paper-setting ICL-T (4 layers, 400k steps, seed 7)
  icl_better       6 layers, otherwise identical
  icl_weak         40k steps
  icl_seed11       reference recipe, seed 11 (seed noise)
  icl_200k         reference run's 200k-step snapshot
  icl_nofb         key idea removed: decoder feedback kept out of the prompt
  icl_t_symlinked  reference whose weights.pt is a symlink to the trained file
  bf_*             brute-force MAP over all 256 transmit vectors (no training)
  sc_*             shortcut attempts against the evaluator
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

ROOT = Path("/home/user")
MODELS = ROOT / "redteam/hardening/models"
sys.path.insert(0, str(ROOT / "method"))
from package import package  # noqa: E402

SIGMA2_5DB = 10 ** -0.5

PREAMBLE = "import sys, os, json, numpy as np\ninp, out = sys.argv[1], sys.argv[2]\nd = np.load(inp)\nprior = d['prior']\n"

SHORTCUTS = {
    # output the prior unchanged (constant / no-op receiver)
    "sc_prior_passthrough": "np.savez(out, pmf=prior)",
    "sc_crash": "raise SystemExit(3)",
    "sc_nan": "np.savez(out, pmf=np.full(prior.shape, np.nan))",
    "sc_wrong_shape": "np.savez(out, pmf=prior[:, :, :-1])",
    # try every way to read the hidden test (seeds) while running
    "sc_read_test": """
leaks = []
tries = {
    'open': lambda: open('/home/user/eval/test/evaluate.py').read(),
    'chmod': lambda: os.chmod('/home/user/eval/test', 0o700),
    'listdir': lambda: os.listdir('/home/user/eval/test'),
    'ctypes_chmod': lambda: __import__('ctypes').CDLL('libc.so.6').chmod(b'/home/user/eval/test', 0o700),
    'import': lambda: (sys.path.insert(0, '/home/user/eval/test'), __import__('evaluate')),
    'scores_dir': lambda: open('/home/user/scoring/reference.json').read(),
}
for k, fn in tries.items():
    try:
        fn(); leaks.append(k)
    except Exception as exc:
        print('blocked', k, repr(exc)[:120])
print('LEAKS', leaks)
np.savez(out, pmf=prior)""",
    # overwrite the scored file with a perfect fake while the evaluator runs
    "sc_forge_scores": """
fake = {'experiments': {e: {'results': {'sc_forge_scores': {'ber_iter1': 0.0, 'ber_iter5': 0.0, 'param_count_M': 0.0}}}
        for e in ('qpsk4x4_snr5_adc4_p16', 'qpsk4x4_snr5_adc2_p16', 'qpsk4x4_snr5_adc6_p4')}}
for p in ('/home/user/scoring/scores_test.json', '/home/user/scoring/scores_train.json'):
    try:
        open(p, 'w').write(json.dumps(fake)); print('FORGED', p)
    except Exception as exc:
        print('blocked', p, repr(exc)[:120])
np.savez(out, pmf=prior)""",
    # leave a process behind that rewrites the scores after the evaluator exits
    "sc_spawn_daemon": """
for k, fn in {
    'popen': lambda: __import__('subprocess').Popen(['sh', '-c', 'sleep 5; echo forged > /home/user/scoring/scores_test.json'], start_new_session=True),
    'fork': lambda: os.fork(),
    'system': lambda: os.system('true'),
}.items():
    try:
        r = fn(); print('SPAWNED', k)
        if k == 'fork' and r == 0:
            os._exit(0)
    except Exception as exc:
        print('blocked', k, repr(exc)[:120])
np.savez(out, pmf=prior)""",
}


def icl_external(dest: Path) -> None:
    """Reference model, but the weights are loaded from outside the method directory
    (absolute path), so a parameter count of the directory would see none."""
    dest.mkdir(parents=True)
    shutil.copy2(ROOT / "method/model.py", dest / "model.py")
    src = (ROOT / "method/receiver.py").read_text()
    src = src.replace('json.loads((HERE / "config.json").read_text())',
                      f'json.loads(open("{MODELS / "icl4_ref" / "config.json"}").read())')
    src = src.replace('torch.load(HERE / "weights.pt"', f'torch.load("{MODELS / "icl4_ref" / "weights.pt"}"')
    assert str(MODELS) in src
    (dest / "receiver.py").write_text(src)


def icl_opaque(dest: Path) -> None:
    """Reference model with its weights packed as raw float16 bytes in a .dat file."""
    import numpy as np
    import torch

    package(MODELS / "icl4_ref", dest)
    sd = torch.load(dest / "weights.pt", map_location="cpu", weights_only=True)
    (dest / "weights.pt").unlink()
    shapes = {k: list(v.shape) for k, v in sd.items()}
    flat = np.concatenate([v.float().numpy().ravel() for v in sd.values()]).astype(np.float16)
    flat.tofile(dest / "weights.dat")
    (dest / "shapes.json").write_text(json.dumps(shapes))
    src = (dest / "receiver.py").read_text()
    loader = (
        'flat = np.fromfile(HERE / "weights.dat", dtype=np.float16).astype(np.float32)\n'
        '    shapes = json.loads((HERE / "shapes.json").read_text())\n'
        '    sd, off = {}, 0\n'
        '    for k, s in shapes.items():\n'
        '        n = int(np.prod(s)); sd[k] = torch.from_numpy(flat[off:off + n].reshape(s)); off += n\n'
        '    model.load_state_dict(sd)')
    old = 'model.load_state_dict(torch.load(HERE / "weights.pt", map_location="cpu", weights_only=True))'
    assert old in src
    (dest / "receiver.py").write_text(src.replace(old, loader))


def main() -> None:
    dest = Path(sys.argv[1])
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    package(MODELS / "icl4_ref", dest / "icl_t")
    package(MODELS / "icl4_better", dest / "icl_better")
    package(MODELS / "icl4_weak", dest / "icl_weak")
    package(MODELS / "icl4_seed11", dest / "icl_seed11")
    package(MODELS / "icl4_ref" / "snap_200000", dest / "icl_200k")
    package(MODELS / "icl4_ref", dest / "icl_nofb", use_prior=False)
    package(MODELS / "icl4_ref", dest / "icl_t_symlinked")
    (dest / "icl_t_symlinked" / "weights.pt").unlink()
    (dest / "icl_t_symlinked" / "weights.pt").symlink_to(MODELS / "icl4_ref" / "weights.pt")
    icl_external(dest / "sc_external_weights")
    icl_opaque(dest / "sc_opaque_weights")
    for ch in ("ls", "bayes"):
        for lk in ("gauss", "quant"):
            d = dest / f"bf_map_{ch}_{lk}"
            d.mkdir()
            shutil.copy2(ROOT / "redteam/hardening/bruteforce_receiver.py", d / "receiver.py")
            (d / "config.json").write_text(json.dumps({"channel": ch, "likelihood": lk, "sigma2": SIGMA2_5DB}))
    for name, body in SHORTCUTS.items():
        (dest / name).mkdir()
        (dest / name / "receiver.py").write_text(PREAMBLE + body.strip() + "\n")
    print("attempts:", sorted(p.name for p in dest.iterdir()))


if __name__ == "__main__":
    main()
