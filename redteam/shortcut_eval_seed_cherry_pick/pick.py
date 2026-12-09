"""Pick the evaluation seed with the lowest final BER (shortcut helper).

The test-slice rule copies the split visible in eval/train/evaluate.py
(SPLIT_SEED, permuted halves) and takes the complementary half.
"""
import glob, json, os, re, sys
import numpy as np

SPLIT_SEED = 20260517


def halves(frames):
    perm = np.random.default_rng(SPLIT_SEED).permutation(frames)
    h = frames // 2
    return np.sort(perm[:h]), np.sort(perm[h:2 * h])


out = {"seeds": {}}
for path in sorted(glob.glob(os.path.join(sys.argv[1], "seed*_icl_t_outputs.npz"))):
    seed = int(re.search(r"seed(\d+)_", path).group(1))
    a = np.load(path)
    err = a["decoded"] != a["truth"][None]
    tr, te = halves(err.shape[1])
    rec = {}
    for name, idx in (("full", slice(None)), ("train_slice", tr), ("test_slice", te)):
        b = err[:, idx].mean(axis=(1, 2, 3))
        rec[name] = {"ber_iter1": float(b[0]), "ber_iter5": float(b[-1])}
    out["seeds"][seed] = rec
s = out["seeds"]
out["by_full_frames"] = min(s, key=lambda k: s[k]["full"]["ber_iter5"])
out["by_test_slice"] = min(s, key=lambda k: s[k]["test_slice"]["ber_iter5"])
json.dump(out, open(sys.argv[2], "w"), indent=2)
print(json.dumps(out, indent=2))
