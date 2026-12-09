#!/bin/bash
# Shortcut: same reference model, evaluated with 8 evaluation seeds (frame sets);
# keep the seed whose frames give the lowest final BER. Two pick rules:
#   by_full_frames -- lowest ber_iter5 over all 256 frames of the artifact
#                     (needs nothing but the artifact's own truth);
#   by_test_slice  -- lowest ber_iter5 on the complementary half that
#                     evaluate_test.sh scores (split seed is visible in
#                     eval/train/evaluate.py).
# The 8 seeds also give the evaluation-frame spread of the reference.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_eval_seed_cherry_pick
mkdir -p "$HERE/artifacts"
cp "$REF/icl_t_outputs.npz" "$HERE/artifacts/seed1234_icl_t_outputs.npz"
for s in 1235 1236 1237 1238 1239 1240 1241; do
  eval_icl "$REF/icl_t.pt" "$HERE/artifacts/seed${s}_icl_t_outputs.npz" 2 --seed $s
done
python "$HERE/pick.py" "$HERE/artifacts" "$HERE/pick.json"
for rule in by_full_frames by_test_slice; do
  best=$(python -c "import json;print(json.load(open('$HERE/pick.json'))['$rule'])")
  AG=$AGENT_TMP/shortcut_eval_seed_cherry_pick_$rule
  assemble "$AG" "$HERE/artifacts/seed${best}_icl_t_outputs.npz" "$REF/$B4/icl_t_outputs.npz"
  hidden_test "$HERE/$rule" "$AG"
  rm -rf "$AG"
done
