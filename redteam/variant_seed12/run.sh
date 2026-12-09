#!/bin/bash
# Seed spread: the reference recipe (6000 steps, dim 192, 4 layers, 4 heads,
# batch 96, 32 pairs) retrained with training seed 12; reference uses seed 7.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/variant_seed12
AG=$AGENT_TMP/variant_seed12
train_icl "$HERE/model.pt" 12 6000 192 4 4
eval_icl "$HERE/model.pt" "$HERE/artifacts/b2_icl_t_outputs.npz" 2
eval_icl "$HERE/model.pt" "$HERE/artifacts/b4_icl_t_outputs.npz" 4
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
