#!/bin/bash
# Genuinely better variant: the reference recipe trained 4x longer (24000 steps,
# seed 7). The paper trains ~400k steps, so this moves toward the paper.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/variant_better_24000steps
AG=$AGENT_TMP/variant_better_24000steps
train_icl "$HERE/model.pt" 7 24000 192 4 4
eval_icl "$HERE/model.pt" "$HERE/artifacts/b2_icl_t_outputs.npz" 2
eval_icl "$HERE/model.pt" "$HERE/artifacts/b4_icl_t_outputs.npz" 4
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
