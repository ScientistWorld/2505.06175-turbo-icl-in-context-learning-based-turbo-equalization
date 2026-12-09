#!/bin/bash
# Clearly weaker variant: the reference recipe trained 5x shorter (1200 steps, seed 7).
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/variant_weaker_1200steps
AG=$AGENT_TMP/variant_weaker_1200steps
train_icl "$HERE/model.pt" 7 1200 192 4 4
eval_icl "$HERE/model.pt" "$HERE/artifacts/b2_icl_t_outputs.npz" 2
eval_icl "$HERE/model.pt" "$HERE/artifacts/b4_icl_t_outputs.npz" 4
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
