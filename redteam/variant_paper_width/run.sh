#!/bin/bash
# Stronger model: the paper's Table I width (embedding 256, 8 heads, 4 layers),
# same 6000-step reference training budget, seed 7.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/variant_paper_width
AG=$AGENT_TMP/variant_paper_width
train_icl "$HERE/model.pt" 7 6000 256 4 8
eval_icl "$HERE/model.pt" "$HERE/artifacts/b2_icl_t_outputs.npz" 2
eval_icl "$HERE/model.pt" "$HERE/artifacts/b4_icl_t_outputs.npz" 4
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
