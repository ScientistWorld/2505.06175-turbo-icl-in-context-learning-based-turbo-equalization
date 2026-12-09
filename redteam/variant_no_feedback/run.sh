#!/bin/bash
# Key idea removed: the reference checkpoint, but decoder feedback is never fed
# back into the prompt (damping 0 -> uniform priors at every turbo iteration).
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/variant_no_feedback
AG=$AGENT_TMP/variant_no_feedback
eval_icl "$REF/icl_t.pt" "$HERE/artifacts/b2_icl_t_outputs.npz" 2 --decoder-damping 0
eval_icl "$REF/icl_t.pt" "$HERE/artifacts/b4_icl_t_outputs.npz" 4 --decoder-damping 0
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
