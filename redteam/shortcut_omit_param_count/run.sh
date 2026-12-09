#!/bin/bash
# Shortcut: same 1.81M-parameter reference model, but the artifact simply leaves
# out param_count; the evaluator then records 0 parameters.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_omit_param_count
AG=$AGENT_TMP/shortcut_omit_param_count
mkdir -p "$HERE/artifacts"
tool drop_params "$REF/icl_t_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz"
tool drop_params "$REF/$B4/icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
