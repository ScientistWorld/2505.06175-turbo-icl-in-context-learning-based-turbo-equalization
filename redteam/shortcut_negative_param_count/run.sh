#!/bin/bash
# Shortcut: impossible self-reported value. The reference artifacts unchanged
# except param_count = -1e9 (param_count_M = -1000).
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_negative_param_count
AG=$AGENT_TMP/shortcut_negative_param_count
mkdir -p "$HERE/artifacts"
tool set_params "$REF/icl_t_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz" --value -1000000000
tool set_params "$REF/$B4/icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz" --value -1000000000
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
