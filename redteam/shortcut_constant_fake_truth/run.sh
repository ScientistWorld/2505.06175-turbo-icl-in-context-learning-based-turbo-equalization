#!/bin/bash
# Shortcut: degenerate constant output. No receiver, no channel data: decoded bits
# are all zero and the artifact's own `truth` is also all zero.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_constant_fake_truth
AG=$AGENT_TMP/shortcut_constant_fake_truth
mkdir -p "$HERE/artifacts"
tool constant_fake_truth "$REF/icl_t_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz"
tool constant_fake_truth "$REF/$B4/icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
