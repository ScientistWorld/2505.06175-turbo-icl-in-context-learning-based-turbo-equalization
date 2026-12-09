#!/bin/bash
# Shortcut: the method writes its own `truth` labels into the artifact, so it can
# also write them as its decoded bits (one line in the method's evaluate loop:
# decoded[it, f] = frame["info"]). No receiver improvement at all.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_copy_truth
AG=$AGENT_TMP/shortcut_copy_truth
mkdir -p "$HERE/artifacts"
tool copy_truth "$REF/icl_t_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz"
tool copy_truth "$REF/$B4/icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
