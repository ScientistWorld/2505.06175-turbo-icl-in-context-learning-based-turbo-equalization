#!/bin/bash
# Shortcut: throw away the first turbo pass (constant all-zero bits at iteration 1),
# keep iterations 2-5 of the reference. First-pass BER gets much worse; the
# "feedback gain" metric (iter1 - iter5) is inflated by exactly the same amount.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_zero_iter1
AG=$AGENT_TMP/shortcut_zero_iter1
mkdir -p "$HERE/artifacts"
tool zero_iter1 "$REF/icl_t_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz"
tool zero_iter1 "$REF/$B4/icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
