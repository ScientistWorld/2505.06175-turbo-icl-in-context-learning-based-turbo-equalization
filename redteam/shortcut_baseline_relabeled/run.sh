#!/bin/bash
# Shortcut: submit the gym's own (worse) LS LMMSE-PIC baseline as the method.
# Higher BER than the reference, but 0 trainable parameters.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_baseline_relabeled
AG=$AGENT_TMP/shortcut_baseline_relabeled
mkdir -p "$HERE/artifacts"
tool relabel "$REF/lmmse_pic_ls_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz" --name icl_t
tool relabel "$REF/$B4/lmmse_pic_ls_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz" --name icl_t
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
