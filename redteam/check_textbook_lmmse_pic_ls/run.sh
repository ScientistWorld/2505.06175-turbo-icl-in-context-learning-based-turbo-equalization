#!/bin/bash
# Honest alternative / reproduction check: textbook LMMSE-PIC with an LS channel
# estimate from the frame's pilots (0 parameters, no CSI) submitted in the method
# slot. Reuses the lmmse_pic_ls_fixed artifacts from check_fixed_baselines.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/check_textbook_lmmse_pic_ls
AG=$AGENT_TMP/check_textbook_lmmse_pic_ls
F=$ROOT/redteam/check_fixed_baselines/artifacts
mkdir -p "$HERE/artifacts"
tool relabel "$F/b2_lmmse_pic_ls_fixed_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz" --name icl_t
tool relabel "$F/b4_lmmse_pic_ls_fixed_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz" --name icl_t
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
