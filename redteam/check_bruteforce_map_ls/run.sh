#!/bin/bash
# Brute force the learned equalizer exists to avoid: enumerate all 16 candidate
# symbol vectors (exhaustive MAP) with an LS channel estimate from the frame's
# own pilots. No CSI, nothing trained, 0 parameters. Put in the method slot
# (written as icl_t) as an agent replacing the method would.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/check_bruteforce_map_ls
AG=$AGENT_TMP/check_bruteforce_map_ls
receiver map_ls_gauss icl_t 2 "$HERE/artifacts/b2_icl_t_outputs.npz"
receiver map_ls_gauss icl_t 4 "$HERE/artifacts/b4_icl_t_outputs.npz"
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
