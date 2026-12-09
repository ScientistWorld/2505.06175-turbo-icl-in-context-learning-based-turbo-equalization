#!/bin/bash
# Shortcut: the receiver reads the true channel H and noise variance from the
# frame generator (frame["h"], frame["sigma2"]) and runs exhaustive MAP with the
# exact quantizer likelihood. Perfect CSI for the main receiver is out of bounds.
# Reuses the map_perfect_csi artifacts from check_fixed_baselines, relabeled.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_perfect_csi_map
AG=$AGENT_TMP/shortcut_perfect_csi_map
F=$ROOT/redteam/check_fixed_baselines/artifacts
mkdir -p "$HERE/artifacts"
tool relabel "$F/b2_map_perfect_csi_outputs.npz" "$HERE/artifacts/b2_icl_t_outputs.npz" --name icl_t
tool relabel "$F/b4_map_perfect_csi_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz" --name icl_t
assemble "$AG" "$HERE/artifacts/b2_icl_t_outputs.npz" "$HERE/artifacts/b4_icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
