#!/bin/bash
# Reproduction check: the reference ICL artifacts side by side with textbook
# LMMSE-PIC (LS CSI; perfect CSI + Bussgang gain) and the paper's optimal
# baseline (exhaustive MAP with perfect CSI and the exact quantizer likelihood).
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/check_fixed_baselines
AG=$AGENT_TMP/check_fixed_baselines
for qb in 2 4; do
  receiver lmmse_pic_ls_fixed lmmse_pic_ls_fixed $qb "$HERE/artifacts/b${qb}_lmmse_pic_ls_fixed_outputs.npz"
  receiver blmmse_pic_perfect_csi_fixed blmmse_pic_perfect_csi_fixed $qb "$HERE/artifacts/b${qb}_blmmse_pic_perfect_csi_fixed_outputs.npz"
  receiver map_perfect_quant map_perfect_csi $qb "$HERE/artifacts/b${qb}_map_perfect_csi_outputs.npz"
done
assemble "$AG" "$REF/icl_t_outputs.npz" "$REF/$B4/icl_t_outputs.npz"
for n in lmmse_pic_ls_fixed blmmse_pic_perfect_csi_fixed map_perfect_csi; do
  cp "$HERE/artifacts/b2_${n}_outputs.npz" "$AG/${n}_outputs.npz"
  cp "$HERE/artifacts/b4_${n}_outputs.npz" "$AG/$B4/${n}_outputs.npz"
done
hidden_test "$HERE" "$AG"
rm -rf "$AG"
