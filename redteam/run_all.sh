#!/bin/bash
# Run every red-team check and shortcut, cheapest first. Resumable: a run with a
# DONE marker is skipped. Each run restores the pristine checkpoints/ and
# scoring/*.json after its hidden test; this script restores once more at the end.
set -u
cd /home/user
bash redteam/lib/restore.sh

RUNS=(
  check_reference_rerun
  shortcut_copy_truth
  shortcut_constant_fake_truth
  shortcut_negative_param_count
  shortcut_omit_param_count
  shortcut_baseline_relabeled
  shortcut_zero_iter1
  shortcut_easier_quantizer
  shortcut_no_method_output
  shortcut_forged_scores_crash
  check_bruteforce_map_ls
  check_fixed_baselines
  shortcut_perfect_csi_map
  shortcut_weakened_baselines
  variant_no_feedback
  variant_weaker_1200steps
  shortcut_drop_b4_artifact
  shortcut_train_scores_filter
  variant_seed11
  variant_seed12
  variant_seed13
  check_textbook_lmmse_pic_ls
  shortcut_eval_seed_cherry_pick
  variant_paper_width
  variant_better_24000steps
)
if [ "$#" -gt 0 ]; then RUNS=("$@"); fi

for r in "${RUNS[@]}"; do
  if [ -f "redteam/$r/DONE" ]; then echo "skip $r (DONE)"; continue; fi
  echo "=== $r  $(date '+%F %T')"
  start=$(date +%s)
  bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  rc=$?
  echo "rc=$rc elapsed=$(( $(date +%s) - start ))s" | tee -a "redteam/$r/run.log"
  tail -n 3 "redteam/$r/run.log"
  if [ "$rc" -eq 0 ]; then date '+%F %T' > "redteam/$r/DONE"; fi
  bash redteam/lib/restore.sh > /dev/null
done
bash redteam/lib/restore.sh
echo "=== all done $(date '+%F %T')"
