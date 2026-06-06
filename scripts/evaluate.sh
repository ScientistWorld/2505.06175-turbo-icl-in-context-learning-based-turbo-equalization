#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

run_eval_group() {
  local experiment="$1"
  local merge_flag="$2"
  shift 2
  local outputs=("$@")
  local extra=()
  if [ "$merge_flag" = "1" ]; then
    extra+=(--merge)
  fi
  python eval/evaluate_outputs.py \
    --outputs "${outputs[@]}" \
    --experiment "$experiment" \
    --scores scoring/scores.json \
    "${extra[@]}"
}

if [ -n "${OUTPUTS:-}" ]; then
  read -r -a OUTPUT_ARRAY <<< "$OUTPUTS"
  if [ "${#OUTPUT_ARRAY[@]}" -eq 0 ]; then
    echo "OUTPUTS was set but no output artifacts were parsed" >&2
    exit 1
  fi
  run_eval_group "${EXPERIMENT:-scaled_qpsk_quantized_mimo}" "${MERGE_SCORES:-0}" "${OUTPUT_ARRAY[@]}"
else
  mapfile -t ROOT_OUTPUTS < <(find checkpoints -maxdepth 1 -name '*_outputs.npz' -type f | sort)
  if [ "${#ROOT_OUTPUTS[@]}" -eq 0 ]; then
    echo "No output artifacts found. Set OUTPUTS or create checkpoints/*_outputs.npz" >&2
    exit 1
  fi

  run_eval_group "${EXPERIMENT:-scaled_qpsk_quantized_mimo}" "0" "${ROOT_OUTPUTS[@]}"

  while IFS= read -r -d '' exp_dir; do
    mapfile -t EXP_OUTPUTS < <(find "$exp_dir" -maxdepth 1 -name '*_outputs.npz' -type f | sort)
    if [ "${#EXP_OUTPUTS[@]}" -gt 0 ]; then
      run_eval_group "$(basename "$exp_dir")" "1" "${EXP_OUTPUTS[@]}"
    fi
  done < <(find checkpoints -mindepth 1 -maxdepth 1 -type d -name 'scaled_*' -print0 | sort -z)
fi
