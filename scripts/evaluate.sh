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

if [ -n "${OUTPUTS:-}" ]; then
  read -r -a OUTPUT_ARRAY <<< "$OUTPUTS"
else
  mapfile -t OUTPUT_ARRAY < <(find checkpoints -maxdepth 1 -name '*_outputs.npz' -type f | sort)
fi
if [ "${#OUTPUT_ARRAY[@]}" -eq 0 ]; then
  echo "No output artifacts found. Set OUTPUTS or create checkpoints/*_outputs.npz" >&2
  exit 1
fi

EXTRA=()
if [ "${MERGE_SCORES:-0}" = "1" ]; then
  EXTRA+=(--merge)
fi

python eval/evaluate_outputs.py \
  --outputs "${OUTPUT_ARRAY[@]}" \
  --experiment "${EXPERIMENT:-scaled_qpsk_quantized_mimo}" \
  --scores scoring/scores.json \
  "${EXTRA[@]}"
