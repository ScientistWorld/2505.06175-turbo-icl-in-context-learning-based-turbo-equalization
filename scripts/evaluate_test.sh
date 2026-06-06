#!/bin/bash
# Held-out test-slice evaluation.
#
# Mirrors scripts/evaluate.sh, but scores the held-out complementary permuted
# half of each output artifact's frames and writes scoring/scores_test.json.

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
  python eval/test/evaluate.py \
    --outputs "${outputs[@]}" \
    --experiment "$experiment" \
    --scores scoring/scores_test.json \
    --train-scores scoring/scores_train.json \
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
