#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

STEPS="${STEPS:-1200}"
FRAMES="${FRAMES:-128}"
CHECKPOINT="${CHECKPOINT:-checkpoints/icl_t.pt}"
OUTPUT="${OUTPUT:-checkpoints/icl_t_outputs.npz}"
TRAIN_EXTRA=()
if [ -n "${TRAIN_SNR_DB:-}" ]; then
  TRAIN_EXTRA+=(--train-snr-db "$TRAIN_SNR_DB")
fi
if [ -n "${TRAIN_QUANT_BITS:-}" ]; then
  TRAIN_EXTRA+=(--train-quant-bits "$TRAIN_QUANT_BITS")
fi
if [ -n "${TRAIN_SNR_MIN_DB:-}" ]; then
  TRAIN_EXTRA+=(--train-snr-min-db "$TRAIN_SNR_MIN_DB")
fi
if [ -n "${TRAIN_SNR_MAX_DB:-}" ]; then
  TRAIN_EXTRA+=(--train-snr-max-db "$TRAIN_SNR_MAX_DB")
fi
if [ -n "${TRAIN_QUANT_MIN_BITS:-}" ]; then
  TRAIN_EXTRA+=(--train-quant-min-bits "$TRAIN_QUANT_MIN_BITS")
fi
if [ -n "${TRAIN_QUANT_MAX_BITS:-}" ]; then
  TRAIN_EXTRA+=(--train-quant-max-bits "$TRAIN_QUANT_MAX_BITS")
fi

python method/turbo_icl.py train \
  --checkpoint "$CHECKPOINT" \
  --steps "$STEPS" \
  --batch-size "${BATCH_SIZE:-96}" \
  --train-pairs "${TRAIN_PAIRS:-20}" \
  --nt "${NT:-2}" \
  --nr "${NR:-2}" \
  --modulation "${MODULATION:-4}" \
  --pilot-len "${PILOT_LEN:-16}" \
  --dim "${DIM:-96}" \
  --layers "${LAYERS:-2}" \
  --heads "${HEADS:-4}" \
  "${TRAIN_EXTRA[@]}"

python method/turbo_icl.py evaluate \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT" \
  --frames "$FRAMES" \
  --code "${CODE:-repetition}" \
  --info-bits "${INFO_BITS:-64}" \
  --repetition "${REPETITION:-3}" \
  --ldpc-parity-bits "${LDPC_PARITY_BITS:-64}" \
  --ldpc-col-weight "${LDPC_COL_WEIGHT:-3}" \
  --ldpc-bp-iters "${LDPC_BP_ITERS:-20}" \
  --pilot-len "${PILOT_LEN:-16}" \
  --snr-db "${SNR_DB:-5}" \
  --quant-bits "${QUANT_BITS:-4}" \
  --turbo-iters "${TURBO_ITERS:-5}" \
  --decoder-damping "${DECODER_DAMPING:-0.5}" \
  --decoder-clip "${DECODER_CLIP:-4.0}"

if [ "${SKIP_EVALUATE:-0}" != "1" ]; then
  bash scripts/evaluate.sh
fi
