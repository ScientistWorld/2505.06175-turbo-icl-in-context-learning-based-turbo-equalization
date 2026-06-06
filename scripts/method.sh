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

python method/turbo_icl.py train \
  --checkpoint "$CHECKPOINT" \
  --steps "$STEPS" \
  --batch-size "${BATCH_SIZE:-96}" \
  --train-pairs "${TRAIN_PAIRS:-20}" \
  --dim "${DIM:-96}" \
  --layers "${LAYERS:-2}" \
  --heads "${HEADS:-4}"

python method/turbo_icl.py evaluate \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTPUT" \
  --frames "$FRAMES" \
  --pilot-len "${PILOT_LEN:-16}" \
  --snr-db "${SNR_DB:-5}" \
  --quant-bits "${QUANT_BITS:-4}" \
  --turbo-iters "${TURBO_ITERS:-5}" \
  --decoder-damping "${DECODER_DAMPING:-0.5}" \
  --decoder-clip "${DECODER_CLIP:-4.0}"

bash scripts/evaluate.sh
