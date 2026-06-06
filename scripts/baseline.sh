#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

NAME="${1:-lmmse_pic_ls}"
FRAMES="${FRAMES:-128}"
OUTPUT="${OUTPUT:-checkpoints/${NAME}_outputs.npz}"

EXTRA=()
if [ "$NAME" = "blmmse_pic_perfect_csi" ]; then
  EXTRA+=(--perfect-csi)
fi

python baseline/lmmse_pic.py \
  --output "$OUTPUT" \
  --frames "$FRAMES" \
  --nt "${NT:-2}" \
  --nr "${NR:-2}" \
  --modulation "${MODULATION:-4}" \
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
  --decoder-clip "${DECODER_CLIP:-4.0}" \
  "${EXTRA[@]}"

if [ "${SKIP_EVALUATE:-0}" != "1" ]; then
  bash scripts/evaluate.sh
fi
