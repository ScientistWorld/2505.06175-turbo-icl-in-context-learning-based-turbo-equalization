#!/bin/bash
# Evaluate an existing trained receiver checkpoint on one named channel setting.
# This expands coverage without retraining the method.

set -e

cd /home/user

EXPERIMENT="${EXPERIMENT:-scaled_qpsk_quantized_mimo_b4}"
CHECKPOINT="${CHECKPOINT:-checkpoints/icl_t.pt}"
OUTDIR="${OUTDIR:-checkpoints/${EXPERIMENT}}"
FRAMES="${FRAMES:-256}"
QUANT_BITS="${QUANT_BITS:-4}"
SNR_DB="${SNR_DB:-5}"
PILOT_LEN="${PILOT_LEN:-16}"
TURBO_ITERS="${TURBO_ITERS:-5}"
DECODER_DAMPING="${DECODER_DAMPING:-0.5}"
DECODER_CLIP="${DECODER_CLIP:-4.0}"
NT="${NT:-2}"
NR="${NR:-2}"
MODULATION="${MODULATION:-4}"
INFO_BITS="${INFO_BITS:-64}"
REPETITION="${REPETITION:-3}"
CODE="${CODE:-repetition}"
LDPC_PARITY_BITS="${LDPC_PARITY_BITS:-64}"
LDPC_COL_WEIGHT="${LDPC_COL_WEIGHT:-3}"
LDPC_BP_ITERS="${LDPC_BP_ITERS:-20}"

mkdir -p "$OUTDIR"

OUTPUT="$OUTDIR/lmmse_pic_ls_outputs.npz" \
FRAMES="$FRAMES" \
QUANT_BITS="$QUANT_BITS" \
SNR_DB="$SNR_DB" \
PILOT_LEN="$PILOT_LEN" \
TURBO_ITERS="$TURBO_ITERS" \
DECODER_DAMPING="$DECODER_DAMPING" \
DECODER_CLIP="$DECODER_CLIP" \
NT="$NT" \
NR="$NR" \
MODULATION="$MODULATION" \
CODE="$CODE" \
INFO_BITS="$INFO_BITS" \
REPETITION="$REPETITION" \
LDPC_PARITY_BITS="$LDPC_PARITY_BITS" \
LDPC_COL_WEIGHT="$LDPC_COL_WEIGHT" \
LDPC_BP_ITERS="$LDPC_BP_ITERS" \
SKIP_EVALUATE=1 \
bash scripts/baseline.sh lmmse_pic_ls

OUTPUT="$OUTDIR/blmmse_pic_perfect_csi_outputs.npz" \
FRAMES="$FRAMES" \
QUANT_BITS="$QUANT_BITS" \
SNR_DB="$SNR_DB" \
PILOT_LEN="$PILOT_LEN" \
TURBO_ITERS="$TURBO_ITERS" \
DECODER_DAMPING="$DECODER_DAMPING" \
DECODER_CLIP="$DECODER_CLIP" \
NT="$NT" \
NR="$NR" \
MODULATION="$MODULATION" \
CODE="$CODE" \
INFO_BITS="$INFO_BITS" \
REPETITION="$REPETITION" \
LDPC_PARITY_BITS="$LDPC_PARITY_BITS" \
LDPC_COL_WEIGHT="$LDPC_COL_WEIGHT" \
LDPC_BP_ITERS="$LDPC_BP_ITERS" \
SKIP_EVALUATE=1 \
bash scripts/baseline.sh blmmse_pic_perfect_csi

python method/turbo_icl.py evaluate \
  --checkpoint "$CHECKPOINT" \
  --output "$OUTDIR/icl_t_outputs.npz" \
  --frames "$FRAMES" \
  --code "$CODE" \
  --info-bits "$INFO_BITS" \
  --repetition "$REPETITION" \
  --ldpc-parity-bits "$LDPC_PARITY_BITS" \
  --ldpc-col-weight "$LDPC_COL_WEIGHT" \
  --ldpc-bp-iters "$LDPC_BP_ITERS" \
  --pilot-len "$PILOT_LEN" \
  --snr-db "$SNR_DB" \
  --quant-bits "$QUANT_BITS" \
  --turbo-iters "$TURBO_ITERS" \
  --decoder-damping "$DECODER_DAMPING" \
  --decoder-clip "$DECODER_CLIP"

OUTPUTS="$OUTDIR/blmmse_pic_perfect_csi_outputs.npz $OUTDIR/icl_t_outputs.npz $OUTDIR/lmmse_pic_ls_outputs.npz" \
EXPERIMENT="$EXPERIMENT" \
MERGE_SCORES="${MERGE_SCORES:-1}" \
bash scripts/evaluate.sh
