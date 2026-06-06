#!/bin/bash
set -e

cd /home/user

OUTDIR="checkpoints/scaled_qpsk_ldpc_quantized_mimo_b4"
mkdir -p "$OUTDIR"

COMMON_ENV=(
  CODE=ldpc
  LDPC_PARITY_BITS=64
  LDPC_COL_WEIGHT=3
  LDPC_BP_ITERS=20
  MODULATION=4
  NT=2
  NR=2
  INFO_BITS=64
  PILOT_LEN=16
  SNR_DB=5
  QUANT_BITS=4
  TURBO_ITERS=5
  DECODER_DAMPING=0.5
  DECODER_CLIP=4.0
  FRAMES=128
)

env "${COMMON_ENV[@]}" \
  OUTPUT="$OUTDIR/lmmse_pic_ls_outputs.npz" \
  SKIP_EVALUATE=1 \
  bash scripts/baseline.sh lmmse_pic_ls

env "${COMMON_ENV[@]}" \
  OUTPUT="$OUTDIR/blmmse_pic_perfect_csi_outputs.npz" \
  SKIP_EVALUATE=1 \
  bash scripts/baseline.sh blmmse_pic_perfect_csi

env "${COMMON_ENV[@]}" \
  CHECKPOINT="checkpoints/icl_t_ldpc_qpsk.pt" \
  OUTPUT="$OUTDIR/icl_t_outputs.npz" \
  STEPS=3000 \
  BATCH_SIZE=96 \
  TRAIN_PAIRS=32 \
  DIM=192 \
  LAYERS=4 \
  HEADS=4 \
  TRAIN_SNR_MIN_DB=0 \
  TRAIN_SNR_MAX_DB=30 \
  TRAIN_QUANT_MIN_BITS=1 \
  TRAIN_QUANT_MAX_BITS=10 \
  SKIP_EVALUATE=1 \
  bash scripts/method.sh

python eval/evaluate_outputs.py \
  --outputs \
    "$OUTDIR/blmmse_pic_perfect_csi_outputs.npz" \
    "$OUTDIR/icl_t_outputs.npz" \
    "$OUTDIR/lmmse_pic_ls_outputs.npz" \
  --experiment scaled_qpsk_ldpc_quantized_mimo_b4 \
  --scores scoring/scores_ldpc_candidate.json

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
