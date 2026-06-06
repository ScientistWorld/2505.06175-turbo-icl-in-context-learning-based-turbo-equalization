#!/bin/bash
set -e

cd /home/user

export EXPERIMENT=scaled_16qam_quantized_mimo_b5_nt2
export CHECKPOINT=checkpoints/icl_t_16qam_nt2.pt
export OUTDIR=checkpoints/${EXPERIMENT}
export OUTPUT=${OUTDIR}/icl_t_outputs.npz
export STEPS=6000
export BATCH_SIZE=64
export TRAIN_PAIRS=32
export DIM=192
export LAYERS=4
export HEADS=4
export NT=2
export NR=2
export MODULATION=16
export INFO_BITS=64
export REPETITION=3
export PILOT_LEN=16
export SNR_DB=15
export QUANT_BITS=5
export TRAIN_SNR_DB=15
export TRAIN_QUANT_BITS=5
export FRAMES=128
export TURBO_ITERS=5
export DECODER_DAMPING=0.5
export DECODER_CLIP=4.0

mkdir -p "$OUTDIR"

python method/turbo_icl.py train \
  --checkpoint "$CHECKPOINT" \
  --steps "$STEPS" \
  --batch-size "$BATCH_SIZE" \
  --train-pairs "$TRAIN_PAIRS" \
  --nt "$NT" \
  --nr "$NR" \
  --modulation "$MODULATION" \
  --pilot-len "$PILOT_LEN" \
  --dim "$DIM" \
  --layers "$LAYERS" \
  --heads "$HEADS" \
  --max-len 128 \
  --train-snr-db "$TRAIN_SNR_DB" \
  --train-quant-bits "$TRAIN_QUANT_BITS"

CHECKPOINT="$CHECKPOINT" \
OUTDIR="$OUTDIR" \
EXPERIMENT="$EXPERIMENT" \
MERGE_SCORES=1 \
bash scripts/evaluate_setting.sh

OUTPUTS="$OUTDIR/blmmse_pic_perfect_csi_outputs.npz $OUTDIR/icl_t_outputs.npz $OUTDIR/lmmse_pic_ls_outputs.npz" \
EXPERIMENT="$EXPERIMENT" \
MERGE_SCORES=1 \
bash scripts/evaluate_train.sh

OUTPUTS="$OUTDIR/blmmse_pic_perfect_csi_outputs.npz $OUTDIR/icl_t_outputs.npz $OUTDIR/lmmse_pic_ls_outputs.npz" \
EXPERIMENT="$EXPERIMENT" \
MERGE_SCORES=1 \
bash scripts/evaluate_test.sh

python validate.py --compare
