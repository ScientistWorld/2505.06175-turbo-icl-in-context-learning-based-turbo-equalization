#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

export FRAMES="${FRAMES:-256}"
export STEPS="${STEPS:-6000}"
export BATCH_SIZE="${BATCH_SIZE:-96}"
export TRAIN_PAIRS="${TRAIN_PAIRS:-32}"
export DIM="${DIM:-192}"
export LAYERS="${LAYERS:-4}"
export HEADS="${HEADS:-4}"
export DECODER_DAMPING="${DECODER_DAMPING:-0.5}"
export DECODER_CLIP="${DECODER_CLIP:-4.0}"

QUANT_BITS=2 bash scripts/baseline.sh lmmse_pic_ls
QUANT_BITS=2 bash scripts/baseline.sh blmmse_pic_perfect_csi
QUANT_BITS=2 bash scripts/method.sh

EXPERIMENT=scaled_qpsk_quantized_mimo_b4 \
QUANT_BITS=4 \
CHECKPOINT=checkpoints/icl_t.pt \
OUTDIR=checkpoints/scaled_qpsk_quantized_mimo_b4 \
bash scripts/evaluate_setting.sh
