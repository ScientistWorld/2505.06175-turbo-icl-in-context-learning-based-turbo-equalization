#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export FRAMES="${FRAMES:-256}"
export STEPS="${STEPS:-6000}"
export BATCH_SIZE="${BATCH_SIZE:-128}"
export TRAIN_PAIRS="${TRAIN_PAIRS:-32}"
export DIM="${DIM:-128}"
export LAYERS="${LAYERS:-3}"
export HEADS="${HEADS:-4}"
export QUANT_BITS="${QUANT_BITS:-2}"
export TRAIN_QUANT_BITS="${TRAIN_QUANT_BITS:-2}"
export TRAIN_SNR_DB="${TRAIN_SNR_DB:-5}"
export DECODER_DAMPING="${DECODER_DAMPING:-0.5}"
export DECODER_CLIP="${DECODER_CLIP:-4.0}"

bash scripts/baseline.sh lmmse_pic_ls
bash scripts/baseline.sh blmmse_pic_perfect_csi
bash scripts/method.sh
