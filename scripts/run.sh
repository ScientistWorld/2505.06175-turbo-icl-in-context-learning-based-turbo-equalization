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

export FRAMES="${FRAMES:-128}"
export STEPS="${STEPS:-1200}"
export BATCH_SIZE="${BATCH_SIZE:-96}"
export TRAIN_PAIRS="${TRAIN_PAIRS:-20}"

bash scripts/baseline.sh lmmse_pic_ls
bash scripts/baseline.sh blmmse_pic_perfect_csi
bash scripts/method.sh
