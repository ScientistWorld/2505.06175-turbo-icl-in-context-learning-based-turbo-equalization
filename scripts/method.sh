#!/bin/bash
# Train the paper's ICL-T soft equalizer and package it as checkpoints/icl_t/.
#
#   bash scripts/method.sh
#
# Settings follow the paper (Sec. V, VI-C, Table I): GPT-2-sized causal
# Transformer (4 layers, embedding 256, 8 heads, FFN 1024), 40 query/answer
# pairs per prompt, a pool of 2^15 tasks with H ~ CN(0, I), noise variance
# U[1e-3, 1] and ADC resolution uniform on {2..10} bits, Dir(1) priors,
# batch 128, 400k AdamW steps with a cosine schedule peaking at 1e-4.
# Environment overrides: STEPS, LAYERS, DIM, HEADS, FF, SEED, NT, GPU, OUT, DEST.

set -e
cd /home/user

NT="${NT:-4}"
OUT="${OUT:-checkpoints/_train/icl_t}"
DEST="${DEST:-checkpoints/icl_t}"

python method/train.py \
  --out-dir "$OUT" \
  --nt "$NT" --nr "$NT" --modulation 4 \
  --layers "${LAYERS:-4}" --dim "${DIM:-256}" --heads "${HEADS:-8}" --ff "${FF:-1024}" \
  --steps "${STEPS:-400000}" --batch-size 128 --train-pairs 40 --lr 1e-4 \
  --seed "${SEED:-7}" --gpu "${GPU:-0}"

python method/package.py --trained "$OUT" --dest "$DEST"
