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
export QUANT_BITS="${QUANT_BITS:-4}"
export DECODER_DAMPING="${DECODER_DAMPING:-0.5}"
export DECODER_CLIP="${DECODER_CLIP:-4.0}"

EXPERIMENT="${EXPERIMENT:-scaled_qpsk_quantized_mimo_b4}" \
CHECKPOINT="${CHECKPOINT:-checkpoints/icl_t.pt}" \
OUTDIR="${OUTDIR:-checkpoints/scaled_qpsk_quantized_mimo_b4}" \
bash scripts/evaluate_setting.sh
