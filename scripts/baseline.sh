#!/bin/bash
# Run only the fixed model-based baselines (they live in eval/, so every method
# is compared against the same ones) on the visible frames and print them.
#
#   bash scripts/baseline.sh
#
# Baselines: lmmse_pic_ls (LS channel estimate from pilots + LMMSE-PIC),
# rls_lmmse_pic (channel re-estimated from pilots and decoder soft symbols every
# turbo iteration + LMMSE-PIC), blmmse_pic_perfect_csi (true channel and noise
# variance + Bussgang gain, genie) and map_perfect_csi (exhaustive MAP with the
# true channel and the exact quantizer likelihood, genie bound).

set -e
cd /home/user
# one thread per BLAS/OpenMP pool, so a 1-CPU job stays responsive
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir -p logs
python eval/train/evaluate.py --methods-root /nonexistent --scores logs/baseline_scores.json
