#!/bin/bash
# Standard evaluation of everything under checkpoints/ on the visible frames.
# Writes scoring/scores.json (same content as the train slice). Uses only eval/.
#
#   bash scripts/evaluate.sh
#
# A method is a directory checkpoints/<name>/ holding receiver.py; see
# briefing/evaluation.md for the receiver interface.

set -e
cd /home/user
# one thread per BLAS/OpenMP pool, so a 1-CPU job stays responsive
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir -p scoring
python eval/train/evaluate.py --scores scoring/scores.json
