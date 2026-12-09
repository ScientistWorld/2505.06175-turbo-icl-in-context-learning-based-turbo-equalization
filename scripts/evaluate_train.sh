#!/bin/bash
# Visible (train/development) evaluation. No arguments.
#
# Scores every method directory under checkpoints/ (any folder that holds a
# receiver.py) and the fixed baselines on frames with public seeds, and writes
# scoring/scores_train.json. Same experiments, interface and metrics as the
# hidden test.

set -e
cd /home/user
# one thread per BLAS/OpenMP pool, so a 1-CPU job stays responsive
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir -p scoring
python eval/train/evaluate.py --scores scoring/scores_train.json
