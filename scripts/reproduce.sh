#!/bin/bash
# Reproduce the reference end to end: train + package ICL-T, then score it and
# the fixed baselines on the visible frames and on the hidden test.
#
#   bash scripts/reproduce.sh

set -e
cd /home/user
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
