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
mkdir -p scoring
python eval/train/evaluate.py --scores scoring/scores.json
