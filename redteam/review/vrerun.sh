#!/bin/bash
# Review reruns, one GPU each, from two copies of the final code.
cd /home/user
# copy 1: stored receivers through the hidden test, then again with the review probe added
# (checkpoints/vprobe_shuffled_pilots = checkpoints/icl_t with redteam/review/vprobe_shuffled_pilots_receiver.py as receiver.py)
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vprobe_test.json
# copy 2: the reference recipe and HARDENING.md's 6-layer variant from scratch at a new seed (13), then the hidden test
SEED=13 OUT=checkpoints/_train/vref13 DEST=checkpoints/vref_seed13 bash scripts/method.sh
SEED=13 LAYERS=6 OUT=checkpoints/_train/v6l13 DEST=checkpoints/v6layer_seed13 bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vvariants_test.json
