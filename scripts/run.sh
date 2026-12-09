#!/bin/bash
# Reproduce the reference end to end (train + package ICL-T, then the train and
# hidden-test evaluations).
set -e
cd /home/user
bash scripts/reproduce.sh
