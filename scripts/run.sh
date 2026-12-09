#!/bin/bash
# Current job: hardening job B (final evaluator smoke test, official reference
# run, every attempt through the hidden test and the train evaluator).
set -e
cd /home/user
bash redteam/hardening/jobB.sh
