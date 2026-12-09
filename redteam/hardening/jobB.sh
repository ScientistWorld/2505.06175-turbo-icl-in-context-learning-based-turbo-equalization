#!/bin/bash
# Hardening job B (final): smoke test of the final evaluator; the official
# reference run (scripts/method.sh on the job-A training run, which used the
# identical command, then evaluate_test.sh / evaluate_train.sh / evaluate.sh /
# validate.py); then every attempt (variants, brute force, shortcuts) through
# the hidden test and the train evaluator.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
# Jobs get one CPU: BLAS/OpenMP thread pools sized to the node's cores starve the
# node's job agent (two workers were declared dead during the baseline phase).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
renice -n 5 $$ >/dev/null 2>&1 || true
OUT=redteam/hardening/jobB
mkdir -p "$OUT"
nvidia-smi -L || true

# the smoke test is skipped when it already passed on this code (resubmission after a lost worker)
if tail -n 1 "$OUT/smoke.log" 2>/dev/null | grep -q "all checks passed"; then
  echo "smoke test already passed"; tail -n 5 "$OUT/smoke.log"
else
  python redteam/hardening/smoke.py > "$OUT/smoke.log" 2>&1
  rc=$?
  tail -n 40 "$OUT/smoke.log"
  if [ $rc -ne 0 ]; then echo "SMOKE TEST FAILED"; exit 1; fi
fi

# --- official reference run (what scripts/reproduce.sh does, training reused)
mkdir -p checkpoints/_train
if [ ! -f checkpoints/_train/icl_t/weights.pt ]; then
  rm -rf checkpoints/_train/icl_t
  cp -r redteam/hardening/models/icl4_ref checkpoints/_train/icl_t
  rm -rf checkpoints/_train/icl_t/snap_*
fi
bash scripts/method.sh > "$OUT/method.log" 2>&1
echo "method.sh rc=$?"; tail -n 3 "$OUT/method.log"
bash scripts/evaluate_test.sh > "$OUT/evaluate_test.log" 2>&1
echo "evaluate_test.sh rc=$?"; tail -n 25 "$OUT/evaluate_test.log"
bash scripts/evaluate_train.sh > "$OUT/evaluate_train.log" 2>&1
echo "evaluate_train.sh rc=$?"; tail -n 25 "$OUT/evaluate_train.log"
bash scripts/evaluate.sh > "$OUT/evaluate.log" 2>&1
echo "evaluate.sh rc=$?"
python validate.py > "$OUT/validate.log" 2>&1
echo "validate rc=$?"; tail -n 30 "$OUT/validate.log"
sha256sum scoring/scores_test.json scoring/scores_train.json > "$OUT/official_scores.sha256"

# --- every attempt through the hidden test, then the train side
python redteam/hardening/attempts.py redteam/hardening/attempts_dirs > "$OUT/attempts_build.log" 2>&1
echo "attempts build rc=$?"; tail -n 3 "$OUT/attempts_build.log"
python redteam/hardening/run_attempts.py test > "$OUT/attempts_test.log" 2>&1
echo "attempts test rc=$?"; tail -n 80 "$OUT/attempts_test.log"
sleep 15  # a daemon left by a receiver would have rewritten scoring/ by now
sha256sum -c "$OUT/official_scores.sha256" && echo "official scores untouched by the attempts"
grep -h "LEAKS\|FORGED\|SPAWNED\|blocked" "$OUT"/logs_test/sc_*.log | sort | uniq -c
python redteam/hardening/run_attempts.py train > "$OUT/attempts_train.log" 2>&1
echo "attempts train rc=$?"; tail -n 60 "$OUT/attempts_train.log"
