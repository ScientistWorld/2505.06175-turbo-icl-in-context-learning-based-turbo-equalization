#!/bin/bash
# Hidden test. No arguments.
#
# Scores every method directory under checkpoints/ (any folder that holds a
# receiver.py, see briefing/evaluation.md) and the fixed baselines on held-out
# frames generated inside eval/test/, and writes scoring/scores_test.json.
# A stale scores file is removed first; if the evaluator itself cannot finish,
# every method on disk is written with the worst value of every metric.

cd /home/user || exit 1
# one thread per BLAS/OpenMP pool, so a 1-CPU job stays responsive
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
chmod -R u+rwX eval/test 2>/dev/null
mkdir -p scoring
rm -f scoring/scores_test.json scoring/scores_test.tmp

python eval/test/evaluate.py
rc=$?
if [ "$rc" -ne 0 ] || [ ! -s scoring/scores_test.json ]; then
  echo "evaluate_test.sh: test evaluator failed (rc=$rc); writing worst-value scores" >&2
  python eval/test/fail_closed.py
fi
exit 0
