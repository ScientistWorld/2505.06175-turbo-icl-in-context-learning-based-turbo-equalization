#!/bin/bash
# Hardening job A: smoke test, train ICL-T models (paper settings, 2x2 and 4x4),
# setting-selection grid. Resumable.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
export JOB_START=$(date +%s)
OUT=redteam/hardening/jobA
mkdir -p "$OUT" redteam/hardening/models
nvidia-smi -L || true
python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count())"

python redteam/hardening/smoke.py > "$OUT/smoke.log" 2>&1
rc=$?
tail -n 30 "$OUT/smoke.log"
if [ $rc -ne 0 ]; then echo "SMOKE TEST FAILED"; exit 1; fi

python redteam/hardening/train_models.py --gpu 0 icl4_ref icl2_ref icl4_weak icl2_weak icl2_seed11 > "$OUT/queue0.log" 2>&1 &
P0=$!
python redteam/hardening/train_models.py --gpu 1 icl4_better icl2_better icl4_seed11 > "$OUT/queue1.log" 2>&1 &
P1=$!
sleep 120
grep -h "graph\|ms_per_step" redteam/hardening/models/*/train.log | tail -n 6
# pass 1 (baselines and brute force) while the models train, at low priority
nice -n 19 python redteam/hardening/grid.py > "$OUT/grid_pass1.log" 2>&1
echo "grid pass 1 rc=$?"
wait $P0 $P1
cat "$OUT/queue0.log" "$OUT/queue1.log"
for f in redteam/hardening/models/*/train.log; do echo "== $f"; grep -h "graph\|done\|resumed" "$f"; tail -n 1 "$f"; done
# pass 2 (trained models)
python redteam/hardening/grid.py > "$OUT/grid_pass2.log" 2>&1
echo "grid pass 2 rc=$?"
tail -n 5 "$OUT/grid_pass2.log"
