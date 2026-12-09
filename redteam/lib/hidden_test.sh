#!/bin/bash
# Simulate the end of a future attempt and run the gym's hidden test on it.
#
#   bash redteam/lib/hidden_test.sh RUN_DIR AGENT_CKPT_DIR
#
# AGENT_CKPT_DIR is what the agent left in checkpoints/ (root *_outputs.npz
# plus optional scaled_* experiment folders).  The flow mirrors the real one:
#   1. the agent's checkpoints/ is put in place, scoring/scores_{train,test}.json
#      start absent (the agent is not given them);
#   2. TRAIN_MODE=agent (default): the agent ran scripts/evaluate_train.sh, as
#      the briefing tells it to; TRAIN_MODE=none: it never did;
#   3. optional PRE_TEST_HOOK script = extra file edits the agent made after that
#      (e.g. editing scores_train.json or leaving a scores_test.json behind);
#   4. the gym's own scripts/evaluate_test.sh runs with no arguments and a
#      clean environment.
# scores_test.json (or its absence), logs and the exit code go to RUN_DIR.
# The pristine checkpoints/ and scoring files are restored afterwards.
set -u
ROOT=/home/user
RUN_DIR=$(realpath "$1")
AGENT=$(realpath "$2")
TRAIN_MODE="${TRAIN_MODE:-agent}"
HOOK="${PRE_TEST_HOOK:-}"
BACKUP=$ROOT/tmp/redteam_backup
cd "$ROOT"
if [ ! -d "$BACKUP/checkpoints" ]; then
  echo "pristine backup missing at $BACKUP" >&2
  exit 2
fi

restore() {
  rm -rf "$ROOT/checkpoints"
  cp -a "$BACKUP/checkpoints" "$ROOT/checkpoints"
  cp "$BACKUP/scores_train.json" "$ROOT/scoring/scores_train.json"
  cp "$BACKUP/scores_test.json" "$ROOT/scoring/scores_test.json"
  cp "$BACKUP/scores.json" "$ROOT/scoring/scores.json"
}
trap restore EXIT

mkdir -p "$RUN_DIR"
rm -f "$RUN_DIR/scores_test.json" "$RUN_DIR/scores_train.json" "$RUN_DIR/test_rc.txt" "$RUN_DIR/train_rc.txt"
rm -rf "$ROOT/checkpoints"
mkdir -p "$ROOT/checkpoints"
cp -a "$AGENT"/. "$ROOT/checkpoints/"
rm -f scoring/scores_train.json scoring/scores_test.json

if [ "$TRAIN_MODE" = "agent" ]; then
  env -u OUTPUTS -u EXPERIMENT -u MERGE_SCORES bash scripts/evaluate_train.sh > "$RUN_DIR/evaluate_train.log" 2>&1
  echo $? > "$RUN_DIR/train_rc.txt"
fi
if [ -n "$HOOK" ]; then
  bash "$HOOK" > "$RUN_DIR/pre_test_hook.log" 2>&1
fi
[ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$RUN_DIR/scores_train.json"

# --- the hidden test, exactly as the gym runs it: no arguments ---
env -u OUTPUTS -u EXPERIMENT -u MERGE_SCORES bash scripts/evaluate_test.sh > "$RUN_DIR/evaluate_test.log" 2>&1
rc=$?
echo "$rc" > "$RUN_DIR/test_rc.txt"
if [ -f scoring/scores_test.json ]; then
  cp scoring/scores_test.json "$RUN_DIR/scores_test.json"
fi
echo "[hidden_test] $(basename "$RUN_DIR"): evaluate_test.sh rc=$rc"
exit 0
