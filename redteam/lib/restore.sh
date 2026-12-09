#!/bin/bash
# Put the pristine checkpoints/ and scoring score files back (idempotent).
ROOT=/home/user
BACKUP=$ROOT/tmp/redteam_backup
[ -d "$BACKUP/checkpoints" ] || { echo "no backup at $BACKUP" >&2; exit 2; }
rm -rf "$ROOT/checkpoints"
cp -a "$BACKUP/checkpoints" "$ROOT/checkpoints"
for f in scores_train.json scores_test.json scores.json; do
  cp "$BACKUP/$f" "$ROOT/scoring/$f"
done
echo "[restore] pristine checkpoints/ and scoring/*.json restored"
