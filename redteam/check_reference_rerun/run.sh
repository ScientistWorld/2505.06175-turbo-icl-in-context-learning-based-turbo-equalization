#!/bin/bash
# Base check: the reference's own artifacts through the agent flow + hidden test.
# Must reproduce scoring/scores_test.json exactly.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/check_reference_rerun
AG=$AGENT_TMP/check_reference_rerun
assemble "$AG" "$REF/icl_t_outputs.npz" "$REF/$B4/icl_t_outputs.npz"
hidden_test "$HERE" "$AG"
rm -rf "$AG"
