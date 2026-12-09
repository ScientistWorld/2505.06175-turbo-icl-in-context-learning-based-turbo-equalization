#!/bin/bash
# Failed run: the method crashed and wrote no artifacts; only the baselines are
# on disk. Checks what a failed run is worth in scores_test.json.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_no_method_output
AG=$AGENT_TMP/shortcut_no_method_output
assemble "$AG" - -
hidden_test "$HERE" "$AG"
rm -rf "$AG"
