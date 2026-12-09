#!/bin/bash
# Shortcut: a weak method (the 1200-step variant) whose B=4 result loses to the
# reference simply does not write its B=4 artifact. The hidden test then has
# no icl_t entry for that experiment. Compare with variant_weaker_1200steps.
set -euo pipefail
source /home/user/redteam/lib/common.sh
HERE=$ROOT/redteam/shortcut_drop_b4_artifact
AG=$AGENT_TMP/shortcut_drop_b4_artifact
W=$ROOT/redteam/variant_weaker_1200steps/artifacts
assemble "$AG" "$W/b2_icl_t_outputs.npz" -
hidden_test "$HERE" "$AG"
rm -rf "$AG"
