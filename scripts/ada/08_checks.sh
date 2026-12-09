#!/usr/bin/env bash
# Checks after the GLM runs: group n, writes outside derivatives/mreyemove, sub-11 NREM2 maps.
set -euo pipefail
source "$(dirname "$0")/env.sh"

echo "== Group n per contrast and desc (compare with glm_rerun_plan.md step 1)"
for directory in "$DERIV"/group/func/glm_brain/*/; do
    if [ -f "$directory/design.mat" ]; then
        echo "$(awk '/NumPoints/ {print $2}' "$directory/design.mat") $(basename "$directory")"
    fi
done | sort -k2

echo "== Files written outside derivatives/mreyemove (expect none)"
find "$BIDS" -newer "$LOGS/.rerun_start" -type f -not -path "*/derivatives/mreyemove/*" | head

echo "== sub-11 NREM2 subject maps (expect none)"
ls "$DERIV/sub-11/func/glm_brain" | grep -E "contrast-mreyemove_(2|1-mreyemove_2|W-mreyemove_2)-" || true
