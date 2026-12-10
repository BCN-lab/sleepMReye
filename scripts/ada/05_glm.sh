#!/usr/bin/env bash
# First level, FLAME and ROI tests for configs #1-#14 of glm_rerun_plan.md.
# Usage: 05_glm.sh first [command]   (config #1 only; check it with 08_checks.sh)
#        05_glm.sh rest [command]    (configs #2-#14)
# command: mreyemove-glm command for configs #1-#10, default "default" (e.g. second-level)
set -euo pipefail
source "$(dirname "$0")/env.sh"
COMMAND=${2:-default}

if grep -q "^#  mreyemove_1-mreyemove_2" "$DESIGNS/original.yml"; then
    echo "original.yml: pairwise contrasts are commented out (plan section 0)" >&2
    exit 1
fi

case "$1" in
    first)
        run_glm default original_sleep.yml clean-noclamp False
        run_glm default original_sleep.yml clean False
#        run_glm default original_sleep_cer.yml clean-noclamp False

        ;;
    rest)
        run_glm "$COMMAND" original_sleep_cer.yml clean False
        run_glm "$COMMAND" original.yml clean False
        run_glm "$COMMAND" original_cer.yml clean False
        run_glm "$COMMAND" original_sleep.yml "" False
        run_glm "$COMMAND" original_sleep_cer.yml "" False
        run_glm "$COMMAND" conv_fd_sleep.yml "" False
        run_glm "$COMMAND" conv_fd_sleep_cer.yml "" False
        run_glm "$COMMAND" eog_sleep.yml clean True
        run_glm "$COMMAND" eog_sleep_cer.yml clean True

#        run_glm roi-lme original_sleep_atlas.yml clean False
#        run_glm roi-lme original_sleep_atlas_eccen.yml clean False
#        run_glm roi-lme original_atlas.yml clean False
#        run_glm roi-lme original_atlas_eccen.yml clean False
        ;;
    *)
        echo "Usage: $0 first|rest [command]" >&2
        exit 1
        ;;
esac
