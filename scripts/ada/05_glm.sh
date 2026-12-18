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
        run_glm_and_plot default original_sleep.yml clean-noclamp False plot-second-level
        run_glm_and_plot default original_sleep.yml clean False plot-second-level
#        run_glm_and_plot default original_sleep_cer.yml clean-noclamp False plot-second-level-cerebellum

        ;;
    rest)
        run_glm_and_plot "$COMMAND" original_sleep_cer.yml clean False plot-second-level-cerebellum
        run_glm_and_plot "$COMMAND" original.yml clean False plot-second-level
        run_glm_and_plot "$COMMAND" original_cer.yml clean False plot-second-level-cerebellum
        run_glm_and_plot "$COMMAND" original_sleep.yml "" False plot-second-level
        run_glm_and_plot "$COMMAND" original_sleep_cer.yml "" False plot-second-level-cerebellum
        run_glm_and_plot "$COMMAND" conv_fd_sleep.yml "" False plot-second-level
        run_glm_and_plot "$COMMAND" conv_fd_sleep_cer.yml "" False plot-second-level-cerebellum
        run_glm_and_plot "$COMMAND" eog_sleep.yml clean True plot-second-level
        run_glm_and_plot "$COMMAND" eog_sleep_cer.yml clean True plot-second-level-cerebellum

        run_glm surf-roi original_sleep_atlas.yml clean False
#        run_glm surf-roi original_sleep_atlas_eccen.yml clean False
        run_glm surf-roi original_atlas.yml clean False
#        run_glm surf-roi original_atlas_eccen.yml clean False
        ;;
    *)
        echo "Usage: $0 first|rest [command]" >&2
        exit 1
        ;;
esac
