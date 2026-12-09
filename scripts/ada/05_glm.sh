#!/usr/bin/env bash
# First level, FLAME and ROI tests for configs #1-#14 of glm_rerun_plan.md.
# Usage: 05_glm.sh first   (config #1 only; check it with 08_checks.sh)
#        05_glm.sh rest    (configs #2-#14)
set -euo pipefail
source "$(dirname "$0")/env.sh"

if grep -q "^#  mreyemove_1-mreyemove_2" "$DESIGNS/original.yml"; then
    echo "original.yml: pairwise contrasts are commented out (plan section 0)" >&2
    exit 1
fi

case "$1" in
    first)
        run_glm default original_sleep.yml clean False
        ;;
    rest)
        run_glm default original_sleep_cer.yml clean False
        run_glm default original.yml clean False
        run_glm default original_cer.yml clean False
        run_glm default original_sleep.yml "" False
        run_glm default original_sleep_cer.yml "" False
        run_glm default conv_fd_sleep.yml "" False
        run_glm default conv_fd_sleep_cer.yml "" False
        run_glm default eog_sleep.yml clean True
        run_glm default eog_sleep_cer.yml clean True

        run_glm roi-lme original_sleep_atlas.yml clean False
        run_glm roi-lme original_sleep_atlas_eccen.yml clean False
        run_glm roi-lme original_atlas.yml clean False
        run_glm roi-lme original_atlas_eccen.yml clean False
        ;;
    *)
        echo "Usage: $0 first|rest" >&2
        exit 1
        ;;
esac
