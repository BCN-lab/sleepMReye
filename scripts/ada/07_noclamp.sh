#!/usr/bin/env bash
# GLMs on the unclamped gaze regressor built by 02_signals.sh (R2.7).
set -euo pipefail
source "$(dirname "$0")/env.sh"

run_glm default original_sleep.yml clean-noclamp False
#run_glm default original_sleep_cer.yml clean-noclamp False
