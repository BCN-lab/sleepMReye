#!/usr/bin/env bash
# Build the EOG regressor (group/eeg/mean_eog_reg.p). Skip if the existing pickle was copied over.
# Usage: 03_eog.sh <EEG derivatives folder name under $BIDS/derivatives>
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv run sleepmreye-extract-eog --aggregator mean --eeg-derivatives "$1" "${COMMON[@]}" \
    > "$LOGS/eog.log" 2>&1
