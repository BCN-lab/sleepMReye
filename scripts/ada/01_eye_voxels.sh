#!/usr/bin/env bash
# Extract and clean the eye voxels. Skip if $DERIV/sub-*/func/eye_voxels/ already exists.
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv run mreyemove-preprocess default "${COMMON[@]}" --no-load-signal --io-kwarg load_eog=False \
    > "$LOGS/preprocess.log" 2>&1
