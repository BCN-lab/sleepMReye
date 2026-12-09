#!/usr/bin/env bash
# Build the gaze regressors: desc "clean" (configs #1-#4, #9-#14) and unclean (#5-#8).
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv run mreyemove-signal construct --clean "${COMMON[@]}" --io-kwarg load_eog=False
uv run mreyemove-signal construct "${COMMON[@]}" --io-kwarg load_eog=False
