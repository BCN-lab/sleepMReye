#!/usr/bin/env bash
# Build the gaze regressors: "clean" (configs #1-#4, #9-#14), unclean (#5-#8) and
# "clean-noclamp" (07_noclamp.sh). --no-clamp needs the MReyeMove pin at v0.0.2.
set -euo pipefail
source "$(dirname "$0")/env.sh"

#uv run mreyemove-signal construct --clean "${COMMON[@]}" --io-kwarg load_eog=False
#uv run mreyemove-signal construct "${COMMON[@]}" --io-kwarg load_eog=False
uv run mreyemove-signal construct --clean --no-clamp "${COMMON[@]}" --io-kwarg load_eog=False
