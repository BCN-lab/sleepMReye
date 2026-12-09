#!/usr/bin/env bash
# Unclamped gaze regressor and GLM (R2.7). Needs the MReyeMove pin at v0.0.2.
# Run 06_check_v002.sh first.
set -euo pipefail
source "$(dirname "$0")/env.sh"

if ! grep -q 'tag = "v0.0.2"' "$REPO_DIR/pyproject.toml"; then
    echo "pyproject.toml does not pin MReyeMove v0.0.2" >&2
    exit 1
fi
uv sync

uv run mreyemove-signal construct --clean --no-clamp "${COMMON[@]}" --io-kwarg load_eog=False \
    > "$LOGS/signal_clean-noclamp.log" 2>&1

run_glm default original_sleep.yml clean-noclamp False
run_glm default original_sleep_cer.yml clean-noclamp False
