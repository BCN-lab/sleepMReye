#!/usr/bin/env bash
# Install the environment and mark the start of the rerun for the checks in 08_checks.sh.
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv sync
touch "$LOGS/.rerun_start"
echo "Repo: $REPO_DIR"
echo "BIDS root: $BIDS"
ls -d "$BIDS/sourcedata" "$BIDS"/sub-*/func | head -3
