#!/usr/bin/env bash
# Check that v0.0.2 with default settings rebuilds one subject's "clean" regressors exactly.
# Run after the v0.0.1 rerun and after bumping the pin to v0.0.2. Stop if any line says False.
# Usage: 06_check_v002.sh <subject, e.g. 03>
set -euo pipefail
source "$(dirname "$0")/env.sh"

if ! grep -q 'tag = "v0.0.2"' "$REPO_DIR/pyproject.toml"; then
    echo "pyproject.toml does not pin MReyeMove v0.0.2" >&2
    exit 1
fi
uv sync

signal_dir=$DERIV/sub-$1/func/eye_move
backup_dir=$LOGS/eye_move_v001_sub-$1
cp -r "$signal_dir" "$backup_dir"

uv run mreyemove-signal construct --clean --subjects "$1" "${COMMON[@]}" --io-kwarg load_eog=False \
    > "$LOGS/signal_clean_v002_sub-$1.log" 2>&1

uv run python -c "
import sys
from pathlib import Path
import numpy as np
backup_dir = Path(sys.argv[1])
signal_dir = Path(sys.argv[2])
for old_path in sorted(backup_dir.glob('*clean*.npy')):
    new_path = signal_dir / old_path.name
    print(old_path.name, np.array_equal(np.load(old_path), np.load(new_path)))
" "$backup_dir" "$signal_dir"
