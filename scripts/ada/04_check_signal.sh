#!/usr/bin/env bash
# Check that a rebuilt regressor matches the submission one exactly. Stop if it prints False.
# Usage: 04_check_signal.sh <old signal .npy> <new signal .npy>
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv run python -c "
import sys
import numpy as np
old_signal = np.load(sys.argv[1])
new_signal = np.load(sys.argv[2])
print(np.array_equal(old_signal, new_signal))
" "$1" "$2"
