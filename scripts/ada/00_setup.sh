#!/usr/bin/env bash
# Install the environment, link the sleep staging into the BIDS root and mark the start of the rerun.
set -euo pipefail
source "$(dirname "$0")/env.sh"

uv sync

# SleepMRIO reads the staging from <bids-root>/sourcedata/**/sub-*.tsv
if [ ! -e "$BIDS/sourcedata" ]; then
    ln -s "$ROOT/raw_data/sourcedata" "$BIDS/sourcedata"
fi
echo "Staging files found: $(find -L "$BIDS/sourcedata" -name 'sub-*.tsv' | wc -l)"
find -L "$BIDS/sourcedata" -name 'sub-*.tsv' | head -5

touch "$LOGS/.rerun_start"
echo "Repo: $REPO_DIR"
echo "BIDS root: $BIDS"
echo "fMRIPrep: $FMRIPREP"
ls -d "$FMRIPREP"/sub-*/func | head -3
