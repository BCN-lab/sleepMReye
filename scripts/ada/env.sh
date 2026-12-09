#!/usr/bin/env bash
# Shared paths and the GLM runner for the GLM rerun on Ada. Sourced by the numbered scripts.

ROOT=${SLEEPMREYE_ROOT:-/research/FGB-COGPSY-BCNeuro/SleepMReye}
BIDS=$ROOT/processed_data
DERIV=$BIDS/derivatives/mreyemove
FMRIPREP=$BIDS/derivatives/fmriprep
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DESIGNS=$REPO_DIR/sleepmreye/designs
LOGS=${SLEEPMREYE_LOGS:-$HOME/sleepMReye/logs/glm_rerun}
NJOBS=${SLURM_CPUS_PER_TASK:-8}

# BOLD, confounds and anat come from --data-dir; outputs go to $BIDS/derivatives/mreyemove
COMMON=(--bids-root "$BIDS" --data-dir "$FMRIPREP" --task sleep --tr=2.1 --mrio sleepmreye)

mkdir -p "$LOGS"
cd "$REPO_DIR"

run_glm() {    # $1 command, $2 config, $3 desc-add ("" = unclean signal), $4 load_eog
    local log=$LOGS/${1}_${2%.yml}_${3:-unclean}.log
    echo "$(date '+%F %T') mreyemove-glm $1 $2 desc-add='$3' load_eog=$4 -> $log"
    uv run mreyemove-glm "$1" \
        --config "$DESIGNS/$2" \
        "${COMMON[@]}" \
        --njobs "$NJOBS" \
        --vmax 8 \
        ${3:+--desc-add "$3"} \
        --io-kwarg load_eog="$4" \
        > "$log" 2>&1
}
