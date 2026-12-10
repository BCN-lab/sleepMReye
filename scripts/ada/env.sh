#!/usr/bin/env bash
# Shared paths and the GLM runner for the GLM rerun on Ada. Sourced by the numbered scripts.

ROOT=${SLEEPMREYE_ROOT:-/research/FGB-COGPSY-BCNeuro/SleepMReye}
BIDS=$ROOT/processed_data
DERIV=$BIDS/derivatives/mreyemove
FMRIPREP=$BIDS/derivatives/fmriprep
REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DESIGNS=$REPO_DIR/sleepmreye/designs
# Start marker for the checks in 08_checks.sh
RERUN_MARKER=$REPO_DIR/logs/.rerun_start
NJOBS=${SLURM_CPUS_PER_TASK:-8}

# BOLD, confounds and anat come from --data-dir; outputs go to $BIDS/derivatives/mreyemove
COMMON=(--bids-root "$BIDS" --data-dir "$FMRIPREP" --task sleep --tr=2.1 --mrio sleepmreye)

# FSL's env goes LAST on PATH: put first, its own Python shadows the uv venv's.
# FSL for the group level: flameo and Text2Vest.
module load fsl/6.0.5.2
if ! command -v flameo >/dev/null || ! command -v Text2Vest >/dev/null; then
    echo "ERROR: flameo or Text2Vest not found after 'module load fsl/6.0.5.2'." >&2
    exit 1
fi

mkdir -p "$(dirname "$RERUN_MARKER")"
cd "$REPO_DIR"

run_glm() {    # $1 command, $2 config, $3 desc-add ("" = unclean signal), $4 load_eog
    echo "$(date '+%F %T') mreyemove-glm $1 $2 desc-add='$3' load_eog=$4"
    uv run mreyemove-glm "$1" \
        --config "$DESIGNS/$2" \
        "${COMMON[@]}" \
        --njobs "$NJOBS" \
        --vmax 8 \
        ${3:+--desc-add "$3"} \
        --io-kwarg load_eog="$4"
}

run_glm_and_plot() {    # run_glm $1-$4, then plot the group level with $5 (plot-second-level[-cerebellum])
    run_glm "$1" "$2" "$3" "$4"
    if [[ "$1" == default || "$1" == second-level ]]; then
        run_glm "$5" "$2" "$3" "$4"
    fi
}
