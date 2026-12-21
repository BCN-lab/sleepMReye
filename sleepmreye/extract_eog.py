"""Per-TR EOG measures from the gradient- and BCG-corrected EEG, cached as a TSV with a JSON sidecar."""

import argparse
import json
import logging
from enum import StrEnum
from functools import partial

import mne
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

from mreyemove import enable_logging, ContextAdapter
from mreyemove.cli.common_args import add_logger_args, add_io_args, build_mrio_from_args
from mreyemove.data.mrio import MRIO

logger = logging.getLogger(__name__)

EOG_HIGHPASS_HZ = 0.1
EOG_LOWPASS_HZ = 10.0


class EogMeasure(StrEnum):
    MEAN_DIFF = "mean_diff"
    WITHIN_SD = "within_sd"
    CUMULATIVE = "cumulative"



def extract_eog(eeg_dir: Path, subject: str, run: str, subj_logger: ContextAdapter = None, l_filter: float = None, h_filter: float = None, ):
    path = Path(eeg_dir) / f"sub-{subject}" / f"sub-{subject}_task-sleep_run-{run}_eeg_desc-gacbcg_eeg.set"
    try:
        raw = mne.io.read_raw_eeglab(str(path), preload=True)
        if 'EOG' in raw.ch_names:
            raw.set_channel_types({'EOG': 'eog'})
        raw = raw.filter(l_freq=l_filter, h_freq=h_filter, picks='EOG')
    except FileNotFoundError:
        subj_logger.error("Could not find file %s ", path)
        return None
    return raw


def extract_TR_epochs(
        raw,
        picks=None,
        annotation: str = 'R128',
        offset_fraction=0.0
) -> tuple[mne.Epochs, np.array]:

    events, event_ids = mne.events_from_annotations(raw)
    r128_id = {annotation: event_ids[annotation]}
    r128_events = events[events[:, 2] == r128_id[annotation]]
    new_event_id = 999
    sfreq = raw.info['sfreq']

    # Compute shifted onsets (drop last base event: no following interval)
    onsets = r128_events[:, 0]
    win_len = np.median(np.diff(onsets))
    if offset_fraction > 0:
        shifted_onsets = onsets[:-1] + offset_fraction * win_len
    else:
        shifted_onsets = onsets
    tmax = win_len / sfreq

    # Build synthetic events at shifted onsets
    samples = shifted_onsets.astype(int)
    events_shifted = np.c_[samples,
                           np.zeros_like(samples),
                           np.full_like(samples, new_event_id, dtype=int)]

    if picks is None:
        picks = mne.pick_types(raw.info, meg=False, eeg=False, stim=False, eog=True)

    epochs = mne.Epochs(
        raw,
        events_shifted,
        event_id=new_event_id,
        tmin=0.0,
        tmax=tmax,
        picks=picks,
        baseline=None,
        preload=True
    )

    button_tap_annot = "S  1"
    if button_tap_annot not in event_ids:
        tap_counts = np.zeros(shape=(len(samples)))
        return epochs, tap_counts

    button_tap_code = event_ids[button_tap_annot]
    button_tap_samples = events[events[:, 2] == button_tap_code, 0]

    # For every sample in the BOLD triggers, sum the number of button tap samples that
    # occurred between the BOLD trigger time window
    tap_counts = np.array([
        np.sum((button_tap_samples >= s) & (button_tap_samples < s + win_len))
        for s in shifted_onsets
    ])
    tap_counts = tap_counts[epochs.selection]

    return epochs, tap_counts


def interval_measure(eog_raw: mne.io.BaseRaw, measure: EogMeasure) -> np.ndarray:
    """
    EOG movement between the slice-time-corrected snapshots of consecutive volumes.

    The snapshots sit mid-TR, so mean_diff differences the means of trigger-to-trigger epochs, while
    within_sd and cumulative summarise epochs from mid-TR to mid-TR.

    Parameters
    ----------
    eog_raw : mne.io.BaseRaw
        Filtered EEG with the EOG channel and R128 annotations.
    measure : EogMeasure
        mean_diff (absolute change in mean position), within_sd (spread of position) or cumulative
        (sum of absolute sample-to-sample changes, the path length).

    Returns
    -------
    np.ndarray
        Value k for the interval from volume k to volume k+1; one value fewer than there are volumes,
        or fewer still if the recording ends inside the last epochs.

    Raises
    ------
    ValueError
        If an epoch other than the last ones was dropped, which would misalign the values.
    """
    offset_fraction = 0.0 if measure == EogMeasure.MEAN_DIFF else 0.5
    epochs, _ = extract_TR_epochs(eog_raw, picks=["EOG"], annotation="R128", offset_fraction=offset_fraction)
    if not np.array_equal(epochs.selection, np.arange(len(epochs.selection))):
        raise ValueError(f"Epochs dropped inside the recording: {sorted(set(range(len(epochs.drop_log))) - set(epochs.selection))}")
    epoch_data = epochs.get_data()[:, 0, :]
    if measure == EogMeasure.MEAN_DIFF:
        return np.abs(np.diff(epoch_data.mean(axis=1)))
    if measure == EogMeasure.WITHIN_SD:
        return epoch_data.std(axis=1)
    return np.abs(np.diff(epoch_data, axis=1)).sum(axis=1)


def eog_regressor(run_measures: pd.DataFrame, measure: EogMeasure) -> np.ndarray:
    """
    One EOG value per volume, built like MReyeMove's between-volume change.

    The last row has no following volume, so it is dropped; the half shift averages the intervals
    before and after each volume.

    Parameters
    ----------
    run_measures : pd.DataFrame
        One run of the extracted measures, one row per volume.
    measure : EogMeasure
        Measure to build the regressor from.

    Returns
    -------
    np.ndarray
        Two values fewer than there are epochs.
    """
    interval_values = run_measures[str(measure)].to_numpy()[:-1]
    return 0.5 * (interval_values[:-1] + interval_values[1:])


def eog_measures_path(mreyemove_dir: Path, lowpass_hz: float | None) -> Path:
    """
    Cached per-TR EOG measures of every run.

    Parameters
    ----------
    mreyemove_dir : Path
        MReyeMove derivatives folder of the dataset.
    lowpass_hz : float or None
        Low-pass cutoff the measures were computed with; None for high-pass only.

    Returns
    -------
    Path
    """
    lowpass_label = "none" if lowpass_hz is None else f"{lowpass_hz:g}hz"
    return mreyemove_dir / "group" / "eeg" / f"task-sleep_desc-lowpass{lowpass_label}_eogmeasures.tsv"


def run_subject(subject: str, mrio: MRIO, eeg_dir: Path, lowpass_hz: float | None, log_level: int = logging.INFO, ) -> pd.DataFrame:
    enable_logging(level=log_level)
    subj_logger = ContextAdapter(logging.getLogger(__name__), {"ctx": {}}).with_ctx(
        subj=subject
    )

    mne.set_log_level("WARNING")

    run_dfs = []
    subj_logger.info("Running subject %s ", subject)

    for _, run, _ in mrio.iter_run_events(subject=subject, run_exclusion=False):
        raw = extract_eog(subject=subject, eeg_dir=eeg_dir, run=run, l_filter=EOG_HIGHPASS_HZ, h_filter=lowpass_hz, subj_logger=subj_logger)
        if raw is None:
            mrio.qc_logger.log(
                subject=subject,
                run=run,
                excluded=True,
                stage="eeg_read",
                no_eeg_found=True,
                desc_add=mrio.desc_add,
            )
            continue

        channel_raw = raw.copy().pick(["EOG"])
        epochs, button_taps = extract_TR_epochs(channel_raw, picks=['EOG'], annotation="R128", offset_fraction=0.0)
        # One drop-log entry per trigger, kept or not
        n_volumes = len(epochs.drop_log)

        # Row k is the interval from volume k to volume k+1; the last volume has none
        run_df = pd.DataFrame(index=range(n_volumes))
        run_df["subject"] = subject
        run_df["run"] = str(run)
        run_df["TR"] = range(n_volumes)
        for measure in EogMeasure:
            values = interval_measure(eog_raw=channel_raw, measure=measure)
            if len(values) > n_volumes - 1:
                raise ValueError(f"sub-{subject} run-{run}: {len(values)} {measure} values for {n_volumes} volumes")
            run_df[str(measure)] = pd.Series(values)
        run_df["button_tap_count"] = pd.Series(button_taps)
        run_dfs.append(run_df)

    return pd.concat(run_dfs, ignore_index=True)


def main(mrio: MRIO, eeg_dir: Path, lowpass_hz: float | None):
    subjects = mrio.subjects
    logger.info("Running EOG extractor for all subjects with low-pass = %s Hz", lowpass_hz)

    mrio_qc_path = eeg_dir / "qc"
    mrio_qc_path.mkdir(parents=True, exist_ok=True)
    mrio.qc_logger.set_path(mrio_qc_path, desc_add="eeg_extraction")
    logger.debug(mrio.qc_logger.path)

    run_func = partial(run_subject, eeg_dir=eeg_dir, mrio=mrio, lowpass_hz=lowpass_hz)
    results = Parallel(n_jobs=6)(delayed(run_func)(subject) for subject in subjects)
    measures_df = pd.concat(results, ignore_index=True)

    path = eog_measures_path(mreyemove_dir=mrio.mreyemove_dir, lowpass_hz=lowpass_hz)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Saving to %s", path)
    measures_df.to_csv(path, sep="\t", index=False)
    sidecar = {
        "Description": "EOG movement between consecutive volumes, from the gradient- and BCG-corrected EEG",
        "Task": "sleep",
        "HighPassHz": EOG_HIGHPASS_HZ,
        "LowPassHz": lowpass_hz,
        "Columns": {
            "TR": "Volume k; each row is the interval from volume k to volume k+1, NaN for the last",
            "mean_diff": "Absolute change in mean EOG from trigger epoch k to trigger epoch k+1 (V)",
            "within_sd": "SD of the EOG from trigger k + 0.5 TR to trigger k + 1.5 TR (V)",
            "cumulative": "Sum of absolute sample-to-sample EOG changes"
                          " from trigger k + 0.5 TR to trigger k + 1.5 TR (V)",
            "button_tap_count": "Button taps from trigger k to trigger k+1",
        },
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))


def cli_main():
    parser = argparse.ArgumentParser(
        prog="sleepmreye-extract-eog", description="Extract EOG signals."
    )

    parser.add_argument(
        "--lowpass",
        help="Low-pass cutoff in Hz",
        type=float,
        default=EOG_LOWPASS_HZ,
    )

    parser.add_argument(
        "--no-lowpass",
        help="High-pass only, for comparison with the low-passed measures",
        action="store_true",
    )

    parser.add_argument(
        "--eeg-derivatives",
        help="Path containing EEG signals of all subjects",
        required=True,
    )

    add_logger_args(parser)
    add_io_args(parser)

    args = parser.parse_args()

    enable_logging(level=args.log_level)

    if hasattr(args, "io_kwarg"):
        args.io_kwarg.append("load_eog=False")
    else:
        args.io_kwarg = ["load_eog=False"]
    args.load_signal = False

    mrio = build_mrio_from_args(args)

    eeg_dir = mrio.bids_root / "derivatives" / args.eeg_derivatives
    if not eeg_dir.exists():
        raise ValueError(f"Could not find EEG directory {eeg_dir}")

    lowpass_hz = None if args.no_lowpass else args.lowpass
    main(mrio=mrio, eeg_dir=eeg_dir, lowpass_hz=lowpass_hz)
