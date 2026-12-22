"""Eye-signal measures per sleep state and the within-participant block permutation test of 2c."""

import logging
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control, median_abs_deviation, wasserstein_distance, wilcoxon

from sleepmreye.sleep_mrio import SleepMRIO

logger = logging.getLogger(__name__)

Block = tuple[np.ndarray, str]

VOLUME_COLUMNS = ["subject", "run", "TR", "state", *SleepMRIO.MASK_COLS]
# States whose volumes set a participant's MAD (N3 is not analysed)
MAD_STATES = ("W", "1", "2")


class Measure(StrEnum):
    WASSERSTEIN = "wasserstein"
    MEDIAN = "median"
    MAD = "mad"
    FRACTION_ABOVE_MAD = "fraction_above_mad"
    EVENT_RATE = "event_rate"
    EVENT_DURATION = "event_duration"


def volume_table(
    mrio: SleepMRIO, signal_columns: list[str], confound_names: list[str] | None = None
) -> pd.DataFrame:
    """
    One row per volume of every included run, for caching.

    Parameters
    ----------
    mrio : SleepMRIO
        Dataset with events loaded.
    signal_columns : list of str
        Per-volume signals to keep, e.g. ``["mreyemove"]`` or ``["mreyemove", "eog"]``.
    confound_names : list of str or None
        fMRIPrep confounds to add, trimmed like the events.

    Returns
    -------
    pd.DataFrame
        Subject, run, TR, state label, the boolean state masks, the signals and confounds.
    """
    run_dfs = []
    for subject, run, run_df in mrio.iter_run_events(run_exclusion=True):
        run_volumes = run_df[VOLUME_COLUMNS + signal_columns].reset_index(drop=True)
        if confound_names is not None:
            confounds = mrio.load_confounds(
                subject=subject, run=run, confound_names=confound_names
            ).reset_index(drop=True)
            if len(confounds) != len(run_volumes):
                raise ValueError(
                    f"sub-{subject} run-{run}: {len(confounds)} confound rows, {len(run_volumes)} volumes"
                )
            run_volumes = pd.concat([run_volumes, confounds], axis=1)
        run_dfs.append(run_volumes)
    return pd.concat(run_dfs, ignore_index=True)


def create_blocks(arr: np.ndarray, trim: int) -> list[np.ndarray]:
    """
    Contiguous non-NaN blocks of an array, as in 2c.

    Parameters
    ----------
    arr : np.ndarray
        Run signal with the volumes outside the state set to NaN.
    trim : int
        Volumes dropped at each block edge.

    Returns
    -------
    """
    valid = ~np.isnan(arr)
    changes = np.diff(valid.astype(int))
    block_starts = np.where(changes == 1)[0] + 1
    block_ends = np.where(changes == -1)[0] + 1

    # Handle edge cases where array starts/ends with valid values
    if valid[0]:
        block_starts = np.concatenate([[0], block_starts])
    if valid[-1]:
        block_ends = np.concatenate([block_ends, [len(arr)]])

    blocks = [
        arr[start + trim : end - trim]
        for start, end in zip(block_starts, block_ends)
        if (end - trim) - (start + trim) > 0
    ]
    return blocks


def subject_blocks(
    volume_df: pd.DataFrame, signal_column: str, states: list[str], trim: int = 0
) -> dict[str, list[Block]]:
    """
    Contiguous state blocks per participant, pooled over runs.

    Parameters
    ----------
    volume_df : pd.DataFrame
        Output of `volume_table`.
    signal_column : str
        Signal to split.
    states : list of str
        State mask columns, e.g. ``["W", "1", "2", "S"]``.
    trim : int
        Volumes dropped at each block edge.

    Returns
    -------
    dict of str to list of (np.ndarray, str)
        Blocks and their state label per participant.
    """
    blocks_per_subject = {}
    for (subject, _), run_df in volume_df.groupby(["subject", "run"], sort=False):
        eye_signal = run_df[signal_column].to_numpy(dtype=float)
        for state in states:
            state_mask = run_df[state].to_numpy(dtype=bool)
            state_signal = np.full_like(eye_signal, np.nan)
            state_signal[state_mask] = eye_signal[state_mask]
            for block in create_blocks(state_signal, trim=trim):
                blocks_per_subject.setdefault(subject, []).append((block, state))
    return blocks_per_subject


def subject_mad(blocks: list[Block], states: tuple[str, ...] = MAD_STATES) -> float:
    """
    Median absolute deviation of a participant's signal, pooled over states and runs.

    Parameters
    ----------
    blocks : list of (np.ndarray, str)
        The participant's blocks.
    states : tuple of str
        States whose volumes are pooled.

    Returns
    -------
    float
    """
    pooled = np.concatenate([block for block, label in blocks if label in states])
    return float(median_abs_deviation(pooled))


def signal_summary(
    subject_blocks: dict[str, list[Block]], states: list[str]
) -> pd.DataFrame:
    """
    Clamped-zero volumes and medians per participant and state, to check the MAD measures.

    Parameters
    ----------
    subject_blocks : dict of str to list of (np.ndarray, str)
        Output of `subject_blocks`.
    states : list of str

    Returns
    -------
    pd.DataFrame
        One row per participant and state: subject, state, n_volumes, n_zero,
        fraction_zero, median, subject_mad.
    """
    rows = []
    for subject, blocks in subject_blocks.items():
        mad = subject_mad(blocks)
        for state in states:
            state_blocks = [block for block, label in blocks if label == state]
            if len(state_blocks) == 0:
                continue
            values = np.concatenate(state_blocks)
            row = {}
            row["subject"] = subject
            row["state"] = state
            row["n_volumes"] = len(values)
            row["n_zero"] = int(np.sum(values == 0))
            row["fraction_zero"] = np.mean(values == 0)
            row["median"] = np.median(values)
            row["subject_mad"] = mad
            rows.append(row)
    return pd.DataFrame(rows)


def fraction_above_mad(
    state_blocks: list[np.ndarray], mad: float, n_mads: float
) -> float:
    """
    Fraction of a state's volumes more than ``n_mads`` MADs above the state's median.

    Parameters
    ----------
    state_blocks : list of np.ndarray
    mad : float
        The participant's MAD (`subject_mad`).
    n_mads : float

    Returns
    -------
    float
    """
    values = np.concatenate(state_blocks)
    return float(np.mean(values - np.median(values) > n_mads * mad))


def envelope(block: np.ndarray, window: int) -> np.ndarray:
    """
    Centred rolling mean of one block, as in PsEYEchedelic; partial windows at the block edges.

    Parameters
    ----------
    block : np.ndarray
    window : int
        Window length in volumes.

    Returns
    -------
    np.ndarray
    """
    return (
        pd.Series(block)
        .rolling(window, center=True, min_periods=window // 2 + 1)
        .mean()
        .to_numpy()
    )


def envelope_blocks(blocks: list[Block], window: int) -> list[Block]:
    """
    Envelope of each block, computed within blocks so states and runs never mix.

    Parameters
    ----------
    blocks : list of (np.ndarray, str)
    window : int
        Window length in volumes.

    Returns
    -------
    list of (np.ndarray, str)
    """
    return [(envelope(block=block, window=window), label) for block, label in blocks]


def detect_events(block: np.ndarray, threshold: float) -> list[tuple[int, bool]]:
    """
    Runs of consecutive volumes above threshold within one block.

    Parameters
    ----------
    block : np.ndarray
    threshold : float

    Returns
    -------
    list of (int, bool)
        Length in volumes, and whether a block edge cuts the event off.
    """
    above = block > threshold
    changes = np.diff(above.astype(int))
    onsets = np.where(changes == 1)[0] + 1
    ends = np.where(changes == -1)[0] + 1

    # Events that start or end at a block edge
    if above[0]:
        onsets = np.concatenate([[0], onsets])
    if above[-1]:
        ends = np.concatenate([ends, [len(block)]])

    return [
        (int(end - onset), bool(onset == 0 or end == len(block)))
        for onset, end in zip(onsets, ends)
    ]


def state_events(
    state_blocks: list[np.ndarray], mad: float, n_mads: float
) -> list[tuple[int, bool]]:
    """
    Events in all of a state's blocks, thresholded at the state's median plus ``n_mads`` MADs.

    Parameters
    ----------
    state_blocks : list of np.ndarray
    mad : float
        The participant's MAD (`subject_mad`).
    n_mads : float

    Returns
    -------
    list of (int, bool)
        `detect_events` output, pooled over blocks.
    """
    threshold = np.median(np.concatenate(state_blocks)) + n_mads * mad
    return [
        event
        for block in state_blocks
        for event in detect_events(block=block, threshold=threshold)
    ]


def event_rate(
    state_blocks: list[np.ndarray], mad: float, n_mads: float, tr: float
) -> float:
    """Events per minute spent in the state."""
    events = state_events(state_blocks=state_blocks, mad=mad, n_mads=n_mads)
    n_minutes = sum(len(block) for block in state_blocks) * tr / 60
    return len(events) / n_minutes


def event_duration(
    state_blocks: list[np.ndarray], mad: float, n_mads: float, tr: float
) -> float:
    """Mean duration in seconds of events that no block edge cuts off; NaN without any."""
    events = state_events(state_blocks=state_blocks, mad=mad, n_mads=n_mads)
    lengths = [length for length, cut_off in events if not cut_off]
    if len(lengths) == 0:
        return np.nan
    return float(np.mean(lengths) * tr)


def time_shuffled_event_duration(
    state_blocks: list[np.ndarray],
    mad: float,
    n_mads: float,
    tr: float,
    n_shuffles: int,
    rng: np.random.Generator,
) -> float:
    """
    Mean `event_duration` after shuffling volumes within each block.

    Keeps the state's distribution and block lengths but removes temporal order, so it is the
    duration expected from the state's spread alone.

    Parameters
    ----------
    state_blocks : list of np.ndarray
    mad : float
        The participant's MAD (`subject_mad`).
    n_mads : float
    tr : float
    n_shuffles : int
    rng : np.random.Generator

    Returns
    -------
    float
        NaN if no shuffle has a complete event.
    """
    shuffled_durations = []
    for _ in range(n_shuffles):
        shuffled_blocks = [rng.permutation(block) for block in state_blocks]
        shuffled_durations.append(
            event_duration(state_blocks=shuffled_blocks, mad=mad, n_mads=n_mads, tr=tr)
        )
    if np.all(np.isnan(shuffled_durations)):
        return np.nan
    return float(np.nanmean(shuffled_durations))


def state_autocorrelation(state_blocks: list[np.ndarray], lag: int) -> float:
    """
    Autocorrelation at ``lag`` volumes around the state's median, pooled over blocks.

    Pairs never span two blocks.

    Parameters
    ----------
    state_blocks : list of np.ndarray
    lag : int

    Returns
    -------
    float
    """
    centred_blocks = [
        block - np.median(np.concatenate(state_blocks)) for block in state_blocks
    ]
    lagged_products = sum(
        np.sum(block[:-lag] * block[lag:])
        for block in centred_blocks
        if len(block) > lag
    )
    squares = sum(np.sum(block**2) for block in centred_blocks)
    return float(lagged_products / squares)


def permute_labels(blocks: list[Block], rng: np.random.Generator) -> list[Block]:
    labels = [label for _, label in blocks]
    rng.shuffle(labels)
    return [(block, label) for (block, _), label in zip(blocks, labels)]


def compute_statistic(
    blocks: list[Block],
    measure: Measure,
    first_state: str,
    second_state: str,
    mad: float,
    n_mads: float,
    tr: float,
) -> float:
    """
    Difference in a measure between two states, first minus second, as in 2c.

    Parameters
    ----------
    blocks : list of (np.ndarray, str)
        The participant's blocks of the two states.
    measure : Measure
    first_state, second_state : str
    mad : float
        The participant's MAD (`subject_mad`).
    n_mads : float
        Threshold for the MAD and event measures.
    tr : float
        Repetition time in seconds.

    Returns
    -------
    float
        For `Measure.WASSERSTEIN`, the (unsigned) distance between the two states' distributions.
    """
    first_blocks = [block for block, label in blocks if label == first_state]
    second_blocks = [block for block, label in blocks if label == second_state]
    if measure == Measure.WASSERSTEIN:
        return wasserstein_distance(
            np.concatenate(first_blocks), np.concatenate(second_blocks)
        )
    elif measure == Measure.MEDIAN:
        return np.median(np.concatenate(first_blocks)) - np.median(
            np.concatenate(second_blocks)
        )
    elif measure == Measure.MAD:
        return median_abs_deviation(
            np.concatenate(first_blocks)
        ) - median_abs_deviation(np.concatenate(second_blocks))
    elif measure == Measure.FRACTION_ABOVE_MAD:
        return fraction_above_mad(
            state_blocks=first_blocks, mad=mad, n_mads=n_mads
        ) - fraction_above_mad(state_blocks=second_blocks, mad=mad, n_mads=n_mads)
    elif measure == Measure.EVENT_RATE:
        return event_rate(
            state_blocks=first_blocks, mad=mad, n_mads=n_mads, tr=tr
        ) - event_rate(state_blocks=second_blocks, mad=mad, n_mads=n_mads, tr=tr)
    elif measure == Measure.EVENT_DURATION:
        return event_duration(
            state_blocks=first_blocks, mad=mad, n_mads=n_mads, tr=tr
        ) - event_duration(state_blocks=second_blocks, mad=mad, n_mads=n_mads, tr=tr)
    else:
        raise ValueError(f"Unknown measure {measure}")


def subject_permutation_test(
    blocks: list[Block],
    measure: Measure,
    first_state: str,
    second_state: str,
    n_mads: float,
    tr: float,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """
    Observed difference and pseudo z-score for one participant, as in 2c.

    Parameters
    ----------
    blocks : list of (np.ndarray, str)
        The participant's blocks.
    measure : Measure
    first_state, second_state : str
    n_mads : float
    tr : float
    n_permutations : int
    rng : np.random.Generator

    Returns
    -------
    observed : float
    pseudo_z : float
    """
    pair_blocks = [
        (block, label)
        for block, label in blocks
        if label in (first_state, second_state)
    ]
    mad = subject_mad(blocks)

    subj_null_distribution = []
    for _ in range(n_permutations):
        subj_null_distribution.append(
            compute_statistic(
                blocks=permute_labels(blocks=pair_blocks, rng=rng),
                measure=measure,
                first_state=first_state,
                second_state=second_state,
                mad=mad,
                n_mads=n_mads,
                tr=tr,
            )
        )
    shuffled_mean = np.nanmean(subj_null_distribution)
    shuffled_std = np.nanstd(subj_null_distribution)
    observed = compute_statistic(
        blocks=pair_blocks,
        measure=measure,
        first_state=first_state,
        second_state=second_state,
        mad=mad,
        n_mads=n_mads,
        tr=tr,
    )
    return observed, (observed - shuffled_mean) / shuffled_std


def permutation_test(
    subject_blocks: dict[str, list[Block]],
    measure: Measure,
    first_state: str,
    second_state: str,
    n_mads: float,
    tr: float,
    n_permutations: int,
    seed: int,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Pseudo z-score per participant from shuffling state labels across their blocks, as in 2c.

    Participants run in parallel, each with its own generator spawned from ``seed``.

    Parameters
    ----------
    subject_blocks : dict of str to list of (np.ndarray, str)
        Output of `subject_blocks`.
    measure : Measure
    first_state, second_state : str
    n_mads : float
    tr : float
    n_permutations : int
    seed : int
    n_jobs : int
        Parallel workers (joblib); -1 uses all cores.

    Returns
    -------
    pd.DataFrame
        One row per participant with both states: subject, observed, pseudo_z.
    """
    subjects = [
        subject
        for subject, blocks in subject_blocks.items()
        if {first_state, second_state} <= {label for _, label in blocks}
    ]
    subject_seeds = np.random.SeedSequence(seed).spawn(len(subjects))
    results = Parallel(n_jobs=n_jobs)(
        delayed(subject_permutation_test)(
            blocks=subject_blocks[subject],
            measure=measure,
            first_state=first_state,
            second_state=second_state,
            n_mads=n_mads,
            tr=tr,
            n_permutations=n_permutations,
            rng=np.random.default_rng(subject_seed),
        )
        for subject, subject_seed in zip(subjects, subject_seeds)
    )

    rows = []
    for subject, (observed, pseudo_z) in zip(subjects, results):
        row = {}
        row["subject"] = subject
        row["observed"] = observed
        row["pseudo_z"] = pseudo_z
        rows.append(row)
    return pd.DataFrame(rows)


# Every cached permutation table holds all pairs, so the Wake/Sleep and stage figures share it
STATE_PAIRS = [("W", "S"), ("W", "1"), ("W", "2"), ("1", "2")]


def cached_permutation_tests(
    path: Path,
    subject_blocks: dict[str, list[Block]],
    measures: list[Measure],
    n_mads: float,
    tr: float,
    n_permutations: int,
    seed: int,
) -> pd.DataFrame:
    """
    `permutation_test` for every measure and pair in `STATE_PAIRS`, read from ``path`` if cached.

    Parameters
    ----------
    path : Path
        Cache TSV.
    subject_blocks : dict of str to list of (np.ndarray, str)
        Output of `subject_blocks`, with every state in `STATE_PAIRS` and `MAD_STATES`.
    measures : list of Measure
    n_mads : float
    tr : float
    n_permutations : int
    seed : int

    Returns
    -------
    pd.DataFrame
        One row per measure, pair and participant: measure, first_state, second_state, subject,
        observed, pseudo_z.
    """
    if path.exists():
        return pd.read_csv(
            path,
            sep="\t",
            dtype={"subject": str, "first_state": str, "second_state": str},
        )
    pair_dfs = []
    for measure in measures:
        for first_state, second_state in STATE_PAIRS:
            pair_df = permutation_test(
                subject_blocks=subject_blocks,
                measure=measure,
                first_state=first_state,
                second_state=second_state,
                n_mads=n_mads,
                tr=tr,
                n_permutations=n_permutations,
                seed=seed,
            )
            pair_df.insert(0, "measure", str(measure))
            pair_df.insert(1, "first_state", first_state)
            pair_df.insert(2, "second_state", second_state)
            pair_dfs.append(pair_df)
    subject_df = pd.concat(pair_dfs, ignore_index=True)
    subject_df.to_csv(path, sep="\t", index=False)
    return subject_df


QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
FRACTION_ZERO = "fraction_zero"


def quantile_differences(
    blocks: list[Block],
    first_state: str,
    second_state: str,
    quantiles: tuple[float, ...],
) -> np.ndarray:
    """
    Each quantile of the first state minus the second's, then their difference in clamped (zero) volumes.

    Parameters
    ----------
    blocks : list of (np.ndarray, str)
        The participant's blocks of the two states.
    first_state, second_state : str
    quantiles : tuple of float

    Returns
    -------
    np.ndarray
        One value per quantile, then the difference in the fraction of zeros.
    """
    first_values = np.concatenate(
        [block for block, label in blocks if label == first_state]
    )
    second_values = np.concatenate(
        [block for block, label in blocks if label == second_state]
    )
    quantile_difference = np.quantile(first_values, quantiles) - np.quantile(
        second_values, quantiles
    )
    zero_difference = np.mean(first_values == 0) - np.mean(second_values == 0)
    return np.append(quantile_difference, zero_difference)


def subject_quantile_test(
    blocks: list[Block],
    first_state: str,
    second_state: str,
    quantiles: tuple[float, ...],
    n_permutations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Pseudo z-scores of every quantile difference for one participant, from one set of block permutations.

    The signed pseudo z tests a shift in one direction; the absolute one compares |difference| with the
    shuffled |difference|, so like the Wasserstein distance it counts differences in either direction.

    Parameters
    ----------
    blocks : list of (np.ndarray, str)
        The participant's blocks.
    first_state, second_state : str
    quantiles : tuple of float
    n_permutations : int
    rng : np.random.Generator

    Returns
    -------
    pd.DataFrame
        One row per quantile and the zero fraction: statistic, observed, pseudo_z, absolute_pseudo_z.
    """
    pair_blocks = [
        (block, label)
        for block, label in blocks
        if label in (first_state, second_state)
    ]
    null_differences = np.array(
        [
            quantile_differences(
                blocks=permute_labels(blocks=pair_blocks, rng=rng),
                first_state=first_state,
                second_state=second_state,
                quantiles=quantiles,
            )
            for _ in range(n_permutations)
        ]
    )
    observed = quantile_differences(
        blocks=pair_blocks,
        first_state=first_state,
        second_state=second_state,
        quantiles=quantiles,
    )
    # A statistic that never varies under shuffling (e.g. a quantile that is always 0) gives NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        pseudo_z = (observed - np.mean(null_differences, axis=0)) / np.std(
            null_differences, axis=0
        )
        absolute_null = np.abs(null_differences)
        absolute_pseudo_z = (
            np.abs(observed) - np.mean(absolute_null, axis=0)
        ) / np.std(absolute_null, axis=0)
    statistics = [f"q{quantile:g}" for quantile in quantiles] + [FRACTION_ZERO]
    return pd.DataFrame(
        {
            "statistic": statistics,
            "observed": observed,
            "pseudo_z": pseudo_z,
            "absolute_pseudo_z": absolute_pseudo_z,
        }
    )


def quantile_permutation_test(
    subject_blocks: dict[str, list[Block]],
    first_state: str,
    second_state: str,
    quantiles: tuple[float, ...],
    n_permutations: int,
    seed: int,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    `subject_quantile_test` for every participant with both states, as `permutation_test`.

    Parameters
    ----------
    subject_blocks : dict of str to list of (np.ndarray, str)
        Output of `subject_blocks`.
    first_state, second_state : str
    quantiles : tuple of float
    n_permutations : int
    seed : int
    n_jobs : int
        Parallel workers (joblib); -1 uses all cores.

    Returns
    -------
    pd.DataFrame
        One row per participant and statistic: subject, statistic, observed, pseudo_z, absolute_pseudo_z.
    """
    subjects = [
        subject
        for subject, blocks in subject_blocks.items()
        if {first_state, second_state} <= {label for _, label in blocks}
    ]
    subject_seeds = np.random.SeedSequence(seed).spawn(len(subjects))
    results = Parallel(n_jobs=n_jobs)(
        delayed(subject_quantile_test)(
            blocks=subject_blocks[subject],
            first_state=first_state,
            second_state=second_state,
            quantiles=quantiles,
            n_permutations=n_permutations,
            rng=np.random.default_rng(subject_seed),
        )
        for subject, subject_seed in zip(subjects, subject_seeds)
    )
    subject_dfs = []
    for subject, subject_df in zip(subjects, results):
        subject_df.insert(0, "subject", subject)
        subject_dfs.append(subject_df)
    return pd.concat(subject_dfs, ignore_index=True)


def quantile_group_tests(quantile_df: pd.DataFrame) -> pd.DataFrame:
    """
    `group_tests` per statistic, on the signed and the absolute pseudo z-scores.

    Parameters
    ----------
    quantile_df : pd.DataFrame
        `quantile_permutation_test` outputs stacked with first_state and second_state columns.

    Returns
    -------
    pd.DataFrame
        One row per pair, statistic and kind (signed, absolute), with the `group_tests` columns.
    """
    test_dfs = []
    for kind, pseudo_z_column in (
        ("signed", "pseudo_z"),
        ("absolute", "absolute_pseudo_z"),
    ):
        for statistic, statistic_df in quantile_df.groupby("statistic", sort=False):
            kind_df = statistic_df[
                ["first_state", "second_state", "observed", pseudo_z_column]
            ]
            kind_df = kind_df.rename(columns={pseudo_z_column: "pseudo_z"})
            # A quantile that is 0 in both states for every participant has no test
            if kind_df["pseudo_z"].notna().sum() == 0:
                continue
            if kind == "absolute":
                kind_df = kind_df.assign(observed=kind_df["observed"].abs())
            tests = group_tests(kind_df)
            tests.insert(2, "statistic", statistic)
            tests.insert(3, "kind", kind)
            test_dfs.append(tests)
    return pd.concat(test_dfs, ignore_index=True)


def group_tests(subject_df: pd.DataFrame) -> pd.DataFrame:
    """
    Two-sided Wilcoxon signed-rank test of the pseudo z-scores per pair, uncorrected as in 2c.

    Parameters
    ----------
    subject_df : pd.DataFrame
        `permutation_test` outputs stacked with first_state and second_state columns.

    Returns
    -------
    pd.DataFrame
        One row per pair: n_subjects, median_observed, mean_pseudo_z, wilcoxon_w, p.
    """
    rows = []
    for (first_state, second_state), pair_df in subject_df.groupby(
        ["first_state", "second_state"], sort=False
    ):
        pseudo_z = pair_df["pseudo_z"].dropna()
        result = wilcoxon(pseudo_z, alternative="two-sided")
        row = {}
        row["first_state"] = first_state
        row["second_state"] = second_state
        row["n_subjects"] = len(pseudo_z)
        row["median_observed"] = pair_df["observed"].median()
        row["mean_pseudo_z"] = pseudo_z.mean()
        row["wilcoxon_w"] = result.statistic
        row["p"] = result.pvalue
        rows.append(row)
    return pd.DataFrame(rows)


def state_tests(
    results_dir: Path,
    desc_add: str,
    subject_blocks: dict[str, list[Block]],
    tr: float,
    n_permutations: int,
    seed: int,
    fraction_n_mads: float = 1,
    event_n_mads: float = 5,
) -> pd.DataFrame:
    """
    `group_tests` of every measure and pair in `STATE_PAIRS`, Benjamini-Hochberg across the measures of each pair.

    The per-participant tests come from the caches 2c and 9 share (computed and cached if missing), so every
    notebook corrects over the same family.

    Parameters
    ----------
    results_dir : Path
        Directory of the cached per-participant tables.
    desc_add : str
        Description of the GLM the signal belongs to, as in the cache names.
    subject_blocks : dict of str to list of (np.ndarray, str)
        Output of `subject_blocks`, with every state in `STATE_PAIRS` and `MAD_STATES`.
    tr : float
    n_permutations : int
    seed : int
    fraction_n_mads : float
        Threshold of `Measure.FRACTION_ABOVE_MAD`.
    event_n_mads : float
        Threshold of the event measures (k), detected without an envelope.

    Returns
    -------
    pd.DataFrame
        One row per measure and pair: the `group_tests` columns after measure, and p_fdr.
    """
    permutation_name = f"nperm-{n_permutations}_seed-{seed}"
    # Cache name, measures and MAD multiple of each cached table (n_mads is unused by the amplitude measures and MAD)
    measure_groups = [
        (f"{permutation_name}_amplitude", [Measure.WASSERSTEIN, Measure.MEDIAN], 1),
        (f"{permutation_name}_statemad", [Measure.MAD], 1),
        (
            f"nmads-{fraction_n_mads:g}_{permutation_name}_madfractionabove",
            [Measure.FRACTION_ABOVE_MAD],
            fraction_n_mads,
        ),
        (
            f"envelope-1_nmads-{event_n_mads:g}_{permutation_name}_events",
            [Measure.EVENT_RATE, Measure.EVENT_DURATION],
            event_n_mads,
        ),
    ]
    test_dfs = []
    for cache_name, measures, n_mads in measure_groups:
        subject_df = cached_permutation_tests(
            path=results_dir / f"desc-{desc_add}_{cache_name}_subjectz.tsv",
            subject_blocks=subject_blocks,
            measures=measures,
            n_mads=n_mads,
            tr=tr,
            n_permutations=n_permutations,
            seed=seed,
        )
        # 9b's fraction cache predates the measure column
        if "measure" not in subject_df.columns:
            subject_df.insert(0, "measure", str(measures[0]))
        for measure, measure_df in subject_df.groupby("measure", sort=False):
            measure_tests = group_tests(measure_df)
            measure_tests.insert(0, "measure", measure)
            test_dfs.append(measure_tests)
    tests = pd.concat(test_dfs, ignore_index=True)
    tests["p_fdr"] = tests.groupby(["first_state", "second_state"])["p"].transform(false_discovery_control)
    return tests
