"""Machine-specific project paths (from paths.toml) and the SleepMRIO builder shared by the notebooks and scripts."""

import logging
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from sleepmreye.sleep_mrio import SleepMRIO

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
PATHS_FILE = REPO_ROOT / "paths.toml"
DESIGNS_DIR = Path(__file__).resolve().parent / "designs"
TR = 2.1
TASK = "sleep"


@dataclass(frozen=True)
class ProjectPaths:
    """
    Data locations, as set in paths.toml.

    Attributes
    ----------
    bids_dir : Path
        Raw BIDS dataset with sourcedata and the extracted eye signals.
    fmriprep_dir : Path
        fMRIPrep derivatives (BOLD, confounds).
    glm_dir : Path
        BIDS root the GLMs are written to and read from; symlinks sourcedata and the eye signals from bids_dir.
    figure_dir : Path
        Parent of every notebook's figure and table folder.
    submission_glm_dir : Path | None
        GLM root of the submitted paper, only for the notebooks that compare against it (2e, 13, 13b, 13c).
    fc_results_dir : Path | None
        Output folder of mreyemove-fc-extract, only for notebook 3.
    """

    bids_dir: Path
    fmriprep_dir: Path
    glm_dir: Path
    figure_dir: Path
    submission_glm_dir: Path | None = None
    fc_results_dir: Path | None = None


@cache
def project_paths() -> ProjectPaths:
    """
    Read paths.toml from the repository root.

    Returns
    -------
    ProjectPaths

    Raises
    ------
    FileNotFoundError
        If paths.toml does not exist (copy paths.example.toml and edit it).
    """
    if not PATHS_FILE.exists():
        raise FileNotFoundError(
            f"{PATHS_FILE} not found: copy paths.example.toml to paths.toml and set the paths"
        )
    with PATHS_FILE.open("rb") as paths_file:
        paths_config = tomllib.load(paths_file)
    paths = {name: Path(value).expanduser() for name, value in paths_config.items()}
    return ProjectPaths(**paths)


def figure_dir(notebook_name: str) -> Path:
    """
    Figure and table folder of one notebook, created if needed.

    Parameters
    ----------
    notebook_name : str
        Folder name under figure_dir, e.g. "12_state_comparison".

    Returns
    -------
    Path
    """
    notebook_dir = project_paths().figure_dir / notebook_name
    notebook_dir.mkdir(parents=True, exist_ok=True)
    return notebook_dir


def build_mrio(
    qc_dir: Path,
    desc_add: str = "clean",
    load_signal: bool = False,
    load_eog: bool = False,
    glm_dir: Path | None = None,
    mrio_class: type[SleepMRIO] = SleepMRIO,
    **mrio_kwargs,
) -> SleepMRIO:
    """
    SleepMRIO on the project data; signals are only read when asked for, since that IO is slow.

    Parameters
    ----------
    qc_dir : Path
        Folder for the run-inclusion log, so nothing is written into the GLM root.
    desc_add : str
        Eye-signal description ("clean", or "" for the unclean signal).
    load_signal : bool
        Read the eye-movement signal into the events.
    load_eog : bool
        Read the EOG signal into the events.
    glm_dir : Path | None
        GLM root to read from; None uses paths.toml's glm_dir.
    mrio_class : type[SleepMRIO]
        SleepMRIO or a subclass of it.
    **mrio_kwargs
        Passed on to SleepMRIO (e.g. ignore_boundary_trs, subjects).

    Returns
    -------
    SleepMRIO
    """
    paths = project_paths()
    mrio = mrio_class(
        bids_root=paths.glm_dir if glm_dir is None else glm_dir,
        data_dir=paths.fmriprep_dir,
        tr=TR,
        task=TASK,
        desc_add=desc_add,
        load_signal=load_signal,
        load_eog=load_eog,
        **mrio_kwargs,
    )
    qc_dir.mkdir(parents=True, exist_ok=True)
    mrio.qc_logger.set_path(path=qc_dir, desc_add=desc_add)
    return mrio
