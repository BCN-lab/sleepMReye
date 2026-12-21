from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.ticker import FuncFormatter, MaxNLocator
from nilearn import datasets
from nilearn.surface import load_surf_data
from nilearn.plotting.surface._matplotlib_backend import _plot_surf, _colorbar_from_array, _get_ticks
from mreyemove.plotting.glm import custom_cmap
import numpy as np


def plot_surface_searchlight(
        corr_maps,
        surf_mesh="fsaverage7",
        cmap=None,
        vmin=-1,
        vmax=1,
        threshold=None,
        symmetric_cbar="auto",
        cbar_tick_format="%.1f",
        title=None,
        inflate=False,
        output_file=None,
        bg_on_data=True,
        mask=None,
):
    """
    Plot surface searchlight correlation maps using the same rendering
    pipeline as glm_surface.py (internal _plot_surf).
    """
    if cmap is None:
        cmap = custom_cmap()

    fsaverage = datasets.fetch_surf_fsaverage(mesh=surf_mesh)
    hemis = ["left", "right"]
    modes = ["lateral", "medial"]

    if symmetric_cbar is None:
        symmetric_cbar = "auto"
    if cbar_tick_format is None:
        cbar_tick_format = "%i"

    cbar_h = 0.25
    title_h = 0.25 * (title is not None)
    w, h = plt.figaspect((1 + cbar_h + title_h) / (len(hemis) + len(modes)))
    fig = plt.figure(figsize=(w * 2, h * 2), constrained_layout=False)
    height_ratios = [title_h] + [1.0] + [cbar_h]
    grid = GridSpec(
        nrows=3,
        ncols=len(modes) + len(hemis),
        left=0.0,
        right=1.0,
        bottom=0.0,
        top=1.0,
        height_ratios=height_ratios,
        hspace=0.0,
        wspace=0.0,
    )
    axes = []

    panels = [
        ("left", "lateral"),
        ("right", "lateral"),
        ("right", "medial"),
        ("left", "medial"),
    ]
    mesh_prefix = "infl" if inflate else "pial"
    surf = {
        "left": fsaverage[f"{mesh_prefix}_left"],
        "right": fsaverage[f"{mesh_prefix}_right"],
    }

    for i, (hemi, mode) in enumerate(panels):
        if inflate:
            curv_map = load_surf_data(fsaverage[f"curv_{hemi}"])
            curv_sign_map = (np.sign(curv_map) + 1) / 4 + 0.25
            bg_map = curv_sign_map
        else:
            sulc_map = fsaverage[f"sulc_{hemi}"]
            bg_map = sulc_map

        grid_idx = i + (len(hemis) + len(modes))

        ax = fig.add_subplot(grid[grid_idx], projection="3d")
        axes.append(ax)

        surf_map = corr_maps[hemi].copy()

        if mask is not None:
            # Mask everywhere where the mask is False (with nan)
            surf_map[~mask[hemi]] = np.nan

        _plot_surf(
            surf_mesh=surf[hemi],
            surf_map=surf_map,
            bg_map=bg_map,
            hemi=hemi,
            view=mode,
            cmap=cmap,
            darkness=None,
            colorbar=False,
            threshold=threshold,
            bg_on_data=bg_on_data,
            vmin=vmin,
            vmax=vmax,
            axes=ax,
        )
        ax.set_box_aspect(None, zoom=1.3)

    # Colorbar
    sm = _colorbar_from_array(
        np.concatenate([corr_maps["left"], corr_maps["right"]]),
        vmin, vmax, threshold,
        symmetric_cbar=symmetric_cbar,
        cmap=plt.get_cmap(cmap) if isinstance(cmap, str) else cmap,
    )
    cbar_grid = GridSpecFromSubplotSpec(3, 3, grid[-1, :])
    cbar_ax = fig.add_subplot(cbar_grid[1])
    ticks = _get_ticks(vmin, vmax, cbar_tick_format, threshold)
    fig.colorbar(
        sm, cax=cbar_ax, orientation="horizontal",
        ticks=ticks, format=cbar_tick_format,
    )

    if title is not None:
        fig.suptitle(title, y=1.0 - title_h / sum(height_ratios), va="bottom")

    if output_file:
        fig.savefig(str(output_file), dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

    return fig

# Wake and Sleep as in the paper; NREM1/NREM2 from the Okabe-Ito colourblind-safe palette
STATE_COLORS = {"W": "#5875a4", "S": "#de8f05", "1": "#009e73", "2": "#d55e00"}
STATE_LABELS = {"W": "Wake", "S": "Sleep", "1": "NREM1", "2": "NREM2"}
MM_PER_INCH = 25.4
# Final print size, so panels need no rescaling; text stays editable in the SVG
PAPER_RC = {
    "font.family": "Arial",
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 0,
    "ytick.major.size": 2.5,
    "ytick.major.width": 0.8,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    # Larger inline preview only; the SVG size is set by figsize
    "figure.dpi": 300,
}


def no_leading_zero(value: float, _position: int) -> str:
    """Tick label without the leading zero (".01"), as in the paper's figures."""
    label = f"{value:.10g}"
    if 0 < abs(value) < 1:
        label = label.replace("0.", ".", 1)
    return label


def significance_stars(p_value: float) -> str:
    """Stars for p < .05, .01 and .001; empty otherwise."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def plot_state_boxes(
    ax: plt.Axes,
    value_df,
    value_column: str,
    states: list[str],
    ylabel: str,
    pair_p_values: dict[tuple[str, str], float] | None = None,
    colors: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    seed: int = 0,
    alpha: float = 0.6,
) -> None:
    """
    Box per state with jittered dots (participants or splits), and brackets for pairs with p < .05.

    Parameters
    ----------
    ax : plt.Axes
    value_df : pd.DataFrame
        One row per participant (or split) and state, with a ``state`` column and ``value_column``.
    value_column : str
    states : list of str
        State keys in plotting order.
    ylabel : str
    pair_p_values : dict of (str, str) to float or None
        p-value per state pair; only pairs with p < .05 get a bracket.
    colors, labels : dict of str to str or None
        Box colour and tick label per key in ``states``; default `STATE_COLORS` and `STATE_LABELS`.
    seed : int
        Seed for the dot jitter, so reruns give the same figure.
    """
    if colors is None:
        colors = STATE_COLORS
    if labels is None:
        labels = STATE_LABELS
    rng = np.random.default_rng(seed)
    groups = [
        value_df.loc[value_df["state"] == state, value_column].dropna()
        for state in states
    ]
    boxplot = ax.boxplot(
        groups,
        positions=range(len(states)),
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        zorder=2,
    )
    for state_index, state in enumerate(states):
        color = colors[state]
        boxplot["boxes"][state_index].set(facecolor=color, alpha=0.75, edgecolor=color, linewidth=0.8)
        boxplot["medians"][state_index].set(color=color, linewidth=0.8)
        for line in boxplot["whiskers"][2 * state_index : 2 * state_index + 2]:
            line.set(color=color, linewidth=0.8)
        for line in boxplot["caps"][2 * state_index : 2 * state_index + 2]:
            line.set(color=color, linewidth=0.8)
        jitter = rng.uniform(-0.12, 0.12, len(groups[state_index]))
        ax.scatter(
            np.full(len(groups[state_index]), state_index) + jitter,
            groups[state_index],
            color=color,
            alpha=alpha,
            s=3,
            linewidths=0,
            zorder=3,
        )

    if pair_p_values is not None:
        significant_pairs = [pair for pair, p_value in pair_p_values.items() if p_value < 0.05]
        # Shortest brackets lowest so they don't cross
        significant_pairs = sorted(
            significant_pairs, key=lambda pair: abs(states.index(pair[1]) - states.index(pair[0]))
        )
        data_top = max(group.max() for group in groups)
        bracket_step = 0.1 * data_top
        for level, (first_state, second_state) in enumerate(significant_pairs):
            left = min(states.index(first_state), states.index(second_state))
            right = max(states.index(first_state), states.index(second_state))
            bracket_y = data_top + (level + 1) * bracket_step
            ax.plot(
                [left, left, right, right],
                [bracket_y - 0.25 * bracket_step, bracket_y, bracket_y, bracket_y - 0.25 * bracket_step],
                color="black",
                linewidth=0.6,
            )
            ax.text(
                (left + right) / 2,
                bracket_y,
                significance_stars(pair_p_values[(first_state, second_state)]),
                ha="center",
                va="bottom",
            )

    ax.set_xticks(range(len(states)))
    ax.set_xticklabels([labels[state] for state in states])
    ax.set_xlim(-0.6, len(states) - 0.4)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(FuncFormatter(no_leading_zero))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.set_ylabel(ylabel)
