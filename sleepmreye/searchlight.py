"""Vectorised surface searchlight correlation (to be ported to MReyeMove after the revision)."""

from pathlib import Path

import numpy as np
import pandas as pd
from mreyemove.analysis.searchlight_correlation import (
    build_fsaverage_neighborhoods,
    build_neighbourhoods,
)
from scipy.sparse import csr_matrix, load_npz, save_npz
from SUITPy import flatmap

# Variances below this fraction of the sum of squares count as zero (constant patch)
ZERO_VARIANCE_TOLERANCE = 1e-10
# Searchlight sizes of the paper: geodesic radius on the cortical (fsaverage7) and cerebellar (SUIT) surfaces
CORTEX_MESH = "fsaverage7"
CORTEX_RADIUS_MM = 23
CEREBELLUM_RADIUS_MM = 11


def neighborhood_matrix(neighborhoods: list[np.ndarray]) -> csr_matrix:
    """
    Sparse indicator matrix of searchlight neighbourhoods.

    Parameters
    ----------
    neighborhoods : list of np.ndarray
        Vertex indices within the radius of each vertex, as returned by MReyeMove's
        ``geodesic_neighborhoods``.

    Returns
    -------
    csr_matrix
        Shape (n_vertices, n_vertices); entry (i, j) is 1 when vertex j is in the
        neighbourhood of vertex i.
    """
    n_vertices = len(neighborhoods)
    neighborhood_sizes = np.array([len(neighborhood) for neighborhood in neighborhoods])
    row_pointers = np.concatenate([[0], np.cumsum(neighborhood_sizes)])
    column_indices = np.concatenate(neighborhoods)
    weights = np.ones(len(column_indices), dtype=np.float32)
    return csr_matrix(
        (weights, column_indices, row_pointers), shape=(n_vertices, n_vertices)
    )


def searchlight_correlation(
    map_a: np.ndarray,
    map_b: np.ndarray,
    neighborhoods: csr_matrix,
    min_vertices: int = 10,
) -> np.ndarray:
    """
    Pearson correlation between two surface maps within every searchlight.

    Same result as MReyeMove's ``surface_searchlight_correlation``, computed from
    neighbourhood sums instead of a loop over vertices.

    Parameters
    ----------
    map_a, map_b : np.ndarray
        Vertex values of one hemisphere; NaN vertices are left out of each searchlight.
    neighborhoods : csr_matrix
        Neighbourhood indicator matrix from ``neighborhood_matrix``.
    min_vertices : int
        Fewest valid vertices a searchlight needs for a correlation.

    Returns
    -------
    np.ndarray
        Correlation per vertex (float32); NaN where the searchlight has too few valid
        vertices or either map is constant within it.
    """
    valid = np.isfinite(map_a) & np.isfinite(map_b)
    values_a = np.where(valid, map_a, 0.0).astype(np.float64)
    values_b = np.where(valid, map_b, 0.0).astype(np.float64)
    terms = np.column_stack(
        [
            valid.astype(np.float64),
            values_a,
            values_b,
            values_a * values_a,
            values_b * values_b,
            values_a * values_b,
        ]
    )
    sums = neighborhoods @ terms
    count = sums[:, 0]
    sum_a = sums[:, 1]
    sum_b = sums[:, 2]
    sum_squares_a = sums[:, 3]
    sum_squares_b = sums[:, 4]
    sum_products = sums[:, 5]

    enough_vertices = count >= min_vertices
    safe_count = np.where(enough_vertices, count, 1.0)
    covariance = sum_products - sum_a * sum_b / safe_count
    variance_a = sum_squares_a - sum_a * sum_a / safe_count
    variance_b = sum_squares_b - sum_b * sum_b / safe_count
    constant_a = variance_a <= ZERO_VARIANCE_TOLERANCE * sum_squares_a
    constant_b = variance_b <= ZERO_VARIANCE_TOLERANCE * sum_squares_b
    defined = enough_vertices & ~constant_a & ~constant_b

    correlations = np.full(len(map_a), np.nan, dtype=np.float32)
    correlations[defined] = covariance[defined] / np.sqrt(
        variance_a[defined] * variance_b[defined]
    )
    return correlations


def neighborhood_lists(neighborhoods: csr_matrix) -> list[np.ndarray]:
    """
    Neighbourhoods as per-vertex index arrays, the format MReyeMove's searchlight functions take.

    Parameters
    ----------
    neighborhoods : csr_matrix
        Neighbourhood indicator matrix from ``neighborhood_matrix``.

    Returns
    -------
    list of np.ndarray
        Vertex indices within the radius of each vertex.
    """
    return np.split(neighborhoods.indices, neighborhoods.indptr[1:-1])


def cortex_neighborhoods(
    cache_dir: Path, radius_mm: float = CORTEX_RADIUS_MM
) -> dict[str, csr_matrix]:
    """
    Geodesic searchlight neighbourhoods of both fsaverage7 hemispheres, built once and cached.

    Parameters
    ----------
    cache_dir : Path
        Folder of the cached matrices.
    radius_mm : float
        Geodesic radius.

    Returns
    -------
    dict of str to csr_matrix
        "pial_left" and "pial_right" to their neighbourhood matrices.
    """
    cache_paths = {
        pial_key: cache_dir
        / f"space-{CORTEX_MESH}_hemi-{hemisphere}_radius-{radius_mm:g}mm_neighborhoods.npz"
        for pial_key, hemisphere in (("pial_left", "L"), ("pial_right", "R"))
    }
    if not all(cache_path.exists() for cache_path in cache_paths.values()):
        cache_dir.mkdir(parents=True, exist_ok=True)
        hemisphere_lists = build_fsaverage_neighborhoods(
            surf_mesh=CORTEX_MESH, radius_mm=radius_mm
        )
        for pial_key, cache_path in cache_paths.items():
            save_npz(
                cache_path,
                neighborhood_matrix(neighborhoods=hemisphere_lists[pial_key]),
            )
    return {
        pial_key: load_npz(cache_path) for pial_key, cache_path in cache_paths.items()
    }


def cerebellum_neighborhoods(
    cache_dir: Path, radius_mm: float = CEREBELLUM_RADIUS_MM
) -> csr_matrix:
    """
    Geodesic searchlight neighbourhoods of the SUIT cerebellar surface, built once and cached.

    Parameters
    ----------
    cache_dir : Path
        Folder of the cached matrix.
    radius_mm : float
        Geodesic radius.

    Returns
    -------
    csr_matrix
        Neighbourhood matrix of the SUITPy flatmap's pial surface.
    """
    cache_path = cache_dir / f"space-SUIT_radius-{radius_mm:g}mm_neighborhoods.npz"
    if not cache_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        suit_dir = Path(flatmap._base_dir)  # pylint: disable=protected-access
        surface_path = suit_dir / "surfaces" / "PIAL_FSL.surf.gii"
        save_npz(
            cache_path,
            neighborhood_matrix(
                neighborhoods=build_neighbourhoods(
                    surf_mesh=str(surface_path), radius_mm=radius_mm
                )
            ),
        )
    return load_npz(cache_path)


def positive_geometric_mean(values_x: np.ndarray, values_y: np.ndarray) -> np.ndarray:
    """
    Square root of the product of two correlations; NaN unless both are positive.

    Parameters
    ----------
    values_x, values_y : np.ndarray

    Returns
    -------
    np.ndarray
    """
    both_positive = (values_x > 0) & (values_y > 0)
    return np.where(both_positive, np.sqrt(values_x * values_y), np.nan)


def add_noise_ceiling_ratio(split_df: pd.DataFrame) -> pd.DataFrame:
    """
    Between-map r, its noise ceiling and their ratio per split-half split, as in Spearman's disattenuation.

    Parameters
    ----------
    split_df : pd.DataFrame
        One row per split (and scope) with between_r_a1_b2, between_r_a2_b1, reliability_a, reliability_b
        (notebook 12's cache).

    Returns
    -------
    pd.DataFrame
        A copy with between_r, ceiling and between_over_ceiling added; 1 means the maps are as similar as their
        reliability allows.
    """
    ratio_df = split_df.copy()
    ratio_df["between_r"] = positive_geometric_mean(
        values_x=ratio_df["between_r_a1_b2"], values_y=ratio_df["between_r_a2_b1"]
    )
    ratio_df["ceiling"] = positive_geometric_mean(
        values_x=ratio_df["reliability_a"], values_y=ratio_df["reliability_b"]
    )
    ratio_df["between_over_ceiling"] = ratio_df["between_r"] / ratio_df["ceiling"]
    return ratio_df
