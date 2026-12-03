"""Vectorised surface searchlight correlation (to be ported to MReyeMove after the revision)."""

import numpy as np
from scipy.sparse import csr_matrix

# Variances below this fraction of the sum of squares count as zero (constant patch)
ZERO_VARIANCE_TOLERANCE = 1e-10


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
