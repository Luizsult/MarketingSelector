"""
TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution).

All criteria are treated as benefit (higher = better).
cost_per_click is converted to cost_efficiency = 1 / cpc before the matrix
is built, so every column is a benefit criterion.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from core.models import Channel, CriteriaWeights, MCDMResult

# All five derived columns are benefit criteria (higher is better).
_BENEFIT = [True, True, True, True, True]


def _build_matrix(channels: List[Channel]) -> np.ndarray:
    """Return decision matrix (m_channels × 5_criteria)."""
    rows = []
    for ch in channels:
        rows.append([
            ch.reach,
            ch.ctr,
            ch.conversion_rate,
            ch.brand_awareness,
            1.0 / ch.cost_per_click,  # cost_efficiency
        ])
    return np.array(rows, dtype=float)


def _topsis(
    matrix: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Core TOPSIS computation.

    Returns
    -------
    closeness : ndarray, shape (m,)
    d_pos     : distances to positive ideal, shape (m,)
    d_neg     : distances to negative ideal, shape (m,)
    """
    if matrix.shape[0] < 2:
        raise ValueError("TOPSIS requires at least 2 alternatives")
    if matrix.shape[1] != len(weights):
        raise ValueError("Column count must match weight count")

    # Step 1 – vector normalisation
    col_norms = np.sqrt((matrix ** 2).sum(axis=0))
    col_norms[col_norms == 0] = 1.0
    normalised = matrix / col_norms

    # Step 2 – weighted normalised matrix
    w = weights / weights.sum()
    weighted = normalised * w

    # Step 3 – ideal and anti-ideal solutions (all benefit criteria)
    ideal_pos = weighted.max(axis=0)
    ideal_neg = weighted.min(axis=0)

    # Step 4 – Euclidean distances
    d_pos = np.sqrt(((weighted - ideal_pos) ** 2).sum(axis=1))
    d_neg = np.sqrt(((weighted - ideal_neg) ** 2).sum(axis=1))

    # Step 5 – closeness coefficient C_i ∈ [0, 1]
    denom = d_pos + d_neg
    denom[denom == 0] = 1e-12
    closeness = d_neg / denom

    return closeness, d_pos, d_neg


def run_mcdm(channels: List[Channel], weights: CriteriaWeights) -> MCDMResult:
    """Run TOPSIS on *channels* with given *weights* and return a ranked result."""
    if len(channels) < 2:
        raise ValueError("At least 2 channels are required")

    matrix = _build_matrix(channels)
    w = np.array(weights.as_array(), dtype=float)

    closeness, d_pos, d_neg = _topsis(matrix, w)

    ranking_indices = np.argsort(closeness)[::-1]

    return MCDMResult(
        channel_names=[ch.name for ch in channels],
        scores=closeness.tolist(),
        ranking=[channels[i].name for i in ranking_indices],
        distances_to_ideal=d_pos.tolist(),
        distances_to_anti_ideal=d_neg.tolist(),
    )
