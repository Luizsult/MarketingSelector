"""
Zero-sum game solver via Linear Programming (scipy.optimize.linprog).

Row player (us) maximises; column player (competitor) minimises.
The LP is formulated following the standard minimax theorem reduction.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from core.models import GameConfig, GameResult


def _solve_row_player(A: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Solve for the row player's optimal mixed strategy.

    Formulation
    -----------
    max  v
    s.t. A^T p  ≥  v·1   (each column of A gives a constraint)
         Σ pᵢ  =  1
         pᵢ   ≥  0

    Rewritten for linprog (minimiser):
    min  −v
    s.t. [−A^T | 1] [p; v] ≤ 0
         [1…1  | 0] [p; v] = 1
    """
    m, n = A.shape
    # Variables: [p₁ … pₘ, v]
    c = np.zeros(m + 1)
    c[-1] = -1.0

    A_ub = np.hstack([-A.T, np.ones((n, 1))])
    b_ub = np.zeros(n)

    A_eq = np.zeros((1, m + 1))
    A_eq[0, :m] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, None)] * m + [(None, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")

    if res.status not in (0, 1):
        raise RuntimeError(f"Row-player LP failed: {res.message}")

    p = np.clip(res.x[:m], 0.0, None)
    total = p.sum()
    if total == 0:
        raise RuntimeError("Row-player LP returned an all-zero strategy")
    p /= total

    return p, float(res.x[-1])


def _solve_col_player(A: np.ndarray) -> np.ndarray:
    """
    Solve for the column player's optimal mixed strategy.

    min  w
    s.t. A q  ≤  w·1
         Σ qⱼ =  1
         qⱼ  ≥  0
    """
    m, n = A.shape
    # Variables: [q₁ … qₙ, w]
    c = np.zeros(n + 1)
    c[-1] = 1.0

    A_ub = np.hstack([A, -np.ones((m, 1))])
    b_ub = np.zeros(m)

    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    b_eq = np.array([1.0])

    bounds = [(0.0, None)] * n + [(None, None)]

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")

    if res.status not in (0, 1):
        raise RuntimeError(f"Col-player LP failed: {res.message}")

    q = np.clip(res.x[:n], 0.0, None)
    total = q.sum()
    if total == 0:
        raise RuntimeError("Col-player LP returned an all-zero strategy")
    q /= total
    return q


def build_payoff_matrix(config: GameConfig) -> np.ndarray:
    """Convert config list-of-lists to a numpy array."""
    return np.array(config.payoff_matrix, dtype=float)


def solve_game(config: GameConfig) -> GameResult:
    """
    Find Nash equilibrium in mixed strategies for the zero-sum game
    defined by *config*.
    """
    A = build_payoff_matrix(config)

    # Shift matrix so all entries are positive (LP stability)
    shift = max(0.0, -A.min() + 1.0)
    A_shifted = A + shift

    p, v_shifted = _solve_row_player(A_shifted)
    q = _solve_col_player(A_shifted)

    game_value = v_shifted - shift

    best_idx = int(np.argmax(p))

    return GameResult(
        our_strategy_names=config.our_strategies,
        competitor_strategy_names=config.competitor_strategies,
        row_strategy=p.tolist(),
        col_strategy=q.tolist(),
        game_value=round(game_value, 4),
        recommended_strategy=config.our_strategies[best_idx],
    )
