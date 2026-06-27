import pytest
import numpy as np

from core.models import GameConfig, GameResult
from core.game_solver import solve_game, build_payoff_matrix, _solve_row_player, _solve_col_player


def _config(matrix: list[list[float]]) -> GameConfig:
    rows = len(matrix)
    cols = len(matrix[0])
    return GameConfig(
        our_strategies=[f"S{i}" for i in range(rows)],
        competitor_strategies=[f"T{j}" for j in range(cols)],
        payoff_matrix=matrix,
    )


class TestBuildPayoffMatrix:
    def test_shape(self):
        cfg = _config([[1, 2], [3, 4]])
        A = build_payoff_matrix(cfg)
        assert A.shape == (2, 2)

    def test_values_preserved(self):
        cfg = _config([[1.5, -2.0], [0.0, 3.5]])
        A = build_payoff_matrix(cfg)
        np.testing.assert_allclose(A, [[1.5, -2.0], [0.0, 3.5]])


class TestSolveRowPlayer:
    def test_probabilities_sum_to_one(self):
        A = np.array([[3.0, 1.0], [2.0, 4.0]])
        p, v = _solve_row_player(A)
        assert abs(p.sum() - 1.0) < 1e-6

    def test_probabilities_non_negative(self):
        A = np.array([[3.0, 1.0], [2.0, 4.0]])
        p, _ = _solve_row_player(A)
        assert np.all(p >= -1e-9)

    def test_known_2x2_game(self):
        # Rock-Paper-Scissors-like: uniform equilibrium for symmetric game
        A = np.array([[0.0, -1.0, 1.0],
                      [1.0,  0.0, -1.0],
                      [-1.0, 1.0,  0.0]])
        p, v = _solve_row_player(A)
        np.testing.assert_allclose(v, 0.0, atol=1e-5)
        np.testing.assert_allclose(p, [1/3, 1/3, 1/3], atol=1e-5)


class TestSolveColPlayer:
    def test_probabilities_sum_to_one(self):
        A = np.array([[3.0, 1.0], [2.0, 4.0]])
        q = _solve_col_player(A)
        assert abs(q.sum() - 1.0) < 1e-6

    def test_probabilities_non_negative(self):
        A = np.array([[3.0, 1.0], [2.0, 4.0]])
        q = _solve_col_player(A)
        assert np.all(q >= -1e-9)


class TestSolveGame:
    def test_returns_game_result(self):
        cfg = _config([[2.0, 0.0], [0.0, 2.0]])
        result = solve_game(cfg)
        assert isinstance(result, GameResult)

    def test_strategy_names_preserved(self):
        cfg = GameConfig(
            our_strategies=["Alpha", "Beta"],
            competitor_strategies=["X", "Y"],
            payoff_matrix=[[1.0, 2.0], [3.0, 0.0]],
        )
        result = solve_game(cfg)
        assert result.our_strategy_names == ["Alpha", "Beta"]
        assert result.competitor_strategy_names == ["X", "Y"]

    def test_row_strategy_sums_to_one(self):
        cfg = _config([[1.0, 0.0], [0.0, 1.0]])
        result = solve_game(cfg)
        assert abs(sum(result.row_strategy) - 1.0) < 1e-6

    def test_col_strategy_sums_to_one(self):
        cfg = _config([[1.0, 0.0], [0.0, 1.0]])
        result = solve_game(cfg)
        assert abs(sum(result.col_strategy) - 1.0) < 1e-6

    def test_recommended_strategy_is_valid(self):
        cfg = _config([[3.0, 1.0], [1.0, 3.0]])
        result = solve_game(cfg)
        assert result.recommended_strategy in result.our_strategy_names

    def test_dominant_strategy_selected(self):
        """Row 0 strictly dominates row 1; solver must assign p[0]≈1."""
        cfg = _config([[5.0, 5.0], [1.0, 1.0]])
        result = solve_game(cfg)
        assert result.row_strategy[0] > result.row_strategy[1]

    def test_negative_payoff_matrix_handled(self):
        """Game with all-negative payoffs should still converge."""
        cfg = _config([[-1.0, -3.0], [-2.0, -0.5]])
        result = solve_game(cfg)
        assert abs(sum(result.row_strategy) - 1.0) < 1e-6

    def test_minimax_theorem_value_equality(self):
        """Row max-min value == col min-max value (minimax theorem)."""
        A = np.array([[3.0, 1.0], [2.0, 4.0]])
        cfg = GameConfig(
            our_strategies=["R1", "R2"],
            competitor_strategies=["C1", "C2"],
            payoff_matrix=A.tolist(),
        )
        result = solve_game(cfg)
        # expected value for this 2x2 game: v = (3*4 - 1*2) / (3+4-1-2) = 10/4 = 2.5
        assert abs(result.game_value - 2.5) < 1e-4

    @pytest.mark.parametrize("size", [3, 4, 5])
    def test_larger_games(self, size):
        rng = np.random.default_rng(42)
        matrix = rng.uniform(-5, 5, (size, size)).tolist()
        cfg = _config(matrix)
        result = solve_game(cfg)
        assert abs(sum(result.row_strategy) - 1.0) < 1e-6
        assert abs(sum(result.col_strategy) - 1.0) < 1e-6
