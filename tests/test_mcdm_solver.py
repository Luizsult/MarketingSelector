import pytest
import numpy as np

from core.models import Channel, CriteriaWeights, MCDMResult
from core.mcdm_solver import run_mcdm, _build_matrix, _topsis


def _make_channel(name: str, reach: float, ctr: float, conv: float,
                  awareness: float, cpc: float) -> Channel:
    return Channel(
        name=name,
        reach=reach,
        ctr=ctr,
        conversion_rate=conv,
        brand_awareness=awareness,
        cost_per_click=cpc,
    )


CHANNELS = [
    _make_channel("Email", 2.0, 0.06, 0.07, 0.30, 4.0),
    _make_channel("Search", 8.0, 0.07, 0.05, 0.50, 40.0),
    _make_channel("Social", 12.0, 0.03, 0.02, 0.75, 20.0),
]

DEFAULT_WEIGHTS = CriteriaWeights()


class TestBuildMatrix:
    def test_shape(self):
        m = _build_matrix(CHANNELS)
        assert m.shape == (3, 5)

    def test_cost_efficiency_column(self):
        m = _build_matrix(CHANNELS)
        # cost_efficiency = 1/cpc  (col index 4)
        expected = [1 / 4.0, 1 / 40.0, 1 / 20.0]
        np.testing.assert_allclose(m[:, 4], expected)

    def test_all_positive(self):
        m = _build_matrix(CHANNELS)
        assert np.all(m > 0)


class TestTopsis:
    def test_scores_in_unit_interval(self):
        matrix = _build_matrix(CHANNELS)
        weights = np.array(DEFAULT_WEIGHTS.as_array())
        closeness, d_pos, d_neg = _topsis(matrix, weights)
        assert np.all(closeness >= 0) and np.all(closeness <= 1)

    def test_lengths_match(self):
        matrix = _build_matrix(CHANNELS)
        weights = np.array(DEFAULT_WEIGHTS.as_array())
        closeness, d_pos, d_neg = _topsis(matrix, weights)
        assert len(closeness) == len(d_pos) == len(d_neg) == 3

    def test_dominated_alternative_scores_lower(self):
        """A clearly dominated channel should rank last."""
        weak = _make_channel("Weak", 0.1, 0.001, 0.001, 0.01, 500.0)
        strong = _make_channel("Strong", 20.0, 0.10, 0.10, 0.99, 1.0)
        neutral = _make_channel("Neutral", 5.0, 0.05, 0.05, 0.50, 20.0)
        result = run_mcdm([weak, strong, neutral], DEFAULT_WEIGHTS)
        assert result.ranking[0] == "Strong"
        assert result.ranking[-1] == "Weak"

    def test_requires_at_least_two_channels(self):
        with pytest.raises(ValueError, match="[Aa]t least 2"):
            run_mcdm([CHANNELS[0]], DEFAULT_WEIGHTS)

    def test_identical_channels_equal_scores(self):
        ch1 = _make_channel("A", 5.0, 0.05, 0.03, 0.5, 10.0)
        ch2 = _make_channel("B", 5.0, 0.05, 0.03, 0.5, 10.0)
        result = run_mcdm([ch1, ch2], DEFAULT_WEIGHTS)
        np.testing.assert_allclose(result.scores[0], result.scores[1], atol=1e-10)


class TestRunMcdm:
    def test_returns_mcdm_result(self):
        result = run_mcdm(CHANNELS, DEFAULT_WEIGHTS)
        assert isinstance(result, MCDMResult)

    def test_ranking_contains_all_channels(self):
        result = run_mcdm(CHANNELS, DEFAULT_WEIGHTS)
        assert set(result.ranking) == {"Email", "Search", "Social"}

    def test_scores_count(self):
        result = run_mcdm(CHANNELS, DEFAULT_WEIGHTS)
        assert len(result.scores) == 3

    def test_top_channel_has_highest_score(self):
        result = run_mcdm(CHANNELS, DEFAULT_WEIGHTS)
        top_name = result.ranking[0]
        top_idx = result.channel_names.index(top_name)
        assert result.scores[top_idx] == max(result.scores)

    def test_custom_weights_change_ranking(self):
        """Heavily weighting reach should promote Social (highest reach)."""
        w_reach = CriteriaWeights(
            reach=0.90, ctr=0.02, conversion_rate=0.02,
            brand_awareness=0.03, cost_efficiency=0.03,
        )
        result = run_mcdm(CHANNELS, w_reach)
        assert result.ranking[0] == "Social"
