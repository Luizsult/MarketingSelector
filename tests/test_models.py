import pytest
from pydantic import ValidationError

from core.models import Channel, CriteriaWeights, GameConfig


class TestChannel:
    def test_valid_channel(self):
        ch = Channel(
            name="Test",
            reach=5.0,
            ctr=0.05,
            conversion_rate=0.03,
            brand_awareness=0.5,
            cost_per_click=10.0,
        )
        assert ch.name == "Test"
        assert ch.ctr == 0.05

    def test_negative_reach_rejected(self):
        with pytest.raises(ValidationError):
            Channel(
                name="Bad",
                reach=-1.0,
                ctr=0.05,
                conversion_rate=0.03,
                brand_awareness=0.5,
                cost_per_click=10.0,
            )

    def test_ctr_above_one_rejected(self):
        with pytest.raises(ValidationError):
            Channel(
                name="Bad",
                reach=5.0,
                ctr=1.5,
                conversion_rate=0.03,
                brand_awareness=0.5,
                cost_per_click=10.0,
            )

    def test_zero_cost_per_click_rejected(self):
        with pytest.raises(ValidationError):
            Channel(
                name="Bad",
                reach=5.0,
                ctr=0.05,
                conversion_rate=0.03,
                brand_awareness=0.5,
                cost_per_click=0.0,
            )

    def test_empty_name_rejected(self):
        with pytest.raises(ValidationError):
            Channel(
                name="",
                reach=5.0,
                ctr=0.05,
                conversion_rate=0.03,
                brand_awareness=0.5,
                cost_per_click=10.0,
            )


class TestCriteriaWeights:
    def test_defaults_sum_to_one(self):
        w = CriteriaWeights()
        total = sum(w.as_array())
        assert abs(total - 1.0) < 1e-9

    def test_all_zero_weights_rejected(self):
        with pytest.raises(ValidationError):
            CriteriaWeights(
                reach=0, ctr=0, conversion_rate=0, brand_awareness=0, cost_efficiency=0
            )

    def test_as_array_length(self):
        w = CriteriaWeights()
        assert len(w.as_array()) == 5


class TestGameConfig:
    def test_valid_config(self):
        cfg = GameConfig(
            our_strategies=["A", "B"],
            competitor_strategies=["X", "Y"],
            payoff_matrix=[[1.0, 2.0], [3.0, 4.0]],
        )
        assert len(cfg.our_strategies) == 2

    def test_wrong_row_count_rejected(self):
        with pytest.raises(ValidationError):
            GameConfig(
                our_strategies=["A", "B"],
                competitor_strategies=["X", "Y"],
                payoff_matrix=[[1.0, 2.0]],  # only 1 row for 2 strategies
            )

    def test_wrong_col_count_rejected(self):
        with pytest.raises(ValidationError):
            GameConfig(
                our_strategies=["A", "B"],
                competitor_strategies=["X", "Y"],
                payoff_matrix=[[1.0], [2.0]],  # only 1 col for 2 strategies
            )
