from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, model_validator


class Channel(BaseModel):
    name: str = Field(min_length=1)
    reach: float = Field(gt=0, description="Audience reach, millions per month")
    ctr: float = Field(ge=0, le=1, description="Click-through rate [0..1]")
    conversion_rate: float = Field(ge=0, le=1, description="Conversion rate [0..1]")
    brand_awareness: float = Field(ge=0, le=1, description="Brand awareness lift [0..1]")
    cost_per_click: float = Field(gt=0, description="Cost per click, RUB")


class CriteriaWeights(BaseModel):
    reach: float = Field(default=0.20, ge=0, le=1)
    ctr: float = Field(default=0.25, ge=0, le=1)
    conversion_rate: float = Field(default=0.30, ge=0, le=1)
    brand_awareness: float = Field(default=0.15, ge=0, le=1)
    cost_efficiency: float = Field(default=0.10, ge=0, le=1)

    @model_validator(mode="after")
    def non_zero_total(self) -> CriteriaWeights:
        total = (
            self.reach
            + self.ctr
            + self.conversion_rate
            + self.brand_awareness
            + self.cost_efficiency
        )
        if total == 0:
            raise ValueError("Sum of weights must be positive")
        return self

    def as_array(self) -> list[float]:
        return [
            self.reach,
            self.ctr,
            self.conversion_rate,
            self.brand_awareness,
            self.cost_efficiency,
        ]


class MCDMResult(BaseModel):
    channel_names: List[str]
    scores: List[float]
    ranking: List[str]
    distances_to_ideal: List[float]
    distances_to_anti_ideal: List[float]


class GameConfig(BaseModel):
    our_strategies: List[str] = Field(min_length=2)
    competitor_strategies: List[str] = Field(min_length=2)
    payoff_matrix: List[List[float]]

    @model_validator(mode="after")
    def validate_shape(self) -> GameConfig:
        m = len(self.our_strategies)
        n = len(self.competitor_strategies)
        if len(self.payoff_matrix) != m:
            raise ValueError(
                f"payoff_matrix must have {m} rows, got {len(self.payoff_matrix)}"
            )
        for i, row in enumerate(self.payoff_matrix):
            if len(row) != n:
                raise ValueError(
                    f"payoff_matrix row {i} must have {n} cols, got {len(row)}"
                )
        return self


class GameResult(BaseModel):
    our_strategy_names: List[str]
    competitor_strategy_names: List[str]
    row_strategy: List[float]
    col_strategy: List[float]
    game_value: float
    recommended_strategy: str


class AnalysisConfig(BaseModel):
    channels: List[Channel] = Field(min_length=2)
    weights: CriteriaWeights = Field(default_factory=CriteriaWeights)
    game: GameConfig


class AnalysisResult(BaseModel):
    mcdm: MCDMResult
    game: GameResult
    top_channel: str
    recommended_budget_strategy: str
