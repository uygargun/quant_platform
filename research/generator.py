"""
Layer 1 — Strategy Generation.

Samples diverse indicator combos, rejects highly correlated pairs,
assigns Dirichlet-sampled weights, and builds a flat parameter space
ready for BayesianOptimizer.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from indicators.base import Indicator
from indicators.pool import indicator_pool, sample_indicator_combo
from strategy.indicator_combo import IndicatorComboStrategy


def _to_bayesian_space(values: list) -> list | tuple:
    """Convert a list of candidate values to a Bayesian-friendly space.

    - Single value → keep as categorical [v]
    - All int, range > 0 → (min, max) int range
    - All float, range > 0 → (min, max, "float") float range
    - Mixed / other → keep as categorical list
    """
    if len(values) <= 1:
        return list(values)
    if all(isinstance(v, int) for v in values):
        lo, hi = min(values), max(values)
        if lo < hi:
            return (lo, hi)
    if all(isinstance(v, (int, float)) for v in values):
        lo, hi = min(values), max(values)
        if lo < hi:
            return (float(lo), float(hi), "float")
    return list(values)

# ================================================================== #
#  Candidate strategy (output of the generator)                       #
# ================================================================== #

@dataclass
class CandidateStrategy:
    """A sampled indicator combination ready for optimisation."""

    indicators: list[Indicator]
    weights: dict[str, float]        # indicator_name -> weight
    param_grid: dict[str, list | tuple]  # param space for BayesianOptimizer
    # A-06: discrete grid for GridOptimizer / walk-forward: {name: [values]}
    # or, when larger than max_grid_size (E-05), a seeded list of combos.
    grid: dict[str, list] | list[dict] = field(default_factory=dict)

    @property
    def indicator_names(self) -> list[str]:
        return [ind.name for ind in self.indicators]

    def build_strategy_cls(self) -> type[IndicatorComboStrategy]:
        """Return a bound class compatible with BayesianOptimizer."""
        return IndicatorComboStrategy.bind(self.indicators)


# ================================================================== #
#  Generator                                                          #
# ================================================================== #

class StrategyGenerator:
    """Sample diverse, low-correlation indicator combos.

    Usage:
        gen = StrategyGenerator(seed=42)
        candidate = gen.generate(df)
        # candidate.param_grid  -> for BayesianOptimizer
        # candidate.build_strategy_cls()  -> strategy class
    """

    def __init__(
        self,
        pool: list[Indicator] | None = None,
        min_k: int = 1,
        max_k: int = 5,
        corr_threshold: float = 0.9,
        max_grid_size: int = 200,
        seed: int | None = None,
    ):
        self.pool = list(indicator_pool) if pool is None else list(pool)
        if not self.pool:
            raise ValueError("StrategyGenerator pool is empty")
        self.min_k = min_k
        self.max_k = max_k
        self.corr_threshold = corr_threshold
        self.max_grid_size = max_grid_size
        self.rng = random.Random(seed)
        # Separate stream for grid subsampling (E-05), so max_grid_size does
        # not change which indicator combinations a seed produces.
        self._grid_rng = random.Random(None if seed is None else f"{seed}:grid")
        self._np_rng = np.random.RandomState(
            seed if seed is not None else None,
        )

    def generate(
        self, df: pd.DataFrame, max_attempts: int = 50,
    ) -> CandidateStrategy:
        """Sample indicators, check correlations, build grid.

        The correlation screen compares the indicators' signals at their
        default parameters only (E-05; documented limitation).
        """
        indicators = None
        for _ in range(max_attempts):
            combo = sample_indicator_combo(
                self.pool, self.min_k, self.max_k, rng=self.rng,
            )
            if self._passes_correlation_check(df, combo):
                indicators = combo
                break

        if indicators is None:
            # Fallback: use last sample even if correlated
            indicators = combo

        weights = self._sample_weights(indicators)
        param_grid = self._build_grid(indicators, weights)

        return CandidateStrategy(
            indicators=indicators,
            weights=weights,
            param_grid=param_grid,
            grid=self._build_discrete_grid(indicators, weights),
        )

    # -------------------------------------------------------------- #
    #  internals                                                       #
    # -------------------------------------------------------------- #

    def _passes_correlation_check(
        self, df: pd.DataFrame, indicators: list[Indicator],
    ) -> bool:
        """Return False if any pair of signals correlates above threshold."""
        if len(indicators) < 2:
            return True
        signals = pd.DataFrame(
            {ind.name: ind.generate(df) for ind in indicators},
        )
        corr = signals.corr().abs()
        n = len(indicators)
        for i in range(n):
            for j in range(i + 1, n):
                if corr.iloc[i, j] > self.corr_threshold:
                    return False
        return True

    def _sample_weights(
        self, indicators: list[Indicator],
    ) -> dict[str, float]:
        """Dirichlet-sampled weights (sum to 1, all positive)."""
        raw = self._np_rng.dirichlet(np.ones(len(indicators)))
        return {
            ind.name: round(float(w), 4)
            for ind, w in zip(indicators, raw)
        }

    def _build_discrete_grid(
        self,
        indicators: list[Indicator],
        weights: dict[str, float],
    ) -> dict[str, list] | list[dict]:
        """Discrete grid (A-06): each indicator's declared values (not their
        range endpoints) plus the stop-loss / take-profit lists. When the
        product exceeds max_grid_size it is replaced by max_grid_size
        combinations drawn without replacement with the generator's seed
        (E-05)."""
        grid: dict[str, list] = {}
        for ind in indicators:
            grid[f"w__{ind.name}"] = [weights[ind.name]]
            for k, v in ind.param_space.items():
                grid[f"{ind.name}__{k}"] = list(v)
        grid["stop_loss_pct"] = [None, 0.02, 0.03, 0.05, 0.07, 0.10]
        grid["take_profit_pct"] = [None, 0.03, 0.05, 0.08, 0.10, 0.15]
        sizes = [len(v) for v in grid.values()]
        total = int(np.prod(sizes))
        if total <= self.max_grid_size:
            return grid
        keys = list(grid)
        picks = self._grid_rng.sample(range(total), self.max_grid_size)
        combos = []
        for flat in picks:                       # mixed-radix decode of the index
            combo, rem = {}, flat
            for k, size in zip(reversed(keys), reversed(sizes)):
                rem, j = divmod(rem, size)
                combo[k] = grid[k][j]
            combos.append({k: combo[k] for k in keys})
        return combos

    def _build_grid(
        self,
        indicators: list[Indicator],
        weights: dict[str, float],
    ) -> dict[str, list | tuple]:
        """Flat param space: w__ keys (fixed) + indicator__param keys.

        Weight params stay as single-value categorical lists.
        Numeric indicator params are converted to ranges for Bayesian
        exploration: int lists → (min, max), float lists → (min, max, "float").
        Also includes stop_loss_pct and take_profit_pct as optimizable
        config params (None = disabled).
        """
        space: dict[str, list | tuple] = {}
        for ind in indicators:
            space[f"w__{ind.name}"] = [weights[ind.name]]
            for k, v in ind.param_space.items():
                space[f"{ind.name}__{k}"] = _to_bayesian_space(v)

        # Risk management params: None = disabled, float values = enabled
        space["stop_loss_pct"] = [None, 0.02, 0.03, 0.05, 0.07, 0.10]
        space["take_profit_pct"] = [None, 0.03, 0.05, 0.08, 0.10, 0.15]
        return space
