"""
Abstract base for all strategies (alpha models).

Strategies are pure transforms: prices in -> signals out.
They know nothing about capital, fills, or slippage.

Signals are continuous floats representing target portfolio weight:
   0.5  = allocate 50% of equity long
  -0.3  = allocate 30% of equity short
   0.0  = no position
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from models.data_requirements import DataField


def hold_positions(enter_long, enter_short, exit_long, exit_short) -> np.ndarray:
    """Stateful +1 / -1 / 0 position from per-bar boolean conditions.

    An entry opens (or flips into) that side and takes priority over exits;
    an open long closes on ``exit_long``, an open short on ``exit_short``;
    otherwise the position is held. Causal: bar t uses bars <= t only.
    """
    el, es = np.asarray(enter_long, bool), np.asarray(enter_short, bool)
    xl, xs = np.asarray(exit_long, bool), np.asarray(exit_short, bool)
    out = np.zeros(len(el))
    pos = 0.0
    for t in range(len(el)):
        if el[t]:
            pos = 1.0
        elif es[t]:
            pos = -1.0
        elif (pos > 0 and xl[t]) or (pos < 0 and xs[t]):
            pos = 0.0
        out[t] = pos
    return out


class BaseStrategy(ABC):

    # Data the strategy needs beyond OHLC (A-new-1).
    data_requirements: frozenset[DataField] = frozenset()

    @classmethod
    def data_requirement_sources(cls) -> dict[str, frozenset[DataField]]:
        """Requirements per component, for error messages."""
        return {f"strategy {cls.__name__}": cls.data_requirements}

    def __init__(self, params: dict | None = None):
        self.params = params or {}

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Args:
            df: Validated OHLCV DataFrame with DatetimeIndex.

        Returns:
            DataFrame with same index containing at minimum a 'signal' column.
            Values are continuous floats (target weight of equity).
        """
        ...

    def __call__(self, df: pd.DataFrame) -> pd.DataFrame:
        """Shorthand: strategy(df) instead of strategy.generate_signals(df)."""
        signals = self.generate_signals(df)
        self._validate_output(df, signals)
        return signals

    @staticmethod
    def _validate_output(df: pd.DataFrame, signals: pd.DataFrame) -> None:
        if "signal" not in signals.columns:
            raise ValueError("Strategy output must contain a 'signal' column")
        if not signals.index.equals(df.index):
            raise ValueError("Signal index must match input DataFrame index")
