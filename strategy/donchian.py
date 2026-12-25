"""
Donchian Channel Breakout strategy.

Params:
  period: int — channel lookback period (default 20)
  signal_mode: str — "continuous" or "binary" (default "continuous")

Signal logic:
  Continuous mode: position of the close in the channel of bars t-period+1..t
  (inclusive of bar t, as before), clipped to [-1, 1]: a channel-position
  oscillator, not a breakout rule. The upper / lower / mid columns are this
  channel.
  Binary mode (A-09): stop-and-reverse breakout on the channel of the PRIOR
  period bars (t-period .. t-1): long from a close strictly above its high
  until a close strictly below its low, then short until a close strictly
  above its high. An inclusive channel could never be broken by the close.
  Warmup period outputs 0.0.
"""
from __future__ import annotations

import pandas as pd

from strategy.base import BaseStrategy, hold_positions


class DonchianBreakout(BaseStrategy):
    """Donchian channel breakout — trend following on N-period high/low."""

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        period = int(self.params.get("period", 20))
        mode = str(self.params.get("signal_mode", "continuous"))

        upper = df["high"].rolling(period).max()
        lower = df["low"].rolling(period).min()
        mid = (upper + lower) / 2.0
        width = upper - lower

        close = df["close"]

        if mode == "binary":
            # Prior channel (A-09); a NaN channel compares False.
            up, down = close > upper.shift(1), close < lower.shift(1)
            signal = pd.Series(hold_positions(up, down, down, up), index=df.index)
        else:
            # Continuous: distance from midpoint normalized by half-width
            half_width = width / 2.0
            raw = (close - mid) / half_width.replace(0, float("nan"))
            signal = raw.clip(-1.0, 1.0).fillna(0.0)

        # Warmup
        signal.iloc[:period] = 0.0
        signal = signal.fillna(0.0)

        return pd.DataFrame(
            {"signal": signal, "upper": upper, "lower": lower, "mid": mid},
            index=df.index,
        )
