"""
OTT-family indicators: AlphaTrend, Firsatci, ROTT, Risotto.

All four originated in the Turkish quantitative trading community and
rely on the OTT (Optimized Trend Tracker) mechanism in various ways.

Signals follow the standard [-1, 1] convention:
  +1 = strong buy, -1 = strong sell, 0 = neutral / warmup.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from indicators.base import Category, Indicator
from indicators.ott import _var_moving_average, mfi, ott
from models.data_requirements import DataField, DataRequirementError, volume_problem


def _causal_std_norm(close: pd.Series, window: int) -> pd.Series:
    """Rolling std (min 1 bar) with a causal zero-std fallback.

    A window whose max equals its min is flat and counts as std 0 (OTT-4):
    pandas' online rolling variance can leave a ~1e-9 residue there instead
    of 0, which used to slip past an exact ``== 0`` test and saturate the
    signal. Zeros are replaced by the expanding mean over bars 0..t, never a
    whole-series statistic (OTT-2, OTT-3).

    Known edge cases (pre-existing, outside OTT-4): a series flat from bar 0
    has an expanding mean of 0, so a nonzero distance divided by it saturates
    to +-1 after warm-up; a window with a single non-NaN value (std NaN) is
    also given the expanding mean.
    """
    norm = close.rolling(window, min_periods=1).std()
    flat = (close.rolling(window, min_periods=1).max()
            == close.rolling(window, min_periods=1).min()) & norm.notna()
    norm = norm.mask(flat, 0.0)
    return norm.replace(0.0, np.nan).fillna(norm.expanding().mean())


# ── AlphaTrend ──────────────────────────────────────────────────────


class AlphaTrend(Indicator):
    """AlphaTrend — adaptive trend tracker using ATR and MFI/RSI.

    Logic:
      - Compute momentum oscillator (MFI or RSI).
      - If mom >= 50: upT = Low - ATR*coeff  (bullish trailing stop)
      - If mom < 50:  downT = High + ATR*coeff (bearish trailing stop)
      - AlphaTrend = recursive max/min of upT/downT vs previous value.
      - Buy when AlphaTrend crosses above AlphaTrend[2-bars-ago].
      - Sell when AlphaTrend crosses below AlphaTrend[2-bars-ago].

    Signal is continuous: distance between current and lagged AlphaTrend
    normalised by ATR gives smooth [-1, 1] output.
    """

    name = "alpha_trend"
    category = Category.TREND
    # MFI mode (the only param_space value) needs traded volume (A-new-1).
    data_requirements = frozenset({DataField.TRADED_VOLUME})
    param_space: dict[str, list[Any]] = {
        "coeff": [1.0, 1.5, 2.0],
        "period": [10, 14, 21],
        "use_mfi": [1],  # 1 = MFI, 0 = RSI
    }

    def generate(self, df: pd.DataFrame, **params) -> pd.Series:
        coeff = float(params.get("coeff", self.param_space["coeff"][0]))
        period = int(params.get("period", self.param_space["period"][0]))
        use_mfi = int(params.get("use_mfi", self.param_space["use_mfi"][0]))
        warmup = period + 3

        # Momentum oscillator. MFI without traded volume would be 50 on every
        # bar (bullish branch only), so it raises instead (A-new-1). use_mfi=0
        # (RSI) is never chosen automatically. The data_requirements
        # declaration is static, so the services and the pools exclude
        # AlphaTrend as a whole on data without traded volume; RSI mode there
        # is reachable only by calling generate(use_mfi=0) directly.
        if use_mfi:
            problem = volume_problem(df["volume"] if "volume" in df.columns else None)
            if problem:
                raise DataRequirementError(
                    f"alpha_trend (use_mfi=1) requires traded volume: {problem}"
                )
            mom = mfi(df["high"], df["low"], df["close"], df["volume"], period)
        else:
            mom = _rsi_raw(df["close"], period)

        # ATR
        atr = _atr_raw(df["high"], df["low"], df["close"], period)

        # upT and downT
        up_t = df["low"] - atr * coeff
        down_t = df["high"] + atr * coeff

        # Recursive AlphaTrend
        n = len(df)
        at = np.full(n, np.nan)
        at[0] = float(df["close"].iloc[0])

        mom_vals = mom.values
        up_vals = up_t.values
        down_vals = down_t.values

        for i in range(1, n):
            prev = at[i - 1]
            if np.isnan(mom_vals[i]) or np.isnan(up_vals[i]):
                at[i] = prev
                continue
            if mom_vals[i] >= 50:
                at[i] = max(up_vals[i], prev) if up_vals[i] < prev else up_vals[i]
            else:
                at[i] = min(down_vals[i], prev) if down_vals[i] > prev else down_vals[i]

        at_series = pd.Series(at, index=df.index)
        at_lag2 = at_series.shift(2)

        # Continuous signal: normalise cross distance by ATR
        diff = at_series - at_lag2
        # Zero-ATR fallback must be causal: use the mean ATR over bars 0..t only
        # (expanding), not over the whole series, which would leak future bars into
        # past values (OTT-1). This equals what the previous whole-series fill gave
        # on data ending at bar t, so live bar-by-bar behaviour is unchanged.
        atr_safe = atr.replace(0.0, np.nan).fillna(atr.expanding().mean())
        signal = (diff / atr_safe).clip(-1.0, 1.0)

        return self._clip_and_fill(signal, warmup=warmup)


# ── Firsatci (Opportunistic Trend) ──────────────────────────────────


class Firsatci(Indicator):
    """Firsatci Trend — dual-OTT opportunistic trading range.

    Logic:
      - Compute two OTTs with different periods/opt values (fast & major).
      - Firsatci line = (OTT_fast + OTT_fast[-100] - OTT_major[-100]
                         + OTT_fast[-100]) / 2
        Simplified: midpoint of current fast OTT and its reflected
        historical distance from the major OTT.
      - Signal: VAR(close) above Firsatci -> bullish, below -> bearish.

    For shorter lookbacks (no 100-bar history available), we scale down
    to use available bars.
    """

    name = "firsatci"
    category = Category.TREND
    param_space: dict[str, list[Any]] = {
        "fast_period": [20, 30],
        "fast_opt": [3.0, 4.0],
        "major_period": [20, 30],
        "major_opt": [7.0, 8.0],
        "var_period": [20],
        "lookback": [50, 100],
    }

    def generate(self, df: pd.DataFrame, **params) -> pd.Series:
        fast_p = int(params.get("fast_period", self.param_space["fast_period"][0]))
        fast_o = float(params.get("fast_opt", self.param_space["fast_opt"][0]))
        major_p = int(params.get("major_period", self.param_space["major_period"][0]))
        major_o = float(params.get("major_opt", self.param_space["major_opt"][0]))
        var_p = int(params.get("var_period", self.param_space["var_period"][0]))
        lb = int(params.get("lookback", self.param_space["lookback"][0]))
        warmup = max(fast_p, major_p, var_p) + lb

        _, ott_fast = ott(df["close"], fast_p, fast_o)
        _, ott_major = ott(df["close"], major_p, major_o)

        ott_fast_lag = ott_fast.shift(lb)
        ott_major_lag = ott_major.shift(lb)

        # Firsatci line: (OTT_fast + OTT_fast_lag
        #                 - OTT_major_lag + OTT_fast_lag) / 2
        # = (OTT_fast + 2*OTT_fast_lag - OTT_major_lag) / 2
        f_line = (ott_fast + 2 * ott_fast_lag - ott_major_lag) / 2

        # Signal: VAR(close) vs Firsatci line
        var_close = _var_moving_average(df["close"], var_p)

        diff = var_close - f_line
        # Causal zero-std fallback (OTT-2), flat windows detected exactly (OTT-4).
        norm = _causal_std_norm(df["close"], var_p)
        signal = (diff / norm).clip(-1.0, 1.0)

        return self._clip_and_fill(signal, warmup=warmup)


# ── ROTT ────────────────────────────────────────────────────────────


class ROTT(Indicator):
    """ROTT — 2× long-period VAR moving average with OTT overlay.

    Logic:
      - Compute a long-period VAR moving average of close.
      - Feed 2 × MOV into OTT to get the OTT line.
      - ROTT_mov = 2 × MOV(close, x1, VAR)
      - Buy when ROTT_mov crosses above OTT.
      - Sell when ROTT_mov crosses below OTT.

    The 2× amplification makes the line more responsive to trend changes
    while OTT provides the lagging reference.
    """

    name = "rott"
    category = Category.TREND
    param_space: dict[str, list[Any]] = {
        "mov_period": [500, 1000],
        "ott_period": [2, 3],
        "ott_opt": [1.4, 2.0],
    }

    def generate(self, df: pd.DataFrame, **params) -> pd.Series:
        mov_p = int(params.get("mov_period", self.param_space["mov_period"][0]))
        ott_p = int(params.get("ott_period", self.param_space["ott_period"][0]))
        ott_o = float(params.get("ott_opt", self.param_space["ott_opt"][0]))
        warmup = mov_p + ott_p

        var_mov = _var_moving_average(df["close"], mov_p)

        # Feed 2× MOV into OTT
        double_mov = 2 * var_mov
        _, ott_line = ott(double_mov, ott_p, ott_o)

        # Signal: normalised distance between ROTT_mov and OTT
        diff = double_mov - ott_line
        # Fixed 50-bar window and causal zero-std fallback (OTT-3): a window of
        # min(50, len(df) // 2) or a whole-series mean would make past values
        # depend on how many bars follow. Identical to the old output on any
        # series of >= 100 bars apart from the zero-std fill, which now equals
        # (up to float summation order) what the old fill gave on data ending at t.
        norm = _causal_std_norm(df["close"], 50)
        signal = (diff / norm).clip(-1.0, 1.0)

        return self._clip_and_fill(signal, warmup=warmup)


# ── Risotto ─────────────────────────────────────────────────────────


class Risotto(Indicator):
    """Risotto — RSI smoothed with VAR, then tracked by OTT.

    Logic:
      - Compute RSI(close, rsi_period).
      - Smooth with VAR moving average: MOV(RSI, mov_period, VAR).
      - Add 1000 offset to keep values positive (standard Risotto trick).
      - Apply OTT to the shifted MovR line.
      - MovR = VAR(RSI) + 1000
      - Buy when MovR crosses above OTT(MovR).
      - Sell when MovR crosses below OTT(MovR).
    """

    name = "risotto"
    category = Category.MOMENTUM
    param_space: dict[str, list[Any]] = {
        "rsi_period": [10, 14, 21],
        "mov_period": [3, 5, 8],
        "ott_period": [2, 3],
        "ott_opt": [1.4, 2.0],
    }

    def generate(self, df: pd.DataFrame, **params) -> pd.Series:
        rsi_p = int(params.get("rsi_period", self.param_space["rsi_period"][0]))
        mov_p = int(params.get("mov_period", self.param_space["mov_period"][0]))
        ott_p = int(params.get("ott_period", self.param_space["ott_period"][0]))
        ott_o = float(params.get("ott_opt", self.param_space["ott_opt"][0]))
        warmup = rsi_p + mov_p + ott_p

        rsi_vals = _rsi_raw(df["close"], rsi_p)

        # Smooth RSI with VAR moving average
        mov_r = _var_moving_average(rsi_vals, mov_p)

        # Add 1000 offset (standard in Risotto)
        mov_r_shifted = mov_r + 1000

        # Apply OTT
        _, ott_line = ott(mov_r_shifted, ott_p, ott_o)

        # Signal: normalised cross of MovR vs OTT
        diff = mov_r_shifted - ott_line
        # Scale by a fixed denominator since both lines are ~1000-level
        signal = (diff / 5.0).clip(-1.0, 1.0)

        return self._clip_and_fill(signal, warmup=warmup)


# ── Private helpers ─────────────────────────────────────────────────


def _rsi_raw(close: pd.Series, period: int) -> pd.Series:
    """Standard RSI (0–100), used internally."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def _atr_raw(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int
) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = np.maximum(
        np.maximum(high - low, (high - prev_close).abs()),
        (low - prev_close).abs(),
    )
    return tr.rolling(period, min_periods=period).mean().fillna(0.0)
