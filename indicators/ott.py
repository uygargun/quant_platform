"""
OTT (Optimized Trend Tracker) and VAR (Variable Moving Average) helpers.

OTT is a Turkish-origin indicator (Anıl Özekşi) that combines a smoothed
moving average with a trailing-stop-like mechanism.  It produces a support/
resistance line that sticks close to price in trending markets and stays
flat during consolidation.

VAR (Variable Index Dynamic Average — VIDYA variant) adapts its smoothing
speed using a CMO-based efficiency ratio, making it faster in trending
markets and slower in choppy ones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _var_kernel_py(vals: np.ndarray, period: int) -> np.ndarray:
    """VAR recursion (definition). CMO over the last ``period`` values
    (period - 1 differences); NaN differences count as neither up nor down;
    alpha = 2 / (period + 1) * |CMO|; a NaN previous value restarts from the
    current value. Compiled with Numba when available (F-02)."""
    n = len(vals)
    out = np.full(n, np.nan)
    out[0] = vals[0]
    alpha = 2.0 / (period + 1)
    for i in range(1, n):
        start = max(0, i - period + 1)
        ups = 0.0
        downs = 0.0
        for j in range(start + 1, i + 1):
            d = vals[j] - vals[j - 1]
            if d > 0:
                ups += d
            elif d < 0:
                downs -= d
        total = ups + downs
        cmo = abs((ups - downs) / total) if total > 0 else 0.0
        var_alpha = alpha * cmo
        prev = out[i - 1] if not np.isnan(out[i - 1]) else vals[i]
        out[i] = var_alpha * vals[i] + (1 - var_alpha) * prev
    return out


try:
    from numba import njit as _njit
    _var_kernel = _njit(cache=True, nogil=True)(_var_kernel_py)
except ImportError:          # pure-Python fallback (same results, slower)
    _var_kernel = _var_kernel_py


def _var_moving_average(src: pd.Series, period: int) -> pd.Series:
    """Variable Moving Average (VAR / VIDYA-style).

    Uses a Chande Momentum Oscillator to adapt EMA speed. F-02: compiled
    O(n * period) loop instead of a NumPy window per bar; values match the
    previous implementation to ~1e-15 relative on price-level inputs (about
    1e-15 absolute, up to ~2e-12 relative, on zero-centred inputs such as
    returns): only the summation order differs (user decision 2026-12-21).
    """
    n = len(src)
    if n == 0 or period < 1:
        return pd.Series(np.full(n, np.nan), index=src.index)
    vals = np.ascontiguousarray(src.values, dtype=np.float64)
    return pd.Series(_var_kernel(vals, int(period)), index=src.index)


def ott(
    src: pd.Series,
    period: int = 2,
    opt_pct: float = 1.4,
) -> tuple[pd.Series, pd.Series]:
    """Compute OTT (Optimized Trend Tracker).

    Args:
        src:      Source price series (typically close).
        period:   Smoothing period for the VAR moving average.
        opt_pct:  OTT percentage multiplier (controls band width).

    Returns:
        (mov_line, ott_line) — both as pd.Series with same index as *src*.
        ``mov_line`` is the VAR moving average; ``ott_line`` is the OTT value.
        Buy when mov_line crosses above ott_line, sell on cross below.
    """
    mov = _var_moving_average(src, period)
    mov_vals = mov.values.astype(np.float64)
    n = len(mov_vals)

    long_stop = np.full(n, np.nan)
    short_stop = np.full(n, np.nan)
    ott_vals = np.full(n, np.nan)

    pct = opt_pct / 100.0

    if n == 0:
        return mov, pd.Series(ott_vals, index=src.index)

    long_stop[0] = mov_vals[0] * (1 - pct)
    short_stop[0] = mov_vals[0] * (1 + pct)
    ott_vals[0] = long_stop[0]

    for i in range(1, n):
        mv = mov_vals[i]
        mv_prev = mov_vals[i - 1]

        # Long stop: trailing support
        fup = mv * (1 - pct)
        if mv_prev > long_stop[i - 1]:
            long_stop[i] = max(fup, long_stop[i - 1])
        else:
            long_stop[i] = fup

        # Short stop: trailing resistance
        fdn = mv * (1 + pct)
        if mv_prev < short_stop[i - 1]:
            short_stop[i] = min(fdn, short_stop[i - 1])
        else:
            short_stop[i] = fdn

        # OTT selection: use long_stop if MAvg > OTT, else short_stop
        prev_ott = ott_vals[i - 1]
        if mv_prev > prev_ott:
            ott_vals[i] = long_stop[i]
        else:
            ott_vals[i] = short_stop[i]

    ott_series = pd.Series(ott_vals, index=src.index)
    return mov, ott_series


def mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Money Flow Index (0–100 oscillator)."""
    typical = (high + low + close) / 3.0
    raw_flow = typical * volume
    diff = typical.diff()

    pos_flow = pd.Series(
        np.where(diff > 0, raw_flow, 0.0), index=close.index
    )
    neg_flow = pd.Series(
        np.where(diff < 0, raw_flow, 0.0), index=close.index
    )

    pos_sum = pos_flow.rolling(period, min_periods=period).sum()
    neg_sum = neg_flow.rolling(period, min_periods=period).sum()

    ratio = pos_sum / neg_sum.replace(0.0, np.nan)
    result = 100.0 - (100.0 / (1.0 + ratio))
    return result.fillna(50.0)
