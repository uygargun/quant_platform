"""Tests for strategy layer — base contract + concrete strategies."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from strategy.base import BaseStrategy
from strategy.rsi import RSI
from strategy.sma_cross import SMACross


def _make_trending_up(n: int = 100) -> pd.DataFrame:
    """Price data with a clear uptrend — fast SMA should cross above slow."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 100.0 + np.arange(n, dtype=float) * 0.5  # steady climb
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + rng.uniform(0, 1, n),
            "low": close - rng.uniform(0, 1, n),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        },
        index=idx,
    )


def _make_ranging(n: int = 200) -> pd.DataFrame:
    """Oscillating price data — RSI should hit oversold/overbought."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = 100.0 + 10.0 * np.sin(np.linspace(0, 8 * np.pi, n))
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + abs(rng.standard_normal(n)),
            "low": close - abs(rng.standard_normal(n)),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        },
        index=idx,
    )


# --- BaseStrategy contract ---

def test_cannot_instantiate_base():
    with pytest.raises(TypeError):
        BaseStrategy()


def test_callable_shorthand():
    strat = SMACross({"fast": 5, "slow": 10})
    df = _make_trending_up()
    signals = strat(df)  # __call__
    assert "signal" in signals.columns


def test_validate_rejects_missing_signal_col():
    class BadStrategy(BaseStrategy):
        def generate_signals(self, df):
            return pd.DataFrame({"wrong": [0.0] * len(df)}, index=df.index)

    strat = BadStrategy()
    df = _make_trending_up()
    with pytest.raises(ValueError, match="signal"):
        strat(df)


def test_validate_rejects_index_mismatch():
    class BadIndex(BaseStrategy):
        def generate_signals(self, df):
            bad_idx = pd.date_range("2099-01-01", periods=len(df), freq="h", tz="UTC")
            return pd.DataFrame({"signal": [0.0] * len(df)}, index=bad_idx)

    strat = BadIndex()
    df = _make_trending_up()
    with pytest.raises(ValueError, match="index"):
        strat(df)


# --- SMA Crossover ---

def test_sma_cross_output_shape():
    strat = SMACross({"fast": 5, "slow": 10})
    df = _make_trending_up()
    signals = strat(df)

    assert len(signals) == len(df)
    assert signals.index.equals(df.index)
    assert set(signals.columns) >= {"signal", "fast_sma", "slow_sma"}


def test_sma_cross_warmup_is_flat():
    slow = 10
    strat = SMACross({"fast": 5, "slow": slow})
    df = _make_trending_up()
    signals = strat(df)

    warmup = signals["signal"].iloc[: slow - 1]
    assert (warmup == 0.0).all()


def test_sma_cross_goes_long_on_uptrend():
    strat = SMACross({"fast": 5, "slow": 10})
    df = _make_trending_up()
    signals = strat(df)

    # After warmup, a clear uptrend should produce mostly positive (long) signals
    post_warmup = signals["signal"].iloc[10:]
    assert (post_warmup > 0).mean() > 0.8


def test_sma_cross_values_bounded():
    """Continuous signals must be in [-1, 1]."""
    strat = SMACross({"fast": 5, "slow": 10})
    df = _make_trending_up()
    signals = strat(df)
    assert (signals["signal"] >= -1.0).all()
    assert (signals["signal"] <= 1.0).all()


# --- RSI ---

def test_rsi_output_shape():
    strat = RSI({"period": 14, "oversold": 30, "overbought": 70})
    df = _make_ranging()
    signals = strat(df)

    assert len(signals) == len(df)
    assert signals.index.equals(df.index)
    assert set(signals.columns) >= {"signal", "rsi"}


def test_rsi_warmup_is_flat():
    period = 14
    strat = RSI({"period": period})
    df = _make_ranging()
    signals = strat(df)

    warmup = signals["signal"].iloc[:period]
    assert (warmup == 0.0).all()


def test_rsi_generates_both_long_and_short():
    strat = RSI({"period": 14, "oversold": 30, "overbought": 70})
    df = _make_ranging()
    signals = strat(df)

    unique = set(signals["signal"].unique())
    assert 1.0 in unique, "RSI should go long on oscillating data"
    assert -1.0 in unique, "RSI should go short on oscillating data"


def test_rsi_values_bounded():
    strat = RSI({"period": 14})
    df = _make_ranging()
    signals = strat(df)

    rsi_valid = signals["rsi"].dropna()
    assert (rsi_valid >= 0).all() and (rsi_valid <= 100).all()


# ── Batch B3: A-08 (binary combo), A-09 (Donchian), A-10 (z-score) ────

from indicators import SMACrossover  # noqa: E402
from indicators.base import Category, Indicator  # noqa: E402
from strategy.donchian import DonchianBreakout  # noqa: E402
from strategy.indicator_combo import IndicatorComboStrategy  # noqa: E402
from strategy.zscore import ZScoreMeanReversion  # noqa: E402


def _walk(n=600, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                         "volume": 1.0}, index=idx)


class _Const(Indicator):
    category = Category.MOMENTUM
    param_space: dict = {}

    def __init__(self, name, value):
        self.name, self.value = name, value

    def generate(self, df, **params):
        return pd.Series(self.value, index=df.index)


class TestBinaryCombo:
    """A-08. Definition: binary signal = sign(combined); a combined value of
    0 (warm-up, cancelling votes) is flat, never short. |combined| <= 1e-12
    counts as 0 (numerical cancellation)."""

    def test_flat_during_warmup(self):
        """SMA(10/100) is 0 during its warm-up, so the binary combo is 0
        there (old: all -1)."""
        df = _walk()
        ind = SMACrossover()
        raw = ind.generate(df, fast=10, slow=100)
        sig = IndicatorComboStrategy(
            params={"signal_mode": "binary", "sma_crossover__fast": 10,
                    "sma_crossover__slow": 100}, indicators=[ind])(df)["signal"]
        assert (raw.iloc[:99] == 0).all()
        assert (sig[raw == 0] == 0).all()
        np.testing.assert_array_equal(sig[raw != 0].values, np.sign(raw[raw != 0]).values)

    @pytest.mark.parametrize("a, b, expected", [(0.4, -0.4, 0.0), (0.4, -0.1, 1.0),
                                                (-0.4, 0.1, -1.0), (2e-11, 0.0, 1.0),
                                                (2e-12, 0.0, 0.0), (np.nan, 0.0, 0.0)])
    def test_sign_of_combined(self, a, b, expected):
        """Equal weights 0.5 / 0.5: combined = 0.5a + 0.5b; 0.4 - 0.4 = 0 is
        flat (old: -1)."""
        df = _walk(50)
        sig = IndicatorComboStrategy(params={"signal_mode": "binary"},
                                     indicators=[_Const("p", a), _Const("q", b)])(df)["signal"]
        assert (sig == expected).all()


def _donchian_case():
    c = np.array([10, 11, 12, 11, 13, 12, 9, 10, 8], float)
    idx = pd.date_range("2020-01-01", periods=len(c), freq="D")
    return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c,
                         "volume": 1.0}, index=idx)


class TestDonchian:
    """A-09. Definition: the channel at bar t is the max high / min low of
    the PRIOR period bars (t-period .. t-1). Binary: long from the first close
    above the prior high, held until a close below the prior low (then short,
    held until a close above the prior high)."""

    def test_hand_case_binary(self):
        """period 3, highs = close + 0.5, lows = close - 0.5:
        bar 3: prior high 12.5, close 11 -> no entry (0)
        bar 4: prior high max(11.5, 12.5, 11.5) = 12.5 < 13 -> long
        bar 5: inside (prior low 10.5 < 12 < 13.5) -> hold long
        bar 6: prior low min(10.5, 12.5, 11.5) = 10.5 > 9 -> short
        bar 7: inside (8.5 < 10 < 13.5) -> hold short; bar 8: 8 < 8.5 -> short.
        Old (channel includes bar t): close never exceeds its own high -> 0s."""
        sig = DonchianBreakout({"period": 3, "signal_mode": "binary"})(_donchian_case())["signal"]
        assert list(sig.values) == [0, 0, 0, 0, 1, 1, -1, -1, -1]

    def test_continuous_mode_and_columns_unchanged(self):
        """Continuous mode keeps the inclusive channel (it was causal and
        bounded; not part of A-09): bar 4 upper = max(12.5, 11.5, 13.5)."""
        out = DonchianBreakout({"period": 3})(_donchian_case())
        assert out["upper"].iloc[4] == 13.5 and out["lower"].iloc[6] == 8.5
        c, mid, half = 13.0, (13.5 + 10.5) / 2, (13.5 - 10.5) / 2
        assert out["signal"].iloc[4] == pytest.approx((c - mid) / half)

    @pytest.mark.parametrize("side", ["upper", "lower"])
    def test_close_on_the_prior_channel_does_not_break_it(self, side):
        """Strict breaks: bar 4 closes exactly at the prior high 12.5 (no
        long) or exactly at the prior low min(10.5, 11.5, 10.5) = 10.5 (no short)."""
        df = _donchian_case()
        df.loc[df.index[4], "close"] = 12.5 if side == "upper" else 10.5
        df.loc[df.index[4], "high"] = df["close"].iloc[4] + 0.5
        df.loc[df.index[4], "low"] = df["close"].iloc[4] - 0.5
        sig = DonchianBreakout({"period": 3, "signal_mode": "binary"})(df)["signal"]
        assert sig.iloc[4] == 0

    def test_binary_fires_on_real_breakouts(self):
        """On a random walk: long on every close above the prior 20-bar high,
        short on every close below the prior low (old: never non-zero), and
        the signal changes only on a breakout bar (held otherwise)."""
        df = _walk(1500)
        sig = DonchianBreakout({"period": 20, "signal_mode": "binary"})(df)["signal"]
        up = df["close"] > df["high"].rolling(20).max().shift(1)
        down = df["close"] < df["low"].rolling(20).min().shift(1)
        assert up.sum() > 0 and (sig[up] == 1).all() and (sig[down] == -1).all()
        changed = sig.ne(sig.shift(1)) & (np.arange(len(sig)) > 0)
        assert (up | down)[changed].all()


def _zscore_oracle(z, entry, exit_, warm):
    out, pos = np.zeros(len(z)), 0.0
    for t in range(len(z)):
        if t < warm:
            pos = 0.0
        elif z[t] >= entry:
            pos = -1.0
        elif z[t] <= -entry:
            pos = 1.0
        elif (pos > 0 and z[t] > -exit_) or (pos < 0 and z[t] < exit_):
            pos = 0.0
        out[t] = pos
    return out


class TestZScoreHysteresis:
    """A-10. Definition: enter short at z >= entry_z, long at z <= -entry_z;
    hold until reversion: a long exits when z > -exit_z (back inside the exit
    band or across the mean), a short when z < exit_z; an opposite entry
    flips. Flat during the lookback warm-up."""

    @pytest.mark.parametrize("exit_z", [0.0, 0.5, 1.5])
    def test_matches_definition(self, exit_z):
        df = _walk(1500)
        out = ZScoreMeanReversion({"lookback": 20, "entry_z": 2.0, "exit_z": exit_z,
                                   "signal_mode": "binary"})(df)
        expected = _zscore_oracle(out["z_score"].to_numpy(), 2.0, exit_z, 20)
        np.testing.assert_array_equal(out["signal"].to_numpy(), expected)

    def test_position_persists_between_exit_and_entry(self):
        """entry 2 / exit 0.5: after an entry, bars with 0.5 < |z| < 2 on the
        same side keep the position (old: flat there)."""
        df = _walk(1500)
        out = ZScoreMeanReversion({"lookback": 20, "entry_z": 2.0, "exit_z": 0.5,
                                   "signal_mode": "binary"})(df)
        z, s = out["z_score"], out["signal"]
        held = (s.shift(1) == 1) & (s == 1) & (z > -2.0) & (z < -0.5)
        assert held.sum() > 0

    def test_hand_case_boundaries(self):
        """lookback 3, closes 10,10,10,10,9,9,9,10,10,8. A window (a, a, b)
        has z = +-2/sqrt(3) = +-1.1547, a window (a, b, b) |z| = 0.5774, a
        constant window std 0 -> z 0. entry 1.1, exit 0.5:
        expected [0,0,0,0,1,1,0,-1,-1,1] (old stateless: [0,0,0,0,1,0,0,-1,0,1])."""
        c = np.array([10, 10, 10, 10, 9, 9, 9, 10, 10, 8], float)
        idx = pd.date_range("2020-01-01", periods=len(c), freq="D")
        df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)
        run = lambda e, x: ZScoreMeanReversion(  # noqa: E731
            {"lookback": 3, "entry_z": e, "exit_z": x, "signal_mode": "binary"})(df)
        out = run(1.1, 0.5)
        assert list(out["signal"]) == [0, 0, 0, 0, 1, 1, 0, -1, -1, 1]
        z4, z5 = abs(out["z_score"].iloc[4]), abs(out["z_score"].iloc[5])
        assert run(z4, 0.5)["signal"].iloc[4] == 1          # entry inclusive
        assert run(1.1, z5)["signal"].iloc[5] == 1          # exit strict: holds
        assert run(1.1, 0.0)["signal"].iloc[6] == 1         # std 0 -> z 0 holds at exit 0
        assert (run(2.0, 2.5)["signal"] == run(2.0, 3.0)["signal"]).all()  # exit >= entry

    def test_exit_z_changes_the_signal(self):
        df = _walk(1500)
        a, b = (ZScoreMeanReversion({"lookback": 20, "entry_z": 2.0, "exit_z": e,
                                     "signal_mode": "binary"})(df)["signal"] for e in (0.0, 1.5))
        assert not a.equals(b)
