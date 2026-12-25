"""Tests for OTT helpers and OTT-family indicators."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from indicators.ott import _var_moving_average, mfi, ott
from indicators.ott_family import ROTT, AlphaTrend, Firsatci, Risotto


def _make_ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Synthetic OHLCV with a mild uptrend."""
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2024-01-02", periods=n, freq="B")
    rets = rng.normal(0.0005, 0.01, n)
    rets[0] = 0
    close = 100 * np.cumprod(1 + rets)
    return pd.DataFrame({
        "open": close * 0.999,
        "high": close * (1 + rng.uniform(0.001, 0.01, n)),
        "low": close * (1 - rng.uniform(0.001, 0.01, n)),
        "close": close,
        "volume": rng.uniform(1e5, 1e6, n),
    }, index=dates)


# ─── OTT helpers ────────────────────────────────────────────────────


class TestVarMovingAverage:
    def test_output_length(self):
        s = pd.Series(np.random.randn(100))
        result = _var_moving_average(s, 10)
        assert len(result) == 100

    def test_first_value_equals_source(self):
        s = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0])
        result = _var_moving_average(s, 3)
        assert result.iloc[0] == 10.0

    def test_smoothing_effect(self):
        """VAR should be smoother than raw data."""
        rng = np.random.RandomState(7)
        noisy = pd.Series(100 + np.cumsum(rng.normal(0, 1, 200)))
        smoothed = _var_moving_average(noisy, 20)
        assert smoothed.diff().std() < noisy.diff().std()

    def test_empty_series(self):
        result = _var_moving_average(pd.Series(dtype=float), 10)
        assert len(result) == 0


class TestOTT:
    def test_returns_two_series(self):
        s = pd.Series(np.random.randn(100).cumsum() + 100)
        mov, ott_line = ott(s, period=2, opt_pct=1.4)
        assert len(mov) == 100
        assert len(ott_line) == 100

    def test_ott_tracks_price(self):
        """OTT should stay within a reasonable band of the mov line."""
        df = _make_ohlcv(200)
        mov, ott_line = ott(df["close"], period=5, opt_pct=2.0)
        # After warmup, OTT shouldn't deviate more than ~10% from MOV
        diff_pct = ((ott_line - mov) / mov).dropna().abs()
        assert diff_pct.iloc[20:].max() < 0.10

    def test_empty_source(self):
        mov, ott_line = ott(pd.Series(dtype=float), 2, 1.4)
        assert len(mov) == 0
        assert len(ott_line) == 0


class TestMFI:
    def test_range(self):
        df = _make_ohlcv(100)
        result = mfi(df["high"], df["low"], df["close"], df["volume"], 14)
        assert result.min() >= 0
        assert result.max() <= 100

    def test_length(self):
        df = _make_ohlcv(50)
        result = mfi(df["high"], df["low"], df["close"], df["volume"], 10)
        assert len(result) == 50


# ─── AlphaTrend ─────────────────────────────────────────────────────


class TestAlphaTrend:
    def test_output_shape(self):
        df = _make_ohlcv(200)
        ind = AlphaTrend()
        signal = ind.generate(df)
        assert len(signal) == len(df)

    def test_output_range(self):
        df = _make_ohlcv(200)
        ind = AlphaTrend()
        signal = ind.generate(df)
        assert signal.min() >= -1.0
        assert signal.max() <= 1.0

    def test_warmup_is_zero(self):
        df = _make_ohlcv(200)
        ind = AlphaTrend()
        signal = ind.generate(df, period=14, coeff=1.0)
        # First `period + 3` bars should be zero
        assert (signal.iloc[:17] == 0.0).all()

    def test_no_nans(self):
        df = _make_ohlcv(200)
        signal = AlphaTrend().generate(df)
        assert not signal.isna().any()

    def test_with_rsi_mode(self):
        df = _make_ohlcv(200)
        signal = AlphaTrend().generate(df, use_mfi=0)
        assert len(signal) == 200
        assert not signal.isna().any()

    def test_different_params_change_signal(self):
        df = _make_ohlcv(200)
        ind = AlphaTrend()
        s1 = ind.generate(df, coeff=1.0, period=10)
        s2 = ind.generate(df, coeff=2.0, period=10)
        # Different coeff should produce different signals
        assert not s1.equals(s2)


# ─── Firsatci ───────────────────────────────────────────────────────


class TestAlphaTrendCausality:
    """OTT-1: AlphaTrend must not use future bars (audit 2026-12-17).

    Definition (causality): the signal at bar t may depend only on bars 0..t, i.e.
    generate(df)[t] == generate(df.iloc[:k])[t] for every k > t.

    Defect: when rolling ATR == 0, the code divided by atr.mean() over the WHOLE
    series, so appending future bars changed past values.
    """

    # Hand derivation (period=2, coeff=0.1, use_mfi=1, volume=1):
    #   close = 10 11 12 13 14 15 15 15 15 | 57   (bar 9 is the "future" bar)
    #   low   =  6  7  8  9 10 11 15 15 15 | 15;  high = close
    #   no down moves -> MFI = 50 every bar -> bullish branch always
    #   TR  = [NaN,4,4,4,4,4,0,0,0,42]; ATR(2) after fillna(0) = [0,0,4,4,4,4,2,0,0,21]
    #   AT  = max(low - 0.1*ATR, AT_prev) = [10,10,10,10,10,10.6,14.8,15,15,15]
    #   diff = AT - AT[t-2]: bar5 0.6, bar6 4.8, bar7 4.4, bar8 0.2, bar9 0
    #   bars 5,6,9 have ATR>0: 0.6/4 = 0.15; 4.8/2 -> clip 1.0; 0
    #   bars 7,8 have ATR==0 -> causal fill = mean(ATR over bars 0..t):
    #     bar7: 18/8 = 2.25 -> 4.4/2.25 -> clip 1.0;   bar8: 18/9 = 2 -> 0.2/2 = 0.1
    #   (the defective whole-series fill gave bar8 = 0.2/(39/10) = 0.051282...)
    CLOSE = [10, 11, 12, 13, 14, 15, 15, 15, 15, 57]
    LOW = [6, 7, 8, 9, 10, 11, 15, 15, 15, 15]
    PARAMS = {"period": 2, "coeff": 0.1, "use_mfi": 1}
    EXPECTED = [0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 1.0, 1.0, 0.1, 0.0]

    @classmethod
    def _fixture(cls) -> pd.DataFrame:
        c = np.asarray(cls.CLOSE, float)
        return pd.DataFrame(
            {"open": c, "high": c, "low": np.asarray(cls.LOW, float), "close": c,
             "volume": 1.0},
            index=pd.date_range("2024-01-01", periods=len(c), freq="min", tz="UTC"),
        )

    def test_zero_atr_fill_hand_derived_values(self):
        sig = AlphaTrend().generate(self._fixture(), **self.PARAMS).to_numpy()
        np.testing.assert_allclose(sig, self.EXPECTED, rtol=0, atol=1e-12)

    def test_prefix_invariance_on_fixture(self):
        df = self._fixture()
        full = AlphaTrend().generate(df, **self.PARAMS).to_numpy()
        for k in range(1, len(df)):
            prefix = AlphaTrend().generate(df.iloc[:k], **self.PARAMS).to_numpy()
            np.testing.assert_allclose(full[:k], prefix, rtol=0, atol=1e-12,
                                       err_msg=f"prefix length {k}")

    def test_prefix_invariance_flat_runs_at_highs(self):
        """Seeded property test: flat runs placed at running highs (where the zero-ATR
        branch reaches the output), several periods and cut points, volatile tail."""
        rng = np.random.default_rng(20261217)
        n = 400
        close = list(100 + np.cumsum(np.abs(rng.normal(0.0, 0.3, n))))  # rising
        for start in (60, 150, 240):                                     # flat at highs
            for i in range(start, start + 25):
                close[i] = close[start - 1]
        tail = list(close[-1] + rng.normal(0.0, 8.0, 100))               # volatile future
        c = np.asarray(close + tail)
        low = c - np.where(np.diff(c, prepend=c[0]) == 0, 0.0, 0.5)
        df = pd.DataFrame(
            {"open": c, "high": c, "low": low, "close": c, "volume": 1.0},
            index=pd.date_range("2024-01-01", periods=len(c), freq="min", tz="UTC"),
        )
        for period in (2, 5, 10):
            params = {"period": period, "coeff": 1.0, "use_mfi": 1}
            full = AlphaTrend().generate(df, **params).to_numpy()
            for k in (120, 210, 300, 400):
                prefix = AlphaTrend().generate(df.iloc[:k], **params).to_numpy()
                np.testing.assert_allclose(full[:k], prefix, rtol=0, atol=1e-12,
                                           err_msg=f"period {period}, prefix {k}")


class TestFirsatciCausality:
    """OTT-2: Firsatci must not use future bars (audit 2026-12-17).

    Definition (causality): the signal at bar t may depend only on bars 0..t, i.e.
    generate(df)[t] == generate(df.iloc[:k])[t] for every k > t. Live trading
    computes bar t as the last value of generate(df.iloc[:t + 1]), so causality is
    the same statement as full-history == bar-by-bar.

    Defect: when the rolling close std (the normaliser) == 0, the code divided by
    norm.mean() over the WHOLE series, so appending future bars changed past values.
    """

    # Hand derivation (fast=major=var=2, fast_opt=0, major_opt=2, lookback=1,
    # warmup = 2 + 1 = 3), close = 10 12 12 12 12 | 40 (bar 5 is the "future" bar):
    #   VAR(2), alpha = 2/3, CMO = 1 on an up move, 0 on a flat window:
    #     [10, 34/3, 34/3, 34/3, 34/3, 274/9];  fast_opt=0 -> OTT_fast == VAR
    #   OTT_major (2%): [9.8, 33.32/3, 33.32/3, 33.32/3, 33.32/3, ...]
    #   line_t = (OTT_fast_t + 2*OTT_fast_{t-1} - OTT_major_{t-1}) / 2
    #   diff = VAR - line: bars 3,4 = 34/3 - (102 - 33.32)/6 = -34/300;
    #                      bar 5   = (274/9 - 11.56) / 2
    #   norm = rolling(2).std (ddof=1) = [NaN, sqrt2, 0, 0, 0, 28/sqrt2]
    #   bars 3,4 have norm == 0 -> causal fill = mean(norm over bars 0..t):
    #     bar3: sqrt2/3 -> -0.34/sqrt2;   bar4: sqrt2/4 -> -(136/300)/sqrt2
    #   bar5: ((274/9 - 11.56) / 2) / (28/sqrt2) = 0.476904...
    #   (the defective whole-series fill 6/sqrt2 gave -0.026713... at bars 3 and 4)
    CLOSE = [10, 12, 12, 12, 12, 40]
    PARAMS = {"fast_period": 2, "fast_opt": 0.0, "major_period": 2,
              "major_opt": 2.0, "var_period": 2, "lookback": 1}
    EXPECTED = [0.0, 0.0, 0.0, -0.34 / np.sqrt(2), -(136 / 300) / np.sqrt(2),
                (274 / 9 - 11.56) / 2 / (28 / np.sqrt(2))]

    @staticmethod
    def _frame(close) -> pd.DataFrame:
        c = np.asarray(close, float)
        return pd.DataFrame(
            {"open": c, "high": c, "low": c, "close": c, "volume": 1.0},
            index=pd.date_range("2024-01-01", periods=len(c), freq="min", tz="UTC"),
        )

    @classmethod
    def _flat_runs_frame(cls) -> pd.DataFrame:
        """Seeded random walk with flat runs longer than var_period=20, then a
        volatile tail whose std dominates a whole-series mean."""
        rng = np.random.default_rng(20261218)
        c = 100 + np.cumsum(rng.normal(0.0, 0.5, 260))
        for start, length in ((90, 40), (170, 45)):
            c[start:start + length] = c[start - 1]
        tail = c[-1] + np.cumsum(rng.normal(0.0, 5.0, 80))
        return cls._frame(np.concatenate([c, tail]))

    def test_zero_norm_fill_hand_derived_values(self):
        sig = Firsatci().generate(self._frame(self.CLOSE), **self.PARAMS).to_numpy()
        np.testing.assert_allclose(sig, self.EXPECTED, rtol=0, atol=1e-12)

    def test_prefix_invariance_on_fixture(self):
        df = self._frame(self.CLOSE)
        full = Firsatci().generate(df, **self.PARAMS).to_numpy()
        for k in range(1, len(df)):
            prefix = Firsatci().generate(df.iloc[:k], **self.PARAMS).to_numpy()
            np.testing.assert_allclose(full[:k], prefix, rtol=0, atol=1e-12,
                                       err_msg=f"prefix length {k}")

    def test_default_params_zero_norm_branch_reaches_output(self):
        """Precondition, not a discriminator (passes with or without the fix): the
        property tests below only prove something if the zero-norm branch fires
        after warmup AND the result is not clipped to +/-1. Relies on pandas'
        rolling std returning exactly 0.0 on a flat window; if that ever changes,
        this fails loudly instead of letting the property tests pass vacuously."""
        df = self._flat_runs_frame()
        f = Firsatci()
        p = f.default_params()
        warmup = max(p["fast_period"], p["major_period"], p["var_period"]) + p["lookback"]
        norm = df["close"].rolling(p["var_period"], min_periods=1).std().to_numpy()
        sig = f.generate(df).to_numpy()
        hit = [t for t in range(warmup, len(df)) if norm[t] == 0.0 and abs(sig[t]) < 1.0]
        assert len(hit) >= 10, f"zero-norm branch reached unclipped on {len(hit)} bars"

    def test_prefix_invariance_default_params_flat_runs(self):
        df = self._flat_runs_frame()
        full = Firsatci().generate(df).to_numpy()
        for k in (100, 150, 190, 200, 215, 240, 260, 300):
            prefix = Firsatci().generate(df.iloc[:k]).to_numpy()
            np.testing.assert_allclose(full[:k], prefix, rtol=0, atol=1e-12,
                                       err_msg=f"prefix length {k}")

    def test_live_bar_by_bar_equals_full_history(self):
        df = self._flat_runs_frame()
        full = Firsatci().generate(df).to_numpy()
        live = np.array([Firsatci().generate(df.iloc[:t + 1]).to_numpy()[-1]
                         for t in range(len(df))])
        np.testing.assert_allclose(full, live, rtol=0, atol=1e-12)

    def test_flat_opening_gives_finite_bounded_signal(self):
        """Safety check, not a discriminator (passes with or without the fix): a
        series that opens flat makes the causal fill itself 0, so diff/0 -> +/-inf;
        the output must still be finite and in [-1, 1]. This data saturates to +1
        and does not exercise the 0/0 -> NaN -> 0 path."""
        rng = np.random.default_rng(1)
        c = np.concatenate([np.full(80, 100.0), 100 + np.cumsum(rng.normal(0, 1, 200))])
        sig = Firsatci().generate(self._frame(c)).to_numpy()
        assert np.isfinite(sig).all()
        assert np.abs(sig).max() <= 1.0


class TestFirsatci:
    def test_output_shape(self):
        df = _make_ohlcv(300)
        signal = Firsatci().generate(df)
        assert len(signal) == len(df)

    def test_output_range(self):
        df = _make_ohlcv(300)
        signal = Firsatci().generate(df)
        assert signal.min() >= -1.0
        assert signal.max() <= 1.0

    def test_no_nans(self):
        df = _make_ohlcv(300)
        signal = Firsatci().generate(df)
        assert not signal.isna().any()

    def test_warmup_is_zero(self):
        df = _make_ohlcv(300)
        signal = Firsatci().generate(df, lookback=50)
        # First warmup bars should be zero
        warmup = max(20, 20, 20) + 50
        assert (signal.iloc[:warmup] == 0.0).all()


# ─── ROTT ───────────────────────────────────────────────────────────


class TestROTTCausality:
    """OTT-3: ROTT must not use future bars (audit 2026-12-17).

    Definition (causality): generate(df)[t] == generate(df.iloc[:k])[t] for every
    k > t; equivalently full-history == bar-by-bar live computation.

    Defects: (1) the normaliser window was min(50, len(df) // 2), so the window
    used for bar t depended on how many bars came after it (and was 0 -> ValueError
    on a 1-bar series); (2) a zero rolling std was filled with norm.mean() over the
    WHOLE series. The intended normaliser is a 50-bar rolling close std, which is
    what the old code already used on any series of >= 100 bars.
    """

    # Hand derivation (mov=2, ott_period=2, ott_opt=0, warmup = 2 + 2 = 4),
    # close = 10 12 12 12 12 | 40:
    #   VAR2(close) = [10, 34/3, 34/3, 34/3, 34/3, 274/9]   (alpha 2/3, CMO 1 or 0)
    #   2*MOV       = [20, 68/3, 68/3, 68/3, 68/3, 548/9]
    #   OTT(2*MOV, 2, 0%): input non-decreasing -> OTT == VAR2(2*MOV)
    #               = [20, 196/9, 196/9, 196/9, 196/9, 1292/27]
    #   diff        = [0, 8/9, 8/9, 8/9, 8/9, 352/27]
    #   norm = rolling(50, min_periods=1).std = expanding std on 6 bars:
    #     bar4 std(10,12,12,12,12) = sqrt(0.8) -> (8/9)/sqrt(0.8) = 4*sqrt5/9
    #     bar5 std(10,12,12,12,12,40) = 11.62... -> 13.04/11.62 > 1 -> clip 1.0
    #   (the defective window min(50, 6//2) = 3 gave std 0 at bar 4 and the
    #    whole-series fill 3.74695 -> 0.23723; on 5 bars the window is 2 and bar 4
    #    clips to 1.0, so bar 4 depended on bar 5)
    CLOSE = [10, 12, 12, 12, 12, 40]
    PARAMS = {"mov_period": 2, "ott_period": 2, "ott_opt": 0.0}
    EXPECTED = [0.0, 0.0, 0.0, 0.0, 4 * np.sqrt(5) / 9, 1.0]
    FILL_PARAMS = {"mov_period": 20, "ott_period": 2, "ott_opt": 0.3}

    @staticmethod
    def _frame(close) -> pd.DataFrame:
        c = np.asarray(close, float)
        return pd.DataFrame(
            {"open": c, "high": c, "low": c, "close": c, "volume": 1.0},
            index=pd.date_range("2024-01-01", periods=len(c), freq="min", tz="UTC"),
        )

    @classmethod
    def _flat_run_frame(cls) -> pd.DataFrame:
        """Seeded integer-price walk (integer prices keep pandas' rolling std at
        exactly 0.0 on a flat window), a 70-bar flat run (> the 50-bar window),
        then a volatile tail. 300 bars, so the old window was already 50 and only
        the whole-series fill can leak."""
        rng = np.random.default_rng(7)
        c = 100.0 + np.cumsum(rng.integers(-3, 4, 200)).astype(float)
        c[100:170] = c[99]
        tail = c[-1] + np.cumsum(rng.integers(-15, 16, 100))
        return cls._frame(np.concatenate([c, tail]))

    def test_fixed_window_hand_derived_values(self):
        sig = ROTT().generate(self._frame(self.CLOSE), **self.PARAMS).to_numpy()
        np.testing.assert_allclose(sig, self.EXPECTED, rtol=0, atol=1e-12)

    def test_prefix_invariance_on_fixture(self):
        """Catches the whole-series fill; the window defect alone would slip past
        here (its affected values clip to 1.0) and is caught by the hand-derived,
        single-bar and live tests instead."""
        df = self._frame(self.CLOSE)
        full = ROTT().generate(df, **self.PARAMS).to_numpy()
        for k in range(2, len(df)):
            prefix = ROTT().generate(df.iloc[:k], **self.PARAMS).to_numpy()
            np.testing.assert_allclose(full[:k], prefix, rtol=0, atol=1e-12,
                                       err_msg=f"prefix length {k}")

    def test_single_bar_series(self):
        """Live trading starts from one bar; the old window len(df)//2 = 0 raised."""
        sig = ROTT().generate(self._frame([10.0]), **self.PARAMS)
        assert sig.tolist() == [0.0]

    def test_zero_std_branch_reaches_output(self):
        """Precondition, not a discriminator (passes with or without the fix): the
        fill tests below only prove something if the zero-std branch fires after
        warmup AND the result is not clipped to +/-1."""
        df = self._flat_run_frame()
        p = self.FILL_PARAMS
        norm = df["close"].rolling(50, min_periods=1).std().to_numpy()
        sig = ROTT().generate(df, **p).to_numpy()
        warmup = p["mov_period"] + p["ott_period"]
        hit = [t for t in range(warmup, len(df)) if norm[t] == 0.0 and abs(sig[t]) < 1.0]
        assert len(hit) >= 10, f"zero-std branch reached unclipped on {len(hit)} bars"

    def test_prefix_invariance_zero_std_fill(self):
        df = self._flat_run_frame()
        full = ROTT().generate(df, **self.FILL_PARAMS).to_numpy()
        for k in (150, 160, 170, 180, 200, 250):
            prefix = ROTT().generate(df.iloc[:k], **self.FILL_PARAMS).to_numpy()
            np.testing.assert_allclose(full[:k], prefix, rtol=0, atol=1e-12,
                                       err_msg=f"prefix length {k}")

    def test_live_bar_by_bar_equals_full_history(self):
        df = self._flat_run_frame()
        full = ROTT().generate(df, **self.FILL_PARAMS).to_numpy()
        live = np.array([ROTT().generate(df.iloc[:t + 1], **self.FILL_PARAMS).to_numpy()[-1]
                         for t in range(len(df))])
        np.testing.assert_allclose(full, live, rtol=0, atol=1e-12)


class TestROTT:
    def test_output_shape(self):
        df = _make_ohlcv(300)
        signal = ROTT().generate(df, mov_period=50)
        assert len(signal) == len(df)

    def test_output_range(self):
        df = _make_ohlcv(300)
        signal = ROTT().generate(df, mov_period=50)
        assert signal.min() >= -1.0
        assert signal.max() <= 1.0

    def test_no_nans(self):
        df = _make_ohlcv(300)
        signal = ROTT().generate(df, mov_period=50)
        assert not signal.isna().any()

    def test_warmup_is_zero(self):
        df = _make_ohlcv(300)
        signal = ROTT().generate(df, mov_period=100, ott_period=2)
        warmup = 100 + 2
        assert (signal.iloc[:warmup] == 0.0).all()


# ─── Risotto ────────────────────────────────────────────────────────


class TestRisotto:
    def test_output_shape(self):
        df = _make_ohlcv(200)
        signal = Risotto().generate(df)
        assert len(signal) == len(df)

    def test_output_range(self):
        df = _make_ohlcv(200)
        signal = Risotto().generate(df)
        assert signal.min() >= -1.0
        assert signal.max() <= 1.0

    def test_no_nans(self):
        df = _make_ohlcv(200)
        signal = Risotto().generate(df)
        assert not signal.isna().any()

    def test_warmup_is_zero(self):
        df = _make_ohlcv(200)
        signal = Risotto().generate(df, rsi_period=14, mov_period=5, ott_period=2)
        warmup = 14 + 5 + 2
        assert (signal.iloc[:warmup] == 0.0).all()

    def test_different_rsi_period(self):
        df = _make_ohlcv(200)
        ind = Risotto()
        s1 = ind.generate(df, rsi_period=7)
        s2 = ind.generate(df, rsi_period=21)
        assert not s1.equals(s2)


# ─── Pool integration ──────────────────────────────────────────────


class TestPoolIntegration:
    def test_new_indicators_in_pool(self):
        from indicators.pool import build_pool
        pool = build_pool()
        names = {ind.name for ind in pool}
        assert "alpha_trend" in names
        assert "firsatci" in names
        assert "rott" in names
        assert "risotto" in names

    def test_pool_size(self):
        from indicators.pool import build_pool
        pool = build_pool()
        assert len(pool) == 12  # 8 original + 4 new

    def test_all_generate_on_real_data(self):
        """Smoke test: every indicator in the pool runs without error."""
        from indicators.pool import build_pool
        df = _make_ohlcv(300)
        for ind in build_pool():
            signal = ind.generate(df)
            assert len(signal) == len(df), f"{ind.name} wrong length"
            assert not signal.isna().any(), f"{ind.name} has NaNs"
            assert signal.min() >= -1.0, f"{ind.name} below -1"
            assert signal.max() <= 1.0, f"{ind.name} above 1"

    def test_combo_with_new_indicators(self):
        """Verify new indicators work in IndicatorComboStrategy."""
        from strategy.indicator_combo import IndicatorComboStrategy
        df = _make_ohlcv(200)
        strat = IndicatorComboStrategy(
            indicators=[AlphaTrend(), Risotto()],
            params={
                "alpha_trend__coeff": 1.0,
                "alpha_trend__period": 14,
                "risotto__rsi_period": 14,
                "w__alpha_trend": 0.6,
                "w__risotto": 0.4,
            },
        )
        result = strat.generate_signals(df)
        assert "signal" in result.columns
        assert len(result) == 200
        assert result["signal"].min() >= -1.0
        assert result["signal"].max() <= 1.0


# ── OTT-4: flat windows with float std residue (user decision 2026-12-18) ──

def _residue_frame(seed=3):
    """Random walk then 80 bars flat at a float price. pandas' online
    rolling variance leaves a residue (~1e-9) instead of 0 on the flat
    windows, so the old `== 0` test never fired there (seed 3: w=20;
    seed 6: w=20 and w=50)."""
    rng = np.random.default_rng(seed)
    c = np.r_[1.1 + np.cumsum(rng.normal(0, 1e-4, 300)), np.full(80, 1.10003)]
    idx = pd.date_range("2024-01-01", periods=len(c), freq="min", tz="UTC")
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)


def _oracle_norm(close: np.ndarray, w: int) -> np.ndarray:
    """Definition: std over the trailing window (min 1 bar, ddof=1); a window
    whose max equals its min is flat, i.e. std 0, and every zero is replaced
    by the expanding mean of the (zeroed) series up to that bar."""
    n = len(close)
    raw = np.full(n, np.nan)
    for t in range(n):
        win = close[max(0, t - w + 1):t + 1]
        if len(win) >= 2:
            raw[t] = 0.0 if win.max() == win.min() else np.std(win, ddof=1)
    out = raw.copy()
    for t in range(n):
        if raw[t] == 0.0:
            prior = raw[:t + 1][~np.isnan(raw[:t + 1])]
            out[t] = prior.mean() if len(prior) else np.nan
    return out


class TestFlatWindowNorm:

    @pytest.mark.parametrize("seed, w", [(3, 20), (3, 50), (6, 20), (6, 50)])
    def test_flat_windows_get_the_causal_fill(self, seed, w):
        from indicators.ott_family import _causal_std_norm
        close = _residue_frame(seed)["close"]
        got = _causal_std_norm(close, w).to_numpy()
        np.testing.assert_allclose(got, _oracle_norm(close.to_numpy(), w),
                                   rtol=1e-7, atol=0, equal_nan=True)

    def test_low_vol_non_flat_window_is_not_flat(self):
        """Genuine tiny variation (1e-6 steps) must keep its own std."""
        from indicators.ott_family import _causal_std_norm
        c = pd.Series(1.1 + 1e-6 * (np.arange(60) % 2))
        got = _causal_std_norm(c, 20)
        expected = np.std(c.to_numpy()[-20:], ddof=1)
        assert got.iloc[-1] == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("cls, frame", [
        (Firsatci, "residue3"), (ROTT, "residue3"), (Firsatci, "jump6")])
    def test_indicators_use_the_flat_window_norm(self, cls, frame, monkeypatch):
        """Wiring: the indicator output equals the output computed with the
        definition-level oracle norm (same windows: var_period / 50).
        "jump6" (3e-3 multiplicative walk, then flat a few cents away; seed 6)
        is a case where the residue saturated the old Firsatci signal (1.0)
        while the causal fill gives about 0.76 on 42 flat bars."""
        import indicators.ott_family as of
        if frame == "jump6":
            rng = np.random.default_rng(6)
            c = np.r_[1.1 * np.cumprod(1 + rng.normal(0, 3e-3, 300)), np.zeros(60)]
            c[300:] = c[299] + 0.01 * rng.integers(-3, 4)
            df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0},
                              index=pd.date_range("2024-01-01", periods=len(c), freq="min",
                                                  tz="UTC"))
        else:
            df = _residue_frame(3)
        params = {"mov_period": 50} if cls is ROTT else {}
        got = cls().generate(df, **params)
        monkeypatch.setattr(of, "_causal_std_norm", lambda c, w: pd.Series(
            _oracle_norm(c.to_numpy(), w), index=c.index))
        ref = cls().generate(df, **params)
        np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), rtol=1e-6, atol=1e-12)

    @pytest.mark.parametrize("cls", [Firsatci, ROTT])
    def test_causal_and_live_equivalent(self, cls):
        """Prefix invariance: the value at bar t computed on data up to t
        equals the full-series value (live bar-by-bar equivalence)."""
        df = _residue_frame()
        params = {"mov_period": 50} if cls is ROTT else {}
        full = cls().generate(df, **params)
        for t in (299, 305, 320, 340, 379):
            live = cls().generate(df.iloc[:t + 1], **params).iloc[-1]
            assert live == full.iloc[t]


# ── Batch B11: F-02 compiled VAR moving average ──────────────────────

def _var_reference(src, period):
    """Frozen copy of the pre-B11 pure-Python VAR (the definition): CMO over
    the last `period` values (period - 1 differences); NaN differences count
    as neither up nor down; alpha = 2 / (period + 1) * |CMO|; a NaN previous
    value restarts from the current value."""
    n = len(src)
    vals = src.values.astype(np.float64)
    out = np.full(n, np.nan)
    if n == 0 or period < 1:
        return pd.Series(out, index=src.index)
    out[0] = vals[0]
    for i in range(1, n):
        start = max(0, i - period + 1)
        diffs = np.diff(vals[start:i + 1])
        ups = np.sum(diffs[diffs > 0]) if len(diffs) > 0 else 0.0
        downs = np.abs(np.sum(diffs[diffs < 0])) if len(diffs) > 0 else 0.0
        total = ups + downs
        cmo = abs((ups - downs) / total) if total > 0 else 0.0
        var_alpha = 2.0 / (period + 1) * cmo
        prev = out[i - 1] if not np.isnan(out[i - 1]) else vals[i]
        out[i] = var_alpha * vals[i] + (1 - var_alpha) * prev
    return pd.Series(out, index=src.index)


def _series_cases():
    rng = np.random.default_rng(7)
    walk = pd.Series(100 + np.cumsum(rng.normal(0, 0.5, 3000)))
    with_nans = walk.copy()
    with_nans.iloc[:14] = np.nan                      # RSI-style warm-up
    with_nans.iloc[[500, 501, 1700]] = np.nan         # gaps
    yield "walk", walk
    yield "nans", with_nans
    yield "flat", pd.Series(np.full(400, 50.0))
    yield "steps", pd.Series(np.repeat([1.0, 2.0, 1.5, 3.0], 100))
    yield "tiny", pd.Series([5.0, 6.0])


@pytest.mark.parametrize("period", [1, 2, 3, 14, 200, 5000])
def test_var_matches_the_reference(period):
    """F-02 (user decision 2026-12-21): same semantics, values within 1e-12
    relative (summation order differs), NaNs in the same places."""
    from indicators.ott import _var_moving_average
    for name, s in _series_cases():
        got, ref = _var_moving_average(s, period).values, _var_reference(s, period).values
        np.testing.assert_array_equal(np.isnan(got), np.isnan(ref), err_msg=name)
        ok = ~np.isnan(ref)
        np.testing.assert_allclose(got[ok], ref[ok], rtol=1e-12, atol=0, err_msg=name)


def test_var_edge_cases():
    from indicators.ott import _var_moving_average
    assert len(_var_moving_average(pd.Series([], dtype=float), 5)) == 0
    assert _var_moving_average(pd.Series([1.0, 2.0]), 0).isna().all()
    idx = pd.date_range("2024-01-01", periods=3, freq="h")
    assert _var_moving_average(pd.Series([1.0, 2.0, 3.0], index=idx), 2).index.equals(idx)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_ott_signals_unchanged(seed):
    """Signals built on VAR, with the compiled VAR vs the reference VAR:
    Firsatci and Risotto (discrete signals) and the OTT line are exactly
    equal; ROTT's signal is continuous ((2 VAR - OTT) / std), so it may
    differ by float rounding only: atol 1e-12."""
    import indicators.ott as ott_mod
    import indicators.ott_family as fam
    from indicators import build_pool
    rng = np.random.default_rng(seed)
    n = 1500
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    df = pd.DataFrame({"open": c, "high": c * 1.005, "low": c * 0.995, "close": c,
                       "volume": rng.uniform(100, 1000, n)},
                      index=pd.date_range("2024-01-01", periods=n, freq="h"))
    pool = {i.name: i for i in build_pool() if i.name in ("rott", "risotto", "firsatci")}
    assert set(pool) == {"rott", "risotto", "firsatci"}

    def compute():
        sig = {name: ind.generate(df) for name, ind in pool.items()}
        sig["ott_line"] = ott_mod.ott(df["close"], 14, 1.4)[1]
        return sig

    fast = compute()
    real = ott_mod._var_moving_average
    try:
        ott_mod._var_moving_average = _var_reference
        fam._var_moving_average = _var_reference
        slow = compute()
    finally:
        ott_mod._var_moving_average = real
        fam._var_moving_average = real
    for name in ("firsatci", "risotto", "ott_line"):
        np.testing.assert_array_equal(fast[name].values, slow[name].values, err_msg=name)
    np.testing.assert_allclose(fast["rott"].values, slow["rott"].values, rtol=0, atol=1e-12)
    assert (np.sign(fast["rott"].values) == np.sign(slow["rott"].values)).all()


def test_var_is_fast_on_long_inputs():
    """One year of 1m bars (370k) with period 1000 in well under the old
    ~5 s (pure-Python window per bar)."""
    import time

    from indicators.ott import _var_moving_average
    s = pd.Series(100 + np.cumsum(np.random.default_rng(0).normal(0, 0.1, 370_000)))
    _var_moving_average(s.iloc[:2000], 1000)              # compile
    t = time.perf_counter()
    _var_moving_average(s, 1000)
    assert time.perf_counter() - t < 2.0
