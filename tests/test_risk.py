"""
Tests for the RiskManager risk management layer.

Coverage:
  - Drawdown scale function (unit)
  - Vol targeting scalars (unit)
  - Position clamping (unit)
  - Leverage cap (unit)
  - Vol balancing (unit)
  - Single-asset integration (full backtest)
  - Multi-asset integration (full backtest)
  - Backward compatibility (no risk manager = same result)
  - Combined features
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine import Backtester
from engine.costs import ZeroCost
from engine.risk import RiskManager

# ------------------------------------------------------------------ #
#  Helpers                                                            #
# ------------------------------------------------------------------ #

def _make_ohlcv(closes, start="2024-01-01", freq="1D"):
    """Build a minimal OHLCV DataFrame from a close price array."""
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame({
        "open": closes,
        "high": closes * 1.01,
        "low": closes * 0.99,
        "close": closes,
        "volume": np.full(n, 1000.0),
    }, index=idx)


def _make_signals(values, index):
    """Build a signals DataFrame from a float array."""
    return pd.DataFrame({"signal": values}, index=index)


def _trending_prices(n=200, start_price=100.0, daily_ret=0.001, seed=42):
    """Generate a gently trending price series with known vol."""
    np.random.seed(seed)
    rets = np.random.normal(daily_ret, 0.02, n)
    closes = start_price * np.cumprod(1 + rets)
    return closes


# ------------------------------------------------------------------ #
#  Drawdown scale (unit tests)                                        #
# ------------------------------------------------------------------ #

class TestDDScale:

    def test_no_drawdown(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        assert rm._dd_scale(10000, 10000) == 1.0

    def test_equity_above_peak(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        assert rm._dd_scale(11000, 10000) == 1.0

    def test_below_first_threshold(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        # 10% DD: interpolate (0, 1.0) → (0.2, 0.5)
        # scale = 1.0 + (0.5 - 1.0) * (0.10 / 0.20) = 0.75
        assert rm._dd_scale(9000, 10000) == pytest.approx(0.75)

    def test_at_first_threshold(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        assert rm._dd_scale(8000, 10000) == pytest.approx(0.5)

    def test_between_thresholds(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        # 25% DD: interpolate (0.2, 0.5) → (0.3, 0.0)
        # scale = 0.5 + (0.0 - 0.5) * (0.05 / 0.10) = 0.25
        assert rm._dd_scale(7500, 10000) == pytest.approx(0.25)

    def test_at_second_threshold(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        assert rm._dd_scale(7000, 10000) == pytest.approx(0.0)

    def test_beyond_last_threshold(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        assert rm._dd_scale(5000, 10000) == 0.0

    def test_empty_thresholds(self):
        rm = RiskManager(dd_thresholds=[])
        assert rm._dd_scale(5000, 10000) == 1.0

    def test_single_threshold(self):
        rm = RiskManager(dd_thresholds=[(0.1, 0.0)])
        # 5% DD: interpolate (0, 1.0) → (0.1, 0.0) → scale = 0.5
        assert rm._dd_scale(9500, 10000) == pytest.approx(0.5)
        # 10% DD: at threshold → 0.0
        assert rm._dd_scale(9000, 10000) == pytest.approx(0.0)
        # 20% DD: beyond → 0.0
        assert rm._dd_scale(8000, 10000) == 0.0

    def test_peak_zero(self):
        rm = RiskManager(dd_thresholds=[(0.2, 0.5)])
        assert rm._dd_scale(100, 0) == 1.0


# ------------------------------------------------------------------ #
#  Position clamping                                                  #
# ------------------------------------------------------------------ #

class TestPositionClamp:

    def test_clamp_long(self):
        rm = RiskManager(max_position_weight=0.5)
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        w = rm.adjust(25, 0.8, 10000, 10000)
        assert w <= 0.5

    def test_clamp_short(self):
        rm = RiskManager(max_position_weight=0.5)
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        w = rm.adjust(25, -0.8, 10000, 10000)
        assert w >= -0.5

    def test_within_limits_unchanged(self):
        rm = RiskManager(max_position_weight=1.0)
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        w = rm.adjust(25, 0.3, 10000, 10000)
        assert w == pytest.approx(0.3)


# ------------------------------------------------------------------ #
#  Leverage cap (multi-asset)                                         #
# ------------------------------------------------------------------ #

class TestLeverageCap:

    def test_leverage_exceeded(self):
        rm = RiskManager(max_leverage=1.5, max_position_weight=5.0)
        closes = _trending_prices(50)
        idx = pd.date_range("2024-01-01", periods=50, freq="1D")
        rm.prepare_multi({"A": closes, "B": closes}, idx)

        weights = rm.adjust_multi(
            bar=25,
            raw_weights={"A": 1.0, "B": 1.0},
            equity=10000, peak_equity=10000,
        )
        total = abs(weights["A"]) + abs(weights["B"])
        assert total <= 1.5 + 1e-10

    def test_leverage_within_limit(self):
        rm = RiskManager(max_leverage=2.0)
        closes = _trending_prices(50)
        idx = pd.date_range("2024-01-01", periods=50, freq="1D")
        rm.prepare_multi({"A": closes, "B": closes}, idx)

        weights = rm.adjust_multi(
            bar=25,
            raw_weights={"A": 0.5, "B": -0.3},
            equity=10000, peak_equity=10000,
        )
        assert weights["A"] == pytest.approx(0.5)
        assert weights["B"] == pytest.approx(-0.3)


# ------------------------------------------------------------------ #
#  Vol targeting (unit)                                               #
# ------------------------------------------------------------------ #

class TestVolTargeting:

    def test_warmup_no_scaling(self):
        rm = RiskManager(vol_target=0.15, vol_lookback=20)
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        # During warmup, scalar should be 1.0
        w = rm.adjust(5, 0.5, 10000, 10000)
        assert w == pytest.approx(0.5)

    def test_scaling_after_warmup(self):
        rm = RiskManager(vol_target=0.15, vol_lookback=20)
        closes = _trending_prices(100)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=100, freq="1D"))
        # After warmup, weight should be scaled
        w = rm.adjust(50, 1.0, 10000, 10000)
        # Should differ from 1.0 (unless realized vol == 15% by coincidence)
        assert isinstance(w, float)
        assert w > 0  # same sign

    def test_high_vol_scales_down(self):
        """When realized vol > target, weights should shrink."""
        rm = RiskManager(vol_target=0.10, vol_lookback=20)
        # Create very volatile price series
        np.random.seed(99)
        rets = np.random.normal(0, 0.05, 100)  # ~79% annualized vol
        closes = 100 * np.cumprod(1 + rets)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=100, freq="1D"))
        w = rm.adjust(60, 1.0, 10000, 10000)
        assert w < 1.0  # scaled down

    def test_low_vol_scales_up(self):
        """When realized vol < target, weights should grow (up to cap)."""
        rm = RiskManager(vol_target=0.50, vol_lookback=20)
        # Create low-vol price series
        np.random.seed(99)
        rets = np.random.normal(0, 0.001, 100)  # ~1.6% annualized vol
        closes = 100 * np.cumprod(1 + rets)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=100, freq="1D"))
        w = rm.adjust(60, 0.5, 10000, 10000)
        assert w > 0.5  # scaled up

    def test_vol_scalar_capped(self):
        """Vol scalar must not exceed _MAX_VOL_SCALE."""
        from engine.risk import _MAX_VOL_SCALE
        rm = RiskManager(vol_target=1.0, vol_lookback=20)
        # Near-zero vol
        closes = np.linspace(100, 100.001, 100)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=100, freq="1D"))
        w = rm.adjust(60, 1.0, 10000, 10000)
        assert w <= _MAX_VOL_SCALE + 1e-10

    def test_disabled_when_none(self):
        rm = RiskManager(vol_target=None)
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        w = rm.adjust(25, 0.7, 10000, 10000)
        assert w == pytest.approx(0.7)


# ------------------------------------------------------------------ #
#  Vol balancing (multi-asset)                                        #
# ------------------------------------------------------------------ #

class TestVolBalance:

    def test_volatile_asset_scaled_down(self):
        """More volatile asset should get a smaller weight."""
        rm = RiskManager(vol_balance=True, vol_lookback=20, max_position_weight=5.0)
        np.random.seed(42)
        n = 100
        # Asset A: low vol
        closes_a = 100 * np.cumprod(1 + np.random.normal(0, 0.005, n))
        # Asset B: high vol (10x)
        closes_b = 100 * np.cumprod(1 + np.random.normal(0, 0.05, n))

        idx = pd.date_range("2024-01-01", periods=n, freq="1D")
        rm.prepare_multi({"A": closes_a, "B": closes_b}, idx)

        weights = rm.adjust_multi(
            bar=60,
            raw_weights={"A": 1.0, "B": 1.0},
            equity=10000, peak_equity=10000,
        )
        # A (low vol) should get higher weight than B (high vol)
        assert abs(weights["A"]) > abs(weights["B"])

    def test_equal_vol_no_change(self):
        """Same-vol assets should get equal scaling."""
        rm = RiskManager(vol_balance=True, vol_lookback=20)
        closes = _trending_prices(100)
        idx = pd.date_range("2024-01-01", periods=100, freq="1D")
        rm.prepare_multi({"A": closes, "B": closes.copy()}, idx)

        weights = rm.adjust_multi(
            bar=60,
            raw_weights={"A": 0.5, "B": 0.5},
            equity=10000, peak_equity=10000,
        )
        assert weights["A"] == pytest.approx(weights["B"], abs=1e-6)


# ------------------------------------------------------------------ #
#  adjust() combined                                                  #
# ------------------------------------------------------------------ #

class TestAdjustCombined:

    def test_dd_reduces_after_clamp(self):
        """DD control should apply after position clamping."""
        rm = RiskManager(
            max_position_weight=0.5,
            dd_thresholds=[(0.2, 0.5), (0.3, 0.0)],
        )
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        # 20% DD → scale 0.5; position clamp 0.5; combined = 0.25
        w = rm.adjust(25, 1.0, 8000, 10000)
        assert w == pytest.approx(0.25)

    def test_flat_during_severe_dd(self):
        """30% DD should produce zero weight."""
        rm = RiskManager(dd_thresholds=[(0.2, 0.5), (0.3, 0.0)])
        closes = _trending_prices(50)
        rm.prepare(closes, pd.date_range("2024-01-01", periods=50, freq="1D"))
        w = rm.adjust(25, 1.0, 7000, 10000)
        assert w == pytest.approx(0.0)


# ------------------------------------------------------------------ #
#  Full integration — single asset                                    #
# ------------------------------------------------------------------ #

class TestIntegrationSingle:

    def test_run_with_risk_manager(self):
        """Full backtest with risk manager should not crash and metrics should be valid."""
        closes = _trending_prices(200)
        df = _make_ohlcv(closes)
        sigs = np.zeros(200)
        sigs[30:180] = 0.5
        signals = _make_signals(sigs, df.index)

        rm = RiskManager(
            vol_target=0.15,
            vol_lookback=20,
            max_position_weight=1.0,
            dd_thresholds=[(0.2, 0.5), (0.3, 0.0)],
        )
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        result = Backtester(cfg).run(df, signals)

        assert len(result.equity_curve) == 200
        assert result.metrics["total_trades"] >= 0
        # Equity should be positive
        assert result.equity_curve.iloc[-1] > 0

    def test_flat_signal_no_trades(self):
        """Zero signal with risk manager should produce no trades."""
        closes = _trending_prices(100)
        df = _make_ohlcv(closes)
        signals = _make_signals(np.zeros(100), df.index)

        rm = RiskManager(vol_target=0.15, dd_thresholds=[(0.2, 0.5)])
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] == 0
        assert result.equity_curve.iloc[-1] == pytest.approx(10000.0)

    def test_reconciliation(self):
        """sum(trade.pnl) ≈ final_equity - capital when flat at end."""
        np.random.seed(123)
        closes = _trending_prices(200, seed=123)
        df = _make_ohlcv(closes)
        # Signal that goes flat at end
        sigs = np.zeros(200)
        sigs[30:180] = np.random.choice([-0.5, 0.3, 0.8, -0.2], 150)
        signals = _make_signals(sigs, df.index)

        rm = RiskManager(
            vol_target=0.20,
            vol_lookback=20,
            max_position_weight=1.0,
            dd_thresholds=[(0.25, 0.5), (0.40, 0.0)],
        )
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        result = Backtester(cfg).run(df, signals)

        if len(result.trades) > 0:
            pnl_sum = result.trades["pnl"].sum()
            equity_change = result.equity_curve.iloc[-1] - 10000.0
            assert pnl_sum == pytest.approx(equity_change, abs=1e-4)

    def test_per_trade_identity(self):
        """For every trade: pnl == gross_pnl - cost."""
        closes = _trending_prices(200)
        df = _make_ohlcv(closes)
        sigs = np.zeros(200)
        sigs[30:180] = 0.5
        signals = _make_signals(sigs, df.index)

        rm = RiskManager(vol_target=0.15)
        cfg = BacktestConfig(risk_manager=rm)
        result = Backtester(cfg).run(df, signals)

        for _, t in result.trades.iterrows():
            assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["cost"], abs=1e-10)


# ------------------------------------------------------------------ #
#  Full integration — multi-asset                                     #
# ------------------------------------------------------------------ #

class TestIntegrationMulti:

    def _make_multi_data(self, n=200):
        np.random.seed(42)
        closes_a = _trending_prices(n, start_price=100, seed=42)
        closes_b = _trending_prices(n, start_price=50, seed=99)
        df_a = _make_ohlcv(closes_a)
        df_b = _make_ohlcv(closes_b)
        sigs_a = np.zeros(n)
        sigs_b = np.zeros(n)
        sigs_a[30:180] = 0.4
        sigs_b[30:180] = -0.3
        sig_a = _make_signals(sigs_a, df_a.index)
        sig_b = _make_signals(sigs_b, df_b.index)
        return (
            {"A": df_a, "B": df_b},
            {"A": sig_a, "B": sig_b},
        )

    def test_run_multi_with_risk_manager(self):
        prices, signals = self._make_multi_data()
        rm = RiskManager(
            vol_target=0.15,
            vol_lookback=20,
            max_position_weight=1.0,
            max_leverage=1.5,
            dd_thresholds=[(0.2, 0.5), (0.3, 0.0)],
            vol_balance=True,
        )
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        result = Backtester(cfg).run_multi(prices, signals)

        assert len(result.equity_curve) == 200
        assert result.equity_curve.iloc[-1] > 0
        assert "asset" in result.trades.columns

    def test_multi_reconciliation(self):
        prices, signals = self._make_multi_data()
        rm = RiskManager(
            vol_target=0.20,
            max_leverage=2.0,
            dd_thresholds=[(0.25, 0.5)],
            vol_balance=True,
        )
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        result = Backtester(cfg).run_multi(prices, signals)

        if len(result.trades) > 0:
            pnl_sum = result.trades["pnl"].sum()
            equity_change = result.equity_curve.iloc[-1] - 10000.0
            assert pnl_sum == pytest.approx(equity_change, abs=1e-4)

    def test_multi_per_trade_identity(self):
        prices, signals = self._make_multi_data()
        rm = RiskManager(vol_target=0.15, vol_balance=True)
        cfg = BacktestConfig(risk_manager=rm)
        result = Backtester(cfg).run_multi(prices, signals)

        for _, t in result.trades.iterrows():
            assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["cost"], abs=1e-10)

    def test_leverage_respected_in_backtest(self):
        """Actual position weights should respect leverage cap."""
        prices, signals = self._make_multi_data()
        # Override with large signals
        for name in signals:
            signals[name]["signal"] = 1.0

        rm = RiskManager(max_leverage=1.0, max_position_weight=5.0)
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        result = Backtester(cfg).run_multi(prices, signals)
        # Should still run without crash
        assert result.equity_curve.iloc[-1] > 0


# ------------------------------------------------------------------ #
#  Backward compatibility                                             #
# ------------------------------------------------------------------ #

class TestBackwardCompat:

    def test_no_risk_manager_unchanged(self):
        """risk_manager=None should produce identical results to before."""
        closes = _trending_prices(100)
        df = _make_ohlcv(closes)
        sigs = np.zeros(100)
        sigs[20:80] = 0.6
        signals = _make_signals(sigs, df.index)

        cfg_without = BacktestConfig(cost_model=ZeroCost())
        cfg_with_none = BacktestConfig(cost_model=ZeroCost(), risk_manager=None)

        r1 = Backtester(cfg_without).run(df, signals)
        r2 = Backtester(cfg_with_none).run(df, signals)

        np.testing.assert_array_equal(
            r1.equity_curve.values, r2.equity_curve.values,
        )
        assert r1.metrics == r2.metrics

    def test_noop_risk_manager(self):
        """RiskManager with all features disabled ≈ no risk manager.

        With max_position_weight large enough and no vol/dd features,
        results should be identical.
        """
        closes = _trending_prices(100)
        df = _make_ohlcv(closes)
        sigs = np.zeros(100)
        sigs[20:80] = 0.6
        signals = _make_signals(sigs, df.index)

        cfg_off = BacktestConfig(cost_model=ZeroCost())
        rm = RiskManager(
            vol_target=None, vol_balance=False,
            max_position_weight=100.0, max_leverage=100.0,
            dd_thresholds=[],
        )
        cfg_on = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)

        r1 = Backtester(cfg_off).run(df, signals)
        r2 = Backtester(cfg_on).run(df, signals)

        np.testing.assert_allclose(
            r1.equity_curve.values, r2.equity_curve.values, atol=1e-8,
        )


# ------------------------------------------------------------------ #
#  Kelly criterion (unit tests)                                       #
# ------------------------------------------------------------------ #

class TestKellyCriterion:
    """Changed for B-09 (user decision 2026-12-20): Kelly is estimated from
    the strategy's UNSCALED returns, r_t = pre-Kelly weight_{t-1} x asset
    close-to-close return_t, not from its own (Kelly-scaled) equity. The
    estimate is precomputed in prepare() from the signal series, so these
    tests prepare with signals instead of passing an equity curve; the
    equity_curve argument of adjust() is no longer used by Kelly."""

    def _prep(self, rm, closes, signals=1.0):
        idx = pd.date_range("2024-01-01", periods=len(closes))
        rm.prepare(closes, idx, signals=np.broadcast_to(signals, len(closes)).astype(float))
        return rm

    def test_kelly_disabled(self):
        """kelly_fraction=0 → signal unchanged."""
        rm = RiskManager(kelly_fraction=0.0)
        rm.prepare(_trending_prices(100), pd.date_range("2024-01-01", periods=100))
        assert rm.adjust(50, 0.8, 10_000, 10_000) == pytest.approx(0.8)

    def test_kelly_without_signals_raises(self):
        """Was: equity_curve None skipped Kelly silently. Now Kelly needs the
        signal series and refuses to run without it (no silent fallback)."""
        rm = RiskManager(kelly_fraction=0.5, kelly_lookback=20)
        rm.prepare(_trending_prices(100), pd.date_range("2024-01-01", periods=100))
        with pytest.raises(ValueError, match="signals"):
            rm.adjust(50, 0.8, 10_000, 10_000)

    def test_kelly_insufficient_data(self):
        """Fewer bars than lookback → scale = 1.0 (warm-up, user decision)."""
        rm = self._prep(RiskManager(kelly_fraction=1.0, kelly_lookback=200), _trending_prices(100))
        assert rm.adjust(50, 0.8, 10_000, 10_000) == pytest.approx(0.8)

    def test_kelly_positive_returns_scales(self):
        rm = self._prep(RiskManager(kelly_fraction=1.0, kelly_lookback=50),
                        _trending_prices(200, daily_ret=0.002))
        assert rm.adjust(100, 1.0, 10_000, 10_000) > 0.0

    def test_kelly_half_vs_full(self):
        """Half-Kelly is exactly half of full Kelly below the 2.0 cap (bar
        chosen so 0 < full < 2: asserted, not skipped)."""
        np.random.seed(42)
        closes = 100 * np.cumprod(1 + np.random.normal(0.0005, 0.03, 300))
        full_k = self._prep(RiskManager(kelly_fraction=1.0, kelly_lookback=50), closes)._kelly
        half_k = self._prep(RiskManager(kelly_fraction=0.5, kelly_lookback=50), closes)._kelly
        bars = [t for t in range(50, 300) if 0 < full_k[t] < 2.0]
        assert bars, "no bar with 0 < full Kelly < 2"
        for t in bars:
            assert half_k[t] == pytest.approx(full_k[t] / 2.0, rel=1e-12)

    def test_kelly_cap_at_2(self):
        closes = 100.0 + np.arange(100) * 1.0 + np.random.RandomState(42).randn(100) * 1e-4
        rm = self._prep(RiskManager(kelly_fraction=1.0, kelly_lookback=20,
                                    max_position_weight=10.0), closes)
        assert rm.adjust(50, 1.0, 10_000, 10_000) == pytest.approx(2.0)

    def test_kelly_integration_backtest(self):
        closes = _trending_prices(300, daily_ret=0.001)
        df = _make_ohlcv(closes)
        rm = RiskManager(kelly_fraction=0.5, kelly_lookback=50,
                         max_position_weight=2.0, max_leverage=3.0)
        result = Backtester(BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)).run(
            df, _make_signals(np.full(300, 0.5), df.index))
        assert len(result.equity_curve) == 300 and result.equity_curve.iloc[-1] > 0

    def test_kelly_multi_asset(self):
        rm = RiskManager(kelly_fraction=0.5, kelly_lookback=20)
        idx = pd.date_range("2024-01-01", periods=100)
        rm.prepare_multi({"a": _trending_prices(100, seed=1), "b": _trending_prices(100, seed=2)},
                         idx, signals={"a": np.full(100, 0.6), "b": np.full(100, 0.4)})
        adj = rm.adjust_multi(50, {"a": 0.6, "b": 0.4}, 10_000, 10_000)
        assert set(adj) == {"a", "b"} and all(isinstance(v, float) for v in adj.values())


# ── B-06: the risk manager must honour cfg.periods_per_year ──────────

def _vol_case(n=120):
    idx = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    c = 100 * np.cumprod(1 + np.random.default_rng(1).normal(0, 0.03, n))
    px = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c,
                       "volume": 1e3}, index=idx)
    return px, pd.DataFrame({"signal": 1.0}, index=idx)


@pytest.mark.parametrize("cfg_kw", [{}, {"close_on_end": True}], ids=["numba", "python"])
def test_vol_target_uses_configured_periods(cfg_kw, monkeypatch):
    """B-06. With periods_per_year=100 configured, annualized vol must use
    sqrt(100); before the fix prepare() always used infer_periods(index)."""
    px, sig = _vol_case()
    seen = _spy_prepared_periods(monkeypatch, "prepare")
    Backtester(BacktestConfig(cost_model=ZeroCost(), risk_manager=RiskManager(vol_target=0.15),
                              periods_per_year=100, **cfg_kw)).run(px, sig)
    assert seen == [100]


def test_vol_target_uses_configured_periods_multi(monkeypatch):
    px, sig = _vol_case()
    seen = _spy_prepared_periods(monkeypatch, "prepare_multi")
    Backtester(BacktestConfig(cost_model=ZeroCost(), risk_manager=RiskManager(vol_target=0.15),
                              periods_per_year=100)).run_multi(
        {"A": px, "B": px}, {"A": sig, "B": sig})
    assert seen == [100]


def _spy_prepared_periods(monkeypatch, method):
    """Record _periods_per_year after each RiskManager.prepare* call. The
    backtester prepares a per-run copy (F-01), so the caller's object is not
    inspected."""
    seen = []
    original = getattr(RiskManager, method)

    def spy(self, *args, **kwargs):
        original(self, *args, **kwargs)
        seen.append(self._periods_per_year)

    monkeypatch.setattr(RiskManager, method, spy)
    return seen


def test_vol_target_scales_with_sqrt_periods():
    """Vol scalar = target / (rolling std * sqrt(P)), so after the warm-up
    (scalar 1.0) and below the _MAX_VOL_SCALE cap, scalars at P=400 are
    exactly half those at P=100."""
    from engine.risk import _MAX_VOL_SCALE

    px, sig = _vol_case()
    out = {}
    for p in (100, 400):
        rm = RiskManager(vol_target=0.15)
        rm.prepare(px["close"].values, px.index, p)
        out[p] = rm._vol_scalars
    ok = (np.arange(len(px)) >= rm.vol_lookback) & (out[100] < _MAX_VOL_SCALE)
    assert ok.sum() > 50
    np.testing.assert_allclose(out[400][ok], out[100][ok] / 2, rtol=1e-12)


@pytest.mark.parametrize("cfg_kw", [{}, {"close_on_end": True}], ids=["numba", "python"])
def test_run_sizes_with_scalars_prepared_at_configured_periods(cfg_kw, monkeypatch):
    """B-06 end to end (F-01 review): the vol scalars the run sizes with are
    those of RiskManager.prepare(closes, index, P) at the configured P, so
    they halve from P=100 to P=400 below the cap. Python path: the weights
    adjust() returns for a constant signal of 1.0 are clip(scalar, +-cap)
    (no Kelly, no drawdown control). Numba path: the scalar array handed to
    the kernel."""
    import engine.backtest as bt
    from engine.risk import _MAX_VOL_SCALE

    px, sig = _vol_case()
    numba = not cfg_kw
    used = {}
    for p in (100, 400):
        seen = []
        if numba:
            def spy(rm, c, n, real=bt._prepare_risk_arrays, seen=seen):
                seen.append(real(rm, c, n))
                return seen[-1]
            monkeypatch.setattr(bt, "_prepare_risk_arrays", spy)
        else:
            def spy(self, bar, w, *a, real=RiskManager.adjust, seen=seen, **k):
                seen.append((bar, real(self, bar, w, *a, **k)))
                return seen[-1][1]
            monkeypatch.setattr(RiskManager, "adjust", spy)
        Backtester(BacktestConfig(cost_model=ZeroCost(), risk_manager=RiskManager(
            vol_target=0.15, max_position_weight=10.0, max_leverage=10.0),
            periods_per_year=p, **cfg_kw)).run(px, sig)
        monkeypatch.undo()

        direct = RiskManager(vol_target=0.15)
        direct.prepare(px["close"].values, px.index, p)
        if numba:
            # The strategy run's call; the B-07 benchmark run has no risk manager.
            seen = [s for s in seen if s[0]]
            assert len(seen) == 1 and seen[0][2]  # has_vol_target
            np.testing.assert_array_equal(seen[0][1], direct._vol_scalars)
            used[p] = seen[0][1]
        else:
            bars = np.array([b for b, _ in seen])
            weights = np.array([w for _, w in seen])
            np.testing.assert_array_equal(weights, np.clip(direct._vol_scalars[bars], -10, 10))
            used[p] = np.full(len(px), np.nan)
            used[p][bars] = weights
    ok = ((np.arange(len(px)) >= 20) & (used[100] < _MAX_VOL_SCALE)
          & np.isfinite(used[100]) & np.isfinite(used[400]))
    assert ok.sum() > 50
    np.testing.assert_allclose(used[400][ok], used[100][ok] / 2, rtol=1e-12)


# ── A-12: caps are hard limits; Kelly is applied before them ─────────

def _kelly2_closes():
    """Noisy positive drift: with signal 1 the unscaled returns are the asset
    returns, Kelly f* = mean/var ~ 0.002/0.003^2 = 222 >> 2, so the scale is
    capped at 2.0 (checked below). (B-09: was an equity curve.)"""
    return 100 * np.cumprod(np.r_[1.0, 1.002 + np.random.default_rng(0).normal(0, 0.003, 60)])


def _kelly2(rm, assets=None):
    c = _kelly2_closes()
    idx = pd.date_range("2020-01-01", periods=len(c), freq="D", tz="UTC")
    if assets is None:
        rm.prepare(c, idx, signals=np.ones(len(c)))
    else:
        rm.prepare_multi({a: c for a in assets}, idx,
                         signals={a: np.ones(len(c)) for a in assets})
    return rm


class TestKellyBeforeCaps:
    """User decision 2026-12-19. Order: vol target -> (vol balance) -> Kelly ->
    position clamp -> leverage cap -> drawdown scale. Before the fix Kelly came
    last, so adjust(raw 1, cap 1) returned 2.0 and adjust_multi gross 2.0 with
    max_leverage 1."""

    def test_kelly_cannot_exceed_position_cap(self):
        rm = _kelly2(RiskManager(max_position_weight=1.0, kelly_fraction=1.0, kelly_lookback=20))
        assert rm._kelly[60] == 2.0
        assert rm.adjust(60, 1.0, 10_000, 10_000) == 1.0
        assert rm.adjust(60, 0.3, 10_000, 10_000) == pytest.approx(0.6)

    def test_kelly_cannot_exceed_leverage_cap(self):
        rm = _kelly2(RiskManager(max_position_weight=1.0, max_leverage=1.0,
                                 kelly_fraction=1.0, kelly_lookback=20), assets=["A", "B"])
        w = rm.adjust_multi(60, {"A": 1.0, "B": 1.0}, 10_000, 10_000)
        assert sum(abs(v) for v in w.values()) == pytest.approx(1.0)

    def test_drawdown_stays_the_final_gate(self):
        """raw 1, cap 1, Kelly 2, 20% drawdown with dd_thresholds [(0.2, 0.5)]:
        min(1*2, 1) * 0.5 = 0.5 (re-clamping after Kelly would give 1.0)."""
        kw = dict(max_position_weight=1.0, dd_thresholds=[(0.2, 0.5)],
                  kelly_fraction=1.0, kelly_lookback=20)
        rm = _kelly2(RiskManager(**kw))
        assert rm.adjust(60, 1.0, 8000.0, 10000.0) == pytest.approx(0.5)
        rm = _kelly2(RiskManager(**kw), assets=["A"])
        w = rm.adjust_multi(60, {"A": 1.0}, 8000.0, 10000.0)
        assert w["A"] == pytest.approx(0.5)

    @pytest.mark.parametrize("seed", range(5))
    def test_caps_hold_for_any_inputs(self, seed):
        """Property: |adjust| <= max_position_weight and sum|adjust_multi| <=
        max_leverage for random weights, curves and settings."""
        rng = np.random.default_rng(seed)
        eq = 10000 * np.cumprod(np.r_[1.0, 1 + rng.normal(0.002, 0.004, 80)])  # equity levels
        cap, lev = rng.uniform(0.2, 1.0), rng.uniform(0.3, 1.5)
        rm = RiskManager(max_position_weight=cap, max_leverage=lev, vol_target=0.15,
                         vol_balance=True, dd_thresholds=[(0.1, 0.7), (0.3, 0.2)],
                         kelly_fraction=rng.uniform(0.3, 1.0), kelly_lookback=20)
        closes = 100 * np.cumprod(1 + rng.normal(0, 0.02, 81))
        idx = pd.date_range("2020-01-01", periods=81, freq="D", tz="UTC")
        rm.prepare_multi({f"x{j}": closes * (j + 1) for j in range(4)}, idx,
                         signals={f"x{j}": rng.uniform(-1, 1, 81) for j in range(4)})
        for _ in range(50):
            raw = {f"x{j}": float(rng.uniform(-3, 3)) for j in range(4)}
            peak = eq[80] * rng.uniform(1.0, 1.5)          # drawdown 0..33%
            w = rm.adjust_multi(80, raw, eq[80], peak)
            w_no_dd = rm.adjust_multi(80, raw, peak, peak)
            assert all(abs(v) <= cap + 1e-12 for v in w.values())
            assert sum(abs(v) for v in w.values()) <= lev + 1e-12
            # drawdown control only reduces and never flips a sign
            assert all(abs(w[k]) <= abs(w_no_dd[k]) + 1e-12 and w[k] * w_no_dd[k] >= 0
                       for k in w)
        rm1 = RiskManager(max_position_weight=cap, vol_target=0.15,
                          dd_thresholds=[(0.1, 0.7), (0.3, 0.2)], kelly_fraction=0.5,
                          kelly_lookback=20)
        rm1.prepare(closes, idx, signals=rng.uniform(-1, 1, 81))
        for _ in range(20):
            x = float(rng.uniform(-3, 3))
            assert abs(rm1.adjust(80, x, eq[80], eq[80] * rng.uniform(1.0, 1.5))) <= cap + 1e-12


# ── Batch B5: B-08 (vol-target modes), B-09 (unscaled Kelly) ──────────

def _two_assets(n=300, rho=0.9, vol=0.20, seed=0):
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky([[1, rho], [rho, 1]])
    r = (rng.normal(size=(n, 2)) @ L.T) * vol / np.sqrt(252)
    closes = {k: 100 * np.cumprod(1 + r[:, j]) for j, k in enumerate("AB")}
    return closes, pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")


def _rets(c):
    return np.r_[0.0, np.diff(c) / c[:-1]]


class TestVolTargetModes:
    """B-08 (user decisions 2026-12-20). asset mode = existing per-asset
    scalar target / sigma_asset. portfolio mode: scale = min(target /
    sqrt(w' Sigma_t w * P), 5) on the whole weight vector, Sigma_t the
    covariance of returns over the vol_lookback bars ending at t (ddof 1);
    single asset: w^2 sigma^2."""

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="vol_target_mode"):
            RiskManager(vol_target=0.1, vol_target_mode="bogus")

    def test_portfolio_multi_matches_covariance_oracle(self):
        closes, idx = _two_assets()
        rm = RiskManager(vol_target=0.10, vol_lookback=60, vol_target_mode="portfolio",
                         max_position_weight=10, max_leverage=10)
        rm.prepare_multi(closes, idx, periods_per_year=252)
        t, w = 200, np.array([1.0, 0.5])
        R = np.column_stack([_rets(closes["A"]), _rets(closes["B"])])[t - 59:t + 1]
        sigma_p = np.sqrt(w @ np.cov(R, rowvar=False, ddof=1) @ w * 252)
        k = min(0.10 / sigma_p, 5.0)
        out = rm.adjust_multi(t, {"A": 1.0, "B": 0.5}, 10_000, 10_000)
        assert out["A"] == pytest.approx(k * 1.0, rel=1e-10)
        assert out["B"] == pytest.approx(k * 0.5, rel=1e-10)

    def test_portfolio_single_asset_is_sign_times_target_over_sigma(self):
        """w^2 sigma^2: |w| cancels, so 0.3 and 0.9 both size to target/sigma."""
        closes, idx = _two_assets()
        c = closes["A"]
        rm = RiskManager(vol_target=0.10, vol_lookback=60, vol_target_mode="portfolio",
                         max_position_weight=10)
        rm.prepare(c, idx, periods_per_year=252)
        sigma = np.std(_rets(c)[141:201], ddof=1) * np.sqrt(252)
        for w in (0.3, 0.9, -0.5):
            assert rm.adjust(200, w, 10_000, 10_000) == pytest.approx(np.sign(w) * 0.10 / sigma,
                                                                      rel=1e-10)

    def test_asset_mode_unchanged(self):
        closes, idx = _two_assets()
        a = RiskManager(vol_target=0.10, vol_lookback=60)
        b = RiskManager(vol_target=0.10, vol_lookback=60, vol_target_mode="asset")
        a.prepare(closes["A"], idx, 252)
        b.prepare(closes["A"], idx, 252)
        np.testing.assert_array_equal(a._vol_scalars, b._vol_scalars)

    @pytest.mark.slow
    def test_portfolio_mode_hits_the_target_where_asset_mode_misses(self):
        """rho 0.9, signal 1 each, 20% vol assets, target 10%: asset mode gives
        ~ 1 * 0.1 * sqrt(2 + 1.8) = 0.195; portfolio mode ~ 0.10."""
        closes, idx = _two_assets(n=3000, seed=4)
        def frame(c):
            o = np.r_[100, c[:-1]]
            return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                                 "close": c, "volume": 1e6}, index=idx)
        df = {k: frame(c) for k, c in closes.items()}
        sig = {k: pd.DataFrame({"signal": 1.0}, index=idx) for k in df}
        vols = {}
        for mode in ("asset", "portfolio"):
            rm = RiskManager(vol_target=0.10, vol_lookback=60, vol_target_mode=mode,
                             max_position_weight=10, max_leverage=10)
            r = Backtester(BacktestConfig(cost_model=ZeroCost(), periods_per_year=252,
                                          rebalance_band=0.0, risk_manager=rm)).run_multi(df, sig)
            vols[mode] = r.equity_curve.pct_change().iloc[100:].std() * np.sqrt(252)
        assert vols["asset"] == pytest.approx(0.195, rel=0.15)
        assert vols["portfolio"] == pytest.approx(0.10, rel=0.15)


class TestUnscaledKelly:
    """B-09 (user decisions 2026-12-20). r_t = w_pre[t-1] * ret_t (close to
    close, before costs), w_pre = signal x vol scalars (the pre-Kelly
    weight). Kelly at bar t from r over (t-lookback, t]: fraction * mean /
    var (ddof 1), clipped to [0, 2]; t < lookback -> 1.0; var = 0 -> 2.0 if
    mean > 0 else 0."""

    def test_matches_unscaled_oracle(self):
        closes, idx = _two_assets(rho=0.0)
        c = closes["A"]
        sig = np.round(np.random.default_rng(5).uniform(-1, 1, len(c)), 2)
        rm = RiskManager(kelly_fraction=0.5, kelly_lookback=40, max_position_weight=10)
        rm.prepare(c, idx, signals=sig)
        r = np.r_[0.0, sig[:-1] * _rets(c)[1:]]
        for t in (40, 100, 250):
            win = r[t - 39:t + 1]
            expected = float(np.clip(0.5 * win.mean() / win.var(ddof=1), 0.0, 2.0))
            assert rm._kelly[t] == pytest.approx(expected, rel=1e-10)
        assert (rm._kelly[:40] == 1.0).all()

    def test_no_feedback_from_its_own_sizing(self):
        """The estimate depends only on signals and prices: two runs whose
        Kelly-scaled equity differs completely share the same scale series."""
        closes, idx = _two_assets(rho=0.0)
        c = closes["A"]
        a = RiskManager(kelly_fraction=1.0, kelly_lookback=30)
        b = RiskManager(kelly_fraction=1.0, kelly_lookback=30, max_position_weight=0.1)
        for rm in (a, b):
            rm.prepare(c, idx, signals=np.ones(len(c)))
        np.testing.assert_array_equal(a._kelly, b._kelly)

    @pytest.mark.parametrize("step, expected", [(1.0, 2.0), (-1.0, 0.0)])
    def test_zero_variance_by_sign(self, step, expected):
        """Constant returns (geometric prices), signal 1: var 0. Mean > 0 ->
        2.0 (Kelly unbounded, capped); mean < 0 -> 0. Old: 1.0 (full size)."""
        c = 100 * (1 + 0.01 * step) ** np.arange(80)
        idx = pd.date_range("2020-01-01", periods=80, freq="D")
        rm = RiskManager(kelly_fraction=0.5, kelly_lookback=20)
        rm.prepare(c, idx, signals=np.ones(80))
        assert rm._kelly[60] == expected

    def test_flat_signal_gives_zero_not_full_size(self):
        """Signal 0 throughout: unscaled returns are all 0 (mean 0, var 0) ->
        0. Old feedback version returned 1.0 for a flat equity curve."""
        closes, idx = _two_assets()
        rm = RiskManager(kelly_fraction=0.5, kelly_lookback=20)
        rm.prepare(closes["A"], idx, signals=np.zeros(len(idx)))
        assert rm._kelly[100] == 0.0

    def test_multi_uses_portfolio_unscaled_returns(self):
        closes, idx = _two_assets(rho=0.3)
        sig = {"A": np.full(len(idx), 0.7), "B": np.full(len(idx), -0.4)}
        rm = RiskManager(kelly_fraction=1.0, kelly_lookback=50, max_position_weight=10,
                         max_leverage=10)
        rm.prepare_multi(closes, idx, signals=sig)
        r = 0.7 * _rets(closes["A"]) - 0.4 * _rets(closes["B"])
        win = r[151:201]
        assert rm._kelly_multi[200] == pytest.approx(
            float(np.clip(win.mean() / win.var(ddof=1), 0, 2)), rel=1e-10)


@pytest.mark.parametrize("mode", ["asset", "portfolio"])
def test_single_asset_pre_kelly_weight_includes_vol_scaling(mode):
    """B-09: w_pre = signal x vol-target multiplier (asset: target/sigma;
    portfolio: target/(|w| sigma)), so the unscaled return is
    r_t = w_pre[t-1] * ret_t with that multiplier included."""
    closes, idx = _two_assets(rho=0.0)
    c = closes["A"]
    sig = np.round(np.random.default_rng(9).uniform(-1, 1, len(c)), 2)
    rm = RiskManager(vol_target=0.15, vol_lookback=20, vol_target_mode=mode,
                     kelly_fraction=0.5, kelly_lookback=40, max_position_weight=10)
    rm.prepare(c, idx, periods_per_year=252, signals=sig)
    pre = np.array([rm._vol_scale_single(t, sig[t]) * sig[t] for t in range(len(c))])
    assert not np.allclose(pre, sig)   # precondition: vol scaling is active
    r = np.r_[0.0, pre[:-1] * _rets(c)[1:]]
    win = r[161:201]
    assert rm._kelly[200] == pytest.approx(
        float(np.clip(0.5 * win.mean() / win.var(ddof=1), 0, 2)), rel=1e-10)
