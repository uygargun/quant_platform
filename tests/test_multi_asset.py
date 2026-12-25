"""
Tests for multi-asset backtesting (run_multi).

Verifies:
  - Single-asset run_multi matches run() exactly
  - Two-asset hedged scenario (hand-calculated)
  - Equal-weight vs concentrated weight differences
  - Portfolio-level reconciliation invariant
  - Input validation (mismatched keys, indices, NaN, zero price)
  - Trade records include asset column
  - Independent position state per asset
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Backtester
from engine.costs import FlatCost, SqrtImpactCost, VolSlippageCost, ZeroCost


def _make_ohlcv(opens, closes, volumes=None):
    n = len(opens)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    o = np.array(opens, dtype=float)
    c = np.array(closes, dtype=float)
    h = np.maximum(o, c) + 1.0
    l = np.minimum(o, c) - 1.0
    v = np.array(volumes, dtype=float) if volumes is not None else np.ones(n) * 1000
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": v},
        index=idx,
    )


def _make_signals(index, values):
    return pd.DataFrame({"signal": values}, index=index)


# =====================================================================
# Single-asset run_multi must match run() exactly
# =====================================================================

def test_single_asset_run_multi_matches_run():
    """run_multi with one asset must produce identical results to run()."""
    df = _make_ohlcv(
        opens= [100, 100, 110, 115, 118],
        closes=[100, 110, 120, 118, 120],
    )
    sigs = _make_signals(df.index, [1.0, 1.0, 0.0, -0.5, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=5, slippage_bps=2)

    r_single = Backtester(cfg).run(df, sigs)
    r_multi = Backtester(cfg).run_multi(
        prices={"BTC": df},
        signals={"BTC": sigs},
    )

    np.testing.assert_allclose(
        r_single.equity_curve.values,
        r_multi.equity_curve.values,
        atol=1e-10,
    )

    assert len(r_single.trades) == len(r_multi.trades)
    if len(r_single.trades) > 0:
        for col in ["avg_entry", "exit_price", "shares", "gross_pnl", "cost", "pnl"]:
            np.testing.assert_allclose(
                r_single.trades[col].values,
                r_multi.trades[col].values,
                atol=1e-10,
                err_msg=f"Column '{col}' differs",
            )
        # Multi-asset trades have an 'asset' column
        assert all(r_multi.trades["asset"] == "BTC")


# =====================================================================
# Two-asset hedged scenario (hand-calculated, zero costs)
# =====================================================================

def test_two_asset_hedged_hand_calculated():
    """
    Two assets: A goes up, B goes down. Equal long weights.
    Zero costs. Prices are symmetric so gains and losses offset.

    Asset A: opens=[100, 100, 120], closes=[100, 120, 120]
    Asset B: opens=[100, 100, 80],  closes=[100, 80, 80]

    Bar 0: equity=10000, signal_A=0.5, signal_B=0.5
           Fill at bar1: A@100 -> 50 shares, B@100 -> 50 shares
           cash = 10000 - 50*100 - 50*100 = 0
    Bar 1: equity = 0 + 50*120 + 50*80 = 10000
           signal=0 for both, sell at bar2 opens
           A: sell 50 @ 120 -> +6000, B: sell 50 @ 80 -> +4000
           cash = 0 + 6000 + 4000 = 10000
    Bar 2: equity = 10000

    Net PnL = 0 (perfect hedge).
    """
    df_a = _make_ohlcv(opens=[100, 100, 120], closes=[100, 120, 120])
    df_b = _make_ohlcv(opens=[100, 100, 80],  closes=[100, 80, 80])

    sig_a = _make_signals(df_a.index, [0.5, 0.0, 0.0])
    sig_b = _make_signals(df_b.index, [0.5, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run_multi(
        prices={"A": df_a, "B": df_b},
        signals={"A": sig_a, "B": sig_b},
    )

    assert result.equity_curve.iloc[0] == pytest.approx(10_000)
    assert result.equity_curve.iloc[1] == pytest.approx(10_000)
    assert result.equity_curve.iloc[2] == pytest.approx(10_000)
    assert result.metrics["total_return"] == pytest.approx(0.0)


# =====================================================================
# Two-asset: long A, short B (spread trade)
# =====================================================================

def test_two_asset_long_short_spread():
    """
    Long asset A (+0.5), short asset B (-0.5). Both go up.
    A profits, B loses. Net depends on magnitude.

    Asset A: opens=[100, 100, 110], closes=[100, 110, 110]  (+10%)
    Asset B: opens=[100, 100, 105], closes=[100, 105, 105]  (+5%)

    Bar 0: equity=10000
           A: buy 50 @ 100 = 5000
           B: short 50 @ 100 = -5000 (receive cash)
           cash = 10000 - 5000 + 5000 = 10000
    Bar 1: equity = 10000 + 50*110 + (-50)*105 = 10000 + 5500 - 5250 = 10250
           signal=0, close both at bar2
           A: sell 50 @ 110 -> +5500
           B: cover 50 @ 105 -> -5250
           cash = 10000 + 5500 - 5250 = 10250
    Bar 2: equity = 10250

    PnL = +250
    """
    df_a = _make_ohlcv(opens=[100, 100, 110], closes=[100, 110, 110])
    df_b = _make_ohlcv(opens=[100, 100, 105], closes=[100, 105, 105])

    sig_a = _make_signals(df_a.index, [0.5, 0.0, 0.0])
    sig_b = _make_signals(df_b.index, [-0.5, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run_multi(
        prices={"A": df_a, "B": df_b},
        signals={"A": sig_a, "B": sig_b},
    )

    assert result.equity_curve.iloc[1] == pytest.approx(10_250)
    assert result.equity_curve.iloc[2] == pytest.approx(10_250)

    # Two completed trades (one per asset)
    assert len(result.trades) == 2
    assert set(result.trades["asset"]) == {"A", "B"}


# =====================================================================
# Portfolio reconciliation: sum(trade.pnl) == equity change
# =====================================================================

def _run_multi_reconciliation(cost_model, n_assets=3):
    """Random multi-asset run, verify invariant."""
    rng = np.random.default_rng(42)
    n = 80

    prices = {}
    signals = {}
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")

    for j in range(n_assets):
        name = f"asset_{j}"
        o = 100 + np.cumsum(rng.normal(0, 0.5, n))
        c = o + rng.normal(0, 0.3, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        v = rng.uniform(10_000, 100_000, n)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        prices[name] = pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )

        # Random weights that sum to roughly ±1 across assets
        s = np.clip(rng.normal(0, 0.3, n), -0.5, 0.5)
        s[-3:] = 0.0  # force flat at end
        signals[name] = pd.DataFrame({"signal": s}, index=idx)

    cfg = BacktestConfig(initial_capital=10_000, cost_model=cost_model)
    result = Backtester(cfg).run_multi(prices, signals)

    assert not np.any(np.isnan(result.equity_curve.values))

    equity_change = result.equity_curve.iloc[-1] - cfg.initial_capital
    trade_pnl = result.trades["pnl"].sum() if len(result.trades) > 0 else 0.0
    assert trade_pnl == pytest.approx(equity_change, abs=1e-4), (
        f"Reconciliation failed: trade_pnl={trade_pnl:.4f}, "
        f"equity_change={equity_change:.4f}"
    )

    # Per-trade identity: pnl == gross_pnl - cost
    for _, t in result.trades.iterrows():
        assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["cost"], abs=1e-10)


def test_multi_reconciliation_zero_cost():
    _run_multi_reconciliation(ZeroCost())


def test_multi_reconciliation_flat_cost():
    _run_multi_reconciliation(FlatCost(bps=10.0))


def test_multi_reconciliation_sqrt_impact():
    _run_multi_reconciliation(SqrtImpactCost(sigma=0.03, adv=500_000))


def test_multi_reconciliation_5_assets():
    _run_multi_reconciliation(FlatCost(bps=5.0), n_assets=5)


# =====================================================================
# Equal weight vs concentrated — different equity paths
# =====================================================================

def test_equal_vs_concentrated_differ():
    """
    50/50 across two assets vs 100% in one asset must produce
    different equity curves (unless assets are perfectly correlated).
    """
    rng = np.random.default_rng(123)
    n = 30
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")

    def _random_ohlcv():
        o = 100 + np.cumsum(rng.normal(0, 0.5, n))
        c = o + rng.normal(0, 0.3, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        v = np.ones(n) * 50_000
        return pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )

    df_a = _random_ohlcv()
    df_b = _random_ohlcv()

    # Equal weight: 0.5 each
    sigs_eq_a = _make_signals(idx, [0.5] * (n - 1) + [0.0])
    sigs_eq_b = _make_signals(idx, [0.5] * (n - 1) + [0.0])

    # Concentrated: 1.0 in A only
    sigs_conc_a = _make_signals(idx, [1.0] * (n - 1) + [0.0])
    sigs_conc_b = _make_signals(idx, [0.0] * n)

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)

    r_eq = Backtester(cfg).run_multi(
        prices={"A": df_a, "B": df_b},
        signals={"A": sigs_eq_a, "B": sigs_eq_b},
    )
    r_conc = Backtester(cfg).run_multi(
        prices={"A": df_a, "B": df_b},
        signals={"A": sigs_conc_a, "B": sigs_conc_b},
    )

    assert r_eq.equity_curve.iloc[-1] != pytest.approx(
        r_conc.equity_curve.iloc[-1], abs=1.0
    )


# =====================================================================
# Independent position state per asset
# =====================================================================

def test_positions_independent():
    """
    Asset A holds long, asset B flips short → long.
    A's position must not be affected by B's flip.
    """
    df_a = _make_ohlcv(
        opens= [100, 100, 100, 100, 100],
        closes=[100, 100, 100, 100, 100],
    )
    df_b = _make_ohlcv(
        opens= [100, 100, 100, 100, 100],
        closes=[100, 100, 100, 100, 100],
    )

    # A: stay long the whole time, then flat
    sig_a = _make_signals(df_a.index, [0.3, 0.3, 0.3, 0.0, 0.0])
    # B: go short, then flip long, then flat
    sig_b = _make_signals(df_b.index, [-0.3, 0.3, 0.0, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run_multi(
        prices={"A": df_a, "B": df_b},
        signals={"A": sig_a, "B": sig_b},
    )

    # With flat prices and zero costs, equity should stay at 10000
    np.testing.assert_allclose(
        result.equity_curve.values,
        [10_000.0] * 5,
        atol=1e-6,
    )

    # B should have a completed short trade (entry→flip) and long trade (flip→exit)
    b_trades = result.trades[result.trades["asset"] == "B"]
    assert len(b_trades) >= 2  # short close + long close


# =====================================================================
# Input validation
# =====================================================================

def test_mismatched_keys_raises():
    df = _make_ohlcv(opens=[100, 100], closes=[100, 100])
    sig = _make_signals(df.index, [0.0, 0.0])

    cfg = BacktestConfig()
    with pytest.raises(ValueError, match="keys"):
        Backtester(cfg).run_multi(
            prices={"A": df},
            signals={"B": sig},
        )


def test_empty_prices_raises():
    cfg = BacktestConfig()
    with pytest.raises(ValueError, match="empty"):
        Backtester(cfg).run_multi(prices={}, signals={})


def test_mismatched_index_raises():
    idx1 = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    idx2 = pd.date_range("2024-02-01", periods=3, freq="h", tz="UTC")

    df_a = pd.DataFrame(
        {"open": [100]*3, "high": [101]*3, "low": [99]*3,
         "close": [100]*3, "volume": [1000]*3},
        index=idx1,
    )
    df_b = pd.DataFrame(
        {"open": [100]*3, "high": [101]*3, "low": [99]*3,
         "close": [100]*3, "volume": [1000]*3},
        index=idx2,
    )
    sig_a = _make_signals(idx1, [0.0]*3)
    sig_b = _make_signals(idx1, [0.0]*3)

    cfg = BacktestConfig()
    with pytest.raises(ValueError, match="does not match"):
        Backtester(cfg).run_multi(
            prices={"A": df_a, "B": df_b},
            signals={"A": sig_a, "B": sig_b},
        )


def test_nan_signal_multi_raises():
    df = _make_ohlcv(opens=[100, 100], closes=[100, 100])
    sig_ok = _make_signals(df.index, [0.0, 0.0])
    sig_nan = _make_signals(df.index, [float("nan"), 0.0])

    cfg = BacktestConfig()
    with pytest.raises(ValueError, match="NaN"):
        Backtester(cfg).run_multi(
            prices={"A": df, "B": df},
            signals={"A": sig_ok, "B": sig_nan},
        )


def test_zero_price_multi_raises():
    df_ok = _make_ohlcv(opens=[100, 100], closes=[100, 100])
    df_bad = _make_ohlcv(opens=[100, 0], closes=[100, 50])

    sig = _make_signals(df_ok.index, [1.0, 0.0])

    cfg = BacktestConfig(commission_bps=0, slippage_bps=0)
    with pytest.raises(ValueError, match="Fill price"):
        Backtester(cfg).run_multi(
            prices={"A": df_ok, "B": df_bad},
            signals={"A": sig, "B": sig},
        )


# =====================================================================
# No trades when all signals are zero
# =====================================================================

def test_no_trades_all_zero_signals():
    df_a = _make_ohlcv(opens=[100, 110, 120], closes=[100, 110, 120])
    df_b = _make_ohlcv(opens=[50, 55, 60], closes=[50, 55, 60])
    sig = _make_signals(df_a.index, [0.0, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000)
    result = Backtester(cfg).run_multi(
        prices={"A": df_a, "B": df_b},
        signals={"A": sig, "B": sig},
    )

    assert len(result.trades) == 0
    assert result.metrics["total_trades"] == 0
    np.testing.assert_allclose(result.equity_curve.values, [10_000]*3, atol=1e-10)


# =====================================================================
# Cost drag with multiple assets
# =====================================================================

def test_multi_asset_cost_drag():
    """With costs, multi-asset trading should produce lower equity than zero-cost."""
    n = 15
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(99)

    def _ohlcv():
        o = 100 + np.cumsum(rng.normal(0, 0.3, n))
        c = o + rng.normal(0, 0.2, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        v = np.ones(n) * 50_000
        return pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )

    prices = {"X": _ohlcv(), "Y": _ohlcv()}
    sigs_raw = np.clip(rng.normal(0, 0.3, n), -0.4, 0.4)
    sigs_raw[-2:] = 0.0
    signals = {
        "X": _make_signals(idx, sigs_raw),
        "Y": _make_signals(idx, -sigs_raw),  # opposite direction
    }

    r_free = Backtester(BacktestConfig(
        initial_capital=10_000, cost_model=ZeroCost()
    )).run_multi(prices, signals)

    r_cost = Backtester(BacktestConfig(
        initial_capital=10_000, cost_model=FlatCost(bps=50.0)
    )).run_multi(prices, signals)

    assert r_free.equity_curve.iloc[-1] > r_cost.equity_curve.iloc[-1]


# =====================================================================
# VolSlippageCost: prepare() is called per asset in run_multi
# =====================================================================

def test_vol_slippage_single_vs_multi_consistency():
    """VolSlippageCost single-asset run() vs run_multi() must match."""
    rng = np.random.default_rng(77)
    n = 60
    opens = 100 + np.cumsum(rng.normal(0, 1.0, n))
    closes = opens + rng.normal(0, 0.5, n)
    opens = np.maximum(opens, 1.0)
    closes = np.maximum(closes, 1.0)
    volumes = rng.uniform(50_000, 200_000, n)
    df = _make_ohlcv(opens, closes, volumes)

    sigs_vals = np.clip(rng.normal(0, 0.3, n), -0.8, 0.8)
    sigs_vals[-3:] = 0.0
    sigs = _make_signals(df.index, sigs_vals)

    cost = VolSlippageCost(base_slippage_bps=5.0, commission_bps=5.0, lookback=10)
    cfg_single = BacktestConfig(initial_capital=10_000, cost_model=cost)
    r_single = Backtester(cfg_single).run(df, sigs)

    cost2 = VolSlippageCost(base_slippage_bps=5.0, commission_bps=5.0, lookback=10)
    cfg_multi = BacktestConfig(initial_capital=10_000, cost_model=cost2)
    r_multi = Backtester(cfg_multi).run_multi(
        prices={"X": df}, signals={"X": sigs},
    )

    np.testing.assert_allclose(
        r_single.equity_curve.values,
        r_multi.equity_curve.values,
        atol=1e-10,
        err_msg="VolSlippageCost: single run() vs run_multi() mismatch",
    )
    assert len(r_single.trades) == len(r_multi.trades)
    if len(r_single.trades) > 0:
        for col in ["shares", "cost", "pnl"]:
            np.testing.assert_allclose(
                r_single.trades[col].values,
                r_multi.trades[col].values,
                atol=1e-10,
                err_msg=f"VolSlippageCost: column '{col}' differs",
            )


def test_vol_slippage_prepare_actually_invoked():
    """Verify VolSlippageCost._vol_scalar is populated per asset in run_multi."""
    n = 30
    rng = np.random.default_rng(88)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")

    # Two assets with very different volatility
    def _ohlcv(vol_scale):
        o = 100 + np.cumsum(rng.normal(0, vol_scale, n))
        c = o + rng.normal(0, vol_scale * 0.5, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        v = np.ones(n) * 100_000
        return pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )

    df_calm = _ohlcv(0.3)
    df_wild = _ohlcv(3.0)

    sig = _make_signals(idx, [0.5] * (n - 3) + [0.0] * 3)

    cost = VolSlippageCost(base_slippage_bps=10.0, commission_bps=2.0, lookback=5)
    cfg = BacktestConfig(initial_capital=10_000, cost_model=cost)

    # Run multi to trigger prepare per asset
    result = Backtester(cfg).run_multi(
        prices={"calm": df_calm, "wild": df_wild},
        signals={"calm": sig, "wild": sig},
    )

    # The original cost model should NOT have _vol_scalar set for
    # any specific asset (it was copied, not mutated in place)
    # Instead, verify that the result has trades with non-zero costs
    assert len(result.trades) > 0
    assert result.trades["cost"].sum() > 0

    # Verify both assets have trades with different cost profiles
    calm_trades = result.trades[result.trades["asset"] == "calm"]
    wild_trades = result.trades[result.trades["asset"] == "wild"]
    assert len(calm_trades) > 0, "calm asset should have trades"
    assert len(wild_trades) > 0, "wild asset should have trades"

    # Compute cost-per-notional (cost rate) to normalize for position size
    # cost_rate = cost / (shares * exit_price) per trade
    calm_rates = (calm_trades["cost"] /
                  (calm_trades["shares"] * calm_trades["exit_price"])).values
    wild_rates = (wild_trades["cost"] /
                  (wild_trades["shares"] * wild_trades["exit_price"])).values
    # With 10x vol difference, the cost rates should differ
    assert not np.allclose(calm_rates.mean(), wild_rates.mean(), atol=1e-6), (
        "Per-asset vol scaling should produce different cost rates"
    )


def test_vol_slippage_multi_differs_from_flat_fallback():
    """
    If prepare() is NOT called, VolSlippageCost degrades to scalar=1.0
    (flat). Verify that the fixed run_multi produces DIFFERENT results
    from a FlatCost with equivalent base rate, proving vol-scaling is active.
    """
    rng = np.random.default_rng(55)
    n = 50
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")

    def _ohlcv():
        o = 100 + np.cumsum(rng.normal(0, 2.0, n))
        c = o + rng.normal(0, 1.0, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        v = np.ones(n) * 100_000
        return pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )

    prices = {"A": _ohlcv(), "B": _ohlcv()}
    sigs_raw = np.clip(rng.normal(0, 0.4, n), -0.5, 0.5)
    sigs_raw[-3:] = 0.0
    signals = {
        "A": _make_signals(idx, sigs_raw),
        "B": _make_signals(idx, -sigs_raw),
    }

    # VolSlippageCost: base=10bps + commission=0, so at scalar=1.0 it's 10bps
    r_vol = Backtester(BacktestConfig(
        initial_capital=10_000,
        cost_model=VolSlippageCost(base_slippage_bps=10.0, commission_bps=0.0, lookback=10),
    )).run_multi(prices, signals)

    # FlatCost at exactly 10bps — this is what VolSlippageCost degrades to
    # if prepare() were never called (scalar=1.0 for all bars)
    r_flat = Backtester(BacktestConfig(
        initial_capital=10_000,
        cost_model=FlatCost(bps=10.0),
    )).run_multi(prices, signals)

    # They should differ because vol-scaling adjusts costs per bar
    assert r_vol.equity_curve.iloc[-1] != pytest.approx(
        r_flat.equity_curve.iloc[-1], abs=0.01
    ), "VolSlippageCost should differ from flat fallback — prepare() must be active"


def test_vol_slippage_multi_reconciliation():
    """Portfolio reconciliation invariant with VolSlippageCost in run_multi."""
    rng = np.random.default_rng(321)
    n = 80
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")

    prices = {}
    signals = {}
    for j in range(3):
        name = f"asset_{j}"
        o = 100 + np.cumsum(rng.normal(0, 1.0, n))
        c = o + rng.normal(0, 0.5, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        v = rng.uniform(20_000, 150_000, n)
        prices[name] = pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )
        s = np.clip(rng.normal(0, 0.3, n), -0.5, 0.5)
        s[-3:] = 0.0
        signals[name] = pd.DataFrame({"signal": s}, index=idx)

    cost = VolSlippageCost(base_slippage_bps=8.0, commission_bps=3.0, lookback=15)
    cfg = BacktestConfig(initial_capital=10_000, cost_model=cost)
    result = Backtester(cfg).run_multi(prices, signals)

    assert not np.any(np.isnan(result.equity_curve.values))

    equity_change = result.equity_curve.iloc[-1] - cfg.initial_capital
    trade_pnl = result.trades["pnl"].sum() if len(result.trades) > 0 else 0.0
    assert trade_pnl == pytest.approx(equity_change, abs=1e-4), (
        f"Reconciliation failed: trade_pnl={trade_pnl:.4f}, "
        f"equity_change={equity_change:.4f}"
    )

    for _, t in result.trades.iterrows():
        assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["cost"], abs=1e-10)


def test_vol_slippage_no_shared_state_between_assets():
    """Per-asset cost model copies must not share mutable state."""
    import copy

    cost = VolSlippageCost(base_slippage_bps=5.0, commission_bps=5.0, lookback=10)
    n = 30
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")

    closes_a = np.linspace(100, 110, n)  # gentle uptrend
    closes_b = np.linspace(100, 200, n)  # steep uptrend (higher vol)

    cm_a = copy.copy(cost)
    cm_a.prepare(closes_a, idx)

    cm_b = copy.copy(cost)
    cm_b.prepare(closes_b, idx)

    # Original should be untouched
    assert cost._vol_scalar is None

    # Each copy should have its own _vol_scalar
    assert cm_a._vol_scalar is not None
    assert cm_b._vol_scalar is not None
    assert cm_a._vol_scalar is not cm_b._vol_scalar

    # The scalars should differ since the price series differ
    assert not np.allclose(cm_a._vol_scalar, cm_b._vol_scalar)


def test_vol_slippage_multi_edge_case_single_bar_lookback():
    """VolSlippageCost with lookback=1 in multi-asset mode."""
    n = 10
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(42)

    def _ohlcv():
        o = 100 + np.cumsum(rng.normal(0, 1.0, n))
        c = o + rng.normal(0, 0.5, n)
        o = np.maximum(o, 1.0)
        c = np.maximum(c, 1.0)
        h = np.maximum(o, c) + 1.0
        l = np.minimum(o, c) - 1.0
        v = np.ones(n) * 50_000
        return pd.DataFrame(
            {"open": o, "high": h, "low": l, "close": c, "volume": v},
            index=idx,
        )

    prices = {"A": _ohlcv(), "B": _ohlcv()}
    sigs_raw = [0.5] * (n - 2) + [0.0] * 2
    signals = {
        "A": _make_signals(idx, sigs_raw),
        "B": _make_signals(idx, sigs_raw),
    }

    cost = VolSlippageCost(base_slippage_bps=5.0, commission_bps=5.0, lookback=1)
    cfg = BacktestConfig(initial_capital=10_000, cost_model=cost)

    # Should not raise
    result = Backtester(cfg).run_multi(prices, signals)
    assert not np.any(np.isnan(result.equity_curve.values))
    assert len(result.trades) > 0


# =====================================================================
# Multi-asset stop-loss / take-profit (parity with single-asset engine)
# =====================================================================

def test_multi_asset_stop_loss_matches_single_asset():
    """A stop-loss on one asset of a multi-asset run must fire identically
    to the same asset backtested alone (flat prices keep the other asset
    inert)."""
    # Asset A: long entry at 100, then a bar whose low pierces the 5% stop.
    df_a = _make_ohlcv(
        opens= [100, 100, 100, 100, 100],
        closes=[100, 100,  90,  90,  90],   # bar 2 low = 89 → stop at 95 hit
    )
    # Asset B: completely flat, no signals.
    df_b = _make_ohlcv(
        opens= [50, 50, 50, 50, 50],
        closes=[50, 50, 50, 50, 50],
    )
    sigs_a = _make_signals(df_a.index, [1.0, 1.0, 1.0, 1.0, 0.0])
    sigs_b = _make_signals(df_b.index, [0.0, 0.0, 0.0, 0.0, 0.0])

    cfg = BacktestConfig(
        initial_capital=10_000, cost_model=ZeroCost(), stop_loss_pct=0.05,
    )

    r_single = Backtester(cfg).run(df_a, sigs_a)
    r_multi = Backtester(cfg).run_multi(
        {"A": df_a, "B": df_b}, {"A": sigs_a, "B": sigs_b},
    )

    # The stop fired in both runs at the same price
    assert len(r_single.trades) >= 1
    a_trades = r_multi.trades[r_multi.trades["asset"] == "A"]
    assert len(a_trades) == len(r_single.trades)
    np.testing.assert_allclose(
        a_trades["exit_price"].values, r_single.trades["exit_price"].values,
    )
    # Stop price = 100 * (1 - 0.05) = 95
    assert a_trades.iloc[0]["exit_price"] == pytest.approx(95.0)
    # Portfolio equity matches single-asset equity (B never trades)
    np.testing.assert_allclose(
        r_multi.equity_curve.values, r_single.equity_curve.values,
    )


def test_multi_asset_take_profit_fires_per_asset():
    """Take-profit closes only the asset that hit its target."""
    df_a = _make_ohlcv(
        opens= [100, 100, 100, 100],
        closes=[100, 100, 112, 112],   # bar 2 high = 113 → TP at 110 hit
    )
    df_b = _make_ohlcv(
        opens= [50, 50, 50, 50],
        closes=[50, 50, 50, 50],       # never reaches +10%
    )
    sigs_a = _make_signals(df_a.index, [1.0, 1.0, 1.0, 1.0])
    sigs_b = _make_signals(df_b.index, [1.0, 1.0, 1.0, 1.0])

    cfg = BacktestConfig(
        initial_capital=10_000, cost_model=ZeroCost(), take_profit_pct=0.10,
    )
    result = Backtester(cfg).run_multi(
        {"A": df_a, "B": df_b}, {"A": sigs_a, "B": sigs_b},
    )

    closed_assets = set(result.trades["asset"])
    assert "A" in closed_assets
    a_trades = result.trades[result.trades["asset"] == "A"]
    # TP price = 100 * 1.10 = 110, profitable long exit
    assert a_trades.iloc[0]["exit_price"] == pytest.approx(110.0)
    assert a_trades.iloc[0]["pnl"] > 0


# ── A-13: run_multi close_on_end, open positions, benchmark ──────────

def _a13_df(seed, n=150):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    o = np.roll(c, 1) * (1 + rng.normal(0, 0.002, n))
    o[0] = 100.0
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002,
                       "low": np.minimum(o, c) * 0.998, "close": c, "volume": 1e6}, index=idx)
    w = np.clip(np.cumsum(rng.normal(0, 0.3, n)) / 5, -1, 1)
    w[-3:] = 0.7 if seed % 2 == 0 else -0.7          # end in a position
    return df, pd.DataFrame({"signal": w}, index=idx)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("cfg_kw", [
    {}, {"close_on_end": True},
    {"close_on_end": True, "stop_loss_pct": 0.02, "take_profit_pct": 0.04},
    {"close_on_end": True, "volume_limit": 0.5},
], ids=["default", "close_on_end", "close_on_end+sl_tp", "close_on_end+volume_limit"])
def test_one_asset_multi_matches_single(seed, cfg_kw):
    """A-13 parity: run_multi with one asset must equal Backtester.run for every
    config flag — equity, trades, open positions and ALL metrics, including the
    benchmark-relative ones (alpha, beta, information ratio, tracking error).
    Before the fix close_on_end was ignored, open_positions was None and the
    benchmark metrics were missing."""
    df, sig = _a13_df(seed)
    cfg = BacktestConfig(cost_model=FlatCost(bps=8), **cfg_kw)
    s = Backtester(cfg).run(df, sig)
    m = Backtester(cfg).run_multi({"A": df}, {"A": sig})
    np.testing.assert_allclose(m.equity_curve.to_numpy(), s.equity_curve.to_numpy(), rtol=1e-12)
    pd.testing.assert_frame_equal(m.trades.drop(columns="asset").reset_index(drop=True),
                                  s.trades.reset_index(drop=True), rtol=1e-12)
    assert m.open_positions is not None
    pd.testing.assert_frame_equal(m.open_positions.drop(columns="asset").reset_index(drop=True),
                                  s.open_positions.reset_index(drop=True), rtol=1e-12)
    assert set(m.metrics) == set(s.metrics)
    for k, v in s.metrics.items():
        assert m.metrics[k] == pytest.approx(v, rel=1e-10, abs=1e-12), k
    np.testing.assert_allclose(m.benchmark_equity.to_numpy(), s.benchmark_equity.to_numpy(),
                               rtol=1e-12)


@pytest.mark.parametrize("cost", ["vol_slippage", "sqrt_impact"])
def test_one_asset_parity_volume_dependent_costs(cost):
    """Parity with costs that depend on the bar's volume and index, and
    varying volume, so the liquidation's vols[-1] / bar_idx=n-1 are checked
    (FlatCost with constant volume cannot tell them apart)."""
    df, sig = _a13_df(0)
    df = df.assign(volume=np.random.default_rng(9).uniform(2e5, 2e6, len(df)))
    cm = VolSlippageCost() if cost == "vol_slippage" else SqrtImpactCost()
    cfg = BacktestConfig(cost_model=cm, close_on_end=True)
    s = Backtester(cfg).run(df, sig)
    cfg2 = BacktestConfig(cost_model=VolSlippageCost() if cost == "vol_slippage"
                          else SqrtImpactCost(), close_on_end=True)
    m = Backtester(cfg2).run_multi({"A": df}, {"A": sig})
    np.testing.assert_allclose(m.equity_curve.to_numpy(), s.equity_curve.to_numpy(), rtol=1e-12)
    pd.testing.assert_frame_equal(m.trades.drop(columns="asset").reset_index(drop=True),
                                  s.trades.reset_index(drop=True), rtol=1e-12)


def test_close_on_end_mixed_long_short_hand_values():
    """Capital 10000, FlatCost 10 bps. A: open = close = 100 except close[3] =
    110, weight +0.5. B: 50 except close[3] = 40, weight -0.5. Entry at open[1]:
    A long 50 sh (cost 5), B short 100 sh (cost 5); cash 9990. Liquidation at
    the last closes: A sells 50 @110 (cost 5.5), B covers 100 @40 (cost 4.0).
    Final equity = cash = 9990 + 5500 - 4000 - 5.5 - 4.0 = 11480.5.
    Trades: A gross 500, cost 10.5, pnl 489.5; B gross 1000, cost 9, pnl 991."""
    idx = pd.date_range("2020-01-01", periods=4, freq="D", tz="UTC")
    def px(o, c):
        o, c = np.asarray(o, float), np.asarray(c, float)
        return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                             "close": c, "volume": 1e6}, index=idx)
    a = px([100] * 4, [100, 100, 100, 110])
    b = px([50] * 4, [50, 50, 50, 40])
    r = Backtester(BacktestConfig(cost_model=FlatCost(bps=10), close_on_end=True)).run_multi(
        {"A": a, "B": b},
        {"A": pd.DataFrame({"signal": 0.5}, index=idx),
         "B": pd.DataFrame({"signal": -0.5}, index=idx)})
    assert r.equity_curve.iloc[-1] == pytest.approx(11480.5, abs=1e-9)
    t = r.trades.set_index("asset")
    assert (t.loc["A", "gross_pnl"], t.loc["A", "cost"], t.loc["A", "pnl"]) == pytest.approx(
        (500.0, 10.5, 489.5), abs=1e-9)
    assert (t.loc["B", "gross_pnl"], t.loc["B", "cost"], t.loc["B", "pnl"]) == pytest.approx(
        (1000.0, 9.0, 991.0), abs=1e-9)
    assert len(r.open_positions) == 0


def test_close_on_end_liquidates_every_asset():
    """Two assets, both long at the end: close_on_end must leave no open
    position, and each asset gets a closing trade at the last bar."""
    a, sa = _a13_df(0)
    b, sb = _a13_df(2)
    r = Backtester(BacktestConfig(cost_model=FlatCost(bps=8), close_on_end=True)).run_multi(
        {"A": a, "B": b}, {"A": sa * 0.5, "B": sb * 0.5})
    assert len(r.open_positions) == 0
    assert set(r.trades.loc[r.trades["exit_time"] == a.index[-1], "asset"]) == {"A", "B"}


def test_equal_weight_buy_and_hold_benchmark():
    """User decisions 2026-12-19 (equal weight, held) and 2026-12-20 (B-07:
    same engine, timing and costs as the strategy). Changed from "split at
    the first close": the benchmark buys at open[1] like any signal.
    A opens 100, closes 100, 105, 110; B opens 50, closes 50, 45, 40.
    Weights 0.5: A 5000/100 = 50 shares, B 5000/50 = 100 shares at open[1].
    Equity: 10000, 50*105 + 100*45 = 9750, 50*110 + 100*40 = 9500."""
    idx = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    def px(o, c):
        o, c = np.asarray(o, float), np.asarray(c, float)
        return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                             "close": c, "volume": 1e6}, index=idx)
    flat = pd.DataFrame({"signal": 0.0}, index=idx)
    r = Backtester(BacktestConfig(cost_model=ZeroCost())).run_multi(
        {"A": px([100] * 3, [100, 105, 110]), "B": px([50] * 3, [50, 45, 40])},
        {"A": flat, "B": flat})
    np.testing.assert_allclose(r.benchmark_equity.to_numpy(), [10000.0, 9750.0, 9500.0],
                               rtol=1e-12)
    assert "alpha" in r.metrics and "beta" in r.metrics


def test_multi_benchmark_pays_the_cost_model():
    """B-07: same as above with FlatCost 10 bps: entry costs 5000 * 10 bps =
    5 per asset, so equity is 10 lower on bars 1 and 2."""
    from engine.costs import FlatCost
    idx = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    def px(o, c):
        o, c = np.asarray(o, float), np.asarray(c, float)
        return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                             "close": c, "volume": 1e6}, index=idx)
    flat = pd.DataFrame({"signal": 0.0}, index=idx)
    r = Backtester(BacktestConfig(cost_model=FlatCost(bps=10))).run_multi(
        {"A": px([100] * 3, [100, 105, 110]), "B": px([50] * 3, [50, 45, 40])},
        {"A": flat, "B": flat})
    np.testing.assert_allclose(r.benchmark_equity.to_numpy(), [10000.0, 9740.0, 9490.0],
                               rtol=1e-12)


def test_multi_capped_residual_completes():
    """N-08 in run_multi: A's first fill is capped at 97 of 100 shares (weight
    1.0 of 10000 at 100); the 3% residual inside the 5% band still fills."""
    idx = pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC")
    a = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                      "volume": [97, 1e6, 1e6, 1e6, 1e6]}, index=idx)
    sig = pd.DataFrame({"signal": 1.0}, index=idx)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), volume_limit=1.0)).run_multi(
        {"A": a}, {"A": sig})
    assert r.open_positions.iloc[0]["shares"] == pytest.approx(100.0)


def test_multi_benchmark_timing_with_a_gap():
    """open[1] != close[0]: A buys 5000/102 shares at 102, B 5000/48 at 48.
    Equity at close 1: 5000/102*105 + 5000/48*45; close 2: *110 and *40."""
    idx = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC")
    def px(o, c):
        o, c = np.asarray(o, float), np.asarray(c, float)
        return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                             "close": c, "volume": 1e6}, index=idx)
    flat = pd.DataFrame({"signal": 0.0}, index=idx)
    r = Backtester(BacktestConfig(cost_model=ZeroCost())).run_multi(
        {"A": px([100, 102, 108], [100, 105, 110]), "B": px([50, 48, 44], [50, 45, 40])},
        {"A": flat, "B": flat})
    a, b = 5000 / 102, 5000 / 48
    np.testing.assert_allclose(r.benchmark_equity.to_numpy(),
                               [10_000, a * 105 + b * 45, a * 110 + b * 40], rtol=1e-12)


# ── B5 / N-07: leverage cap with stopped-out and non-tradable assets ──

def _n07_px(lows=None, vols=None, n=6):
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    c = np.full(n, 100.0)
    lo = c if lows is None else np.asarray(lows, float)
    v = 1e6 if vols is None else np.asarray(vols, float)
    return pd.DataFrame({"open": c, "high": c, "low": lo, "close": c, "volume": v}, index=idx)


def test_stopped_asset_reserves_no_leverage_budget():
    """N-07 (user decision 2026-12-20): signals 1/1, max_leverage 1. Both
    start at 0.5 (50 shares at 100). B's stop (5%) fills at 95 on bar 2:
    loss 50 * 5 = 250, equity 9750. B is blocked and reserves no budget, so
    A goes to weight 1.0 = 9750 / 100 = 97.5 shares (old: weight 0.5)."""
    from engine.risk import RiskManager
    a, b = _n07_px(), _n07_px(lows=[100, 100, 90, 100, 100, 100])
    sig = pd.DataFrame({"signal": 1.0}, index=a.index)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05, rebalance_band=0.0,
                                  risk_manager=RiskManager(max_leverage=1.0))).run_multi(
        {"A": a, "B": b}, {"A": sig, "B": sig})
    op = r.open_positions.set_index("asset")["shares"]
    assert op["A"] == pytest.approx(97.5) and "B" not in op.index


@pytest.mark.parametrize("cap", ["risk_manager", "max_gross"])
def test_non_tradable_holding_counts_at_current_exposure(cap):
    """B holds weight 1.0 (100 shares) and cannot trade at opens 3 and 4
    (zero volume); A's signal turns 1 at bar 2; cap 1. A's close spikes to
    110 on bar 3 (open 4 = 110, back to 100 at bar 5). Old: A bought 0.5 at
    open 3 = 100 while B stayed at 1.0 (gross 1.5) and equity at close 3 =
    10000 + 50 * 10 = 10500. Now A gets cap - |B| = 0 there: equity stays
    10000; at open 5 (B tradable) both go to 0.5."""
    from engine.risk import RiskManager
    a = _n07_px()
    a["close"] = [100, 100, 100, 110, 100, 100.0]
    a["open"] = [100, 100, 100, 100, 110, 100.0]
    a["high"] = a[["open", "close"]].max(axis=1)
    a["low"] = a[["open", "close"]].min(axis=1)
    b = _n07_px(vols=[1e6, 1e6, 1e6, 0, 0, 1e6])
    sa = pd.DataFrame({"signal": [0, 0, 1, 1, 1, 1.0]}, index=a.index)
    sb = pd.DataFrame({"signal": 1.0}, index=a.index)
    kw = ({"risk_manager": RiskManager(max_leverage=1.0)} if cap == "risk_manager"
          else {"max_gross_leverage": 1.0})
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), rebalance_band=0.0, **kw)).run_multi(
        {"A": a, "B": b}, {"A": sa, "B": sb})
    np.testing.assert_allclose(r.equity_curve.values[:5], [10_000] * 5, rtol=1e-12)
    assert r.open_positions.set_index("asset")["shares"].to_dict() == pytest.approx(
        {"A": 50.0, "B": 50.0})


def test_actual_gross_never_exceeds_the_cap(monkeypatch):
    """Property (no stops, so the last fill at a timestamp is the open's
    rebalance): after the fills at open t, sum |holdings| * open[t] /
    equity[t-1] <= cap, with 20% zero-volume bars, a 5% band and both
    position modes. open[t] = close[t-1], so weights at the fill equal
    weights at close t-1. Holdings are recorded by instrumenting the
    engine's position objects and fills."""
    import engine.backtest as bt
    from config import PositionMode
    from engine.risk import RiskManager
    rng = np.random.default_rng(3)
    n, names = 250, ["A", "B", "C"]
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    prices, sigs = {}, {}
    for k in names:
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
        o = np.r_[c[0], c[:-1]]
        v = np.where(rng.random(n) < 0.2, 0.0, 1e6)
        prices[k] = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                                  "close": c, "volume": v}, index=idx)
        sigs[k] = pd.DataFrame({"signal": np.round(rng.uniform(-1, 1, n), 1)}, index=idx)
    for mode in (PositionMode.PYRAMIDING, PositionMode.ONE_POSITION_ONLY):
        created, fills = [], []

        def make_rec(base, created=created):
            def init(self, *args, _base=base, _created=created, **kwargs):
                _base.__init__(self, *args, **kwargs)
                _created.append(self)
            return type("Rec", (base,), {"__init__": init})

        def spy(pos, target, price, cost, t, _real=bt._apply_fill, fills=fills):
            out = _real(pos, target, price, cost, t)
            fills.append((pos, pos.holdings, t))   # (position, holdings after, fill time)
            return out

        Rec = make_rec(bt._Pos)

        monkeypatch.setattr(bt, "_Pos", Rec)
        monkeypatch.setattr(bt, "_apply_fill", spy)
        cfg = BacktestConfig(cost_model=ZeroCost(), position_mode=mode,
                             risk_manager=RiskManager(max_leverage=1.0, max_position_weight=1.0))
        res = Backtester(cfg).run_multi(prices, sigs)
        monkeypatch.undo()
        owner = {id(p): name for p, name in zip(created[:len(names)], sorted(names))}
        held = {k: 0.0 for k in names}
        at_time = {}
        for pos, h, t in fills:
            if id(pos) in owner:
                held[owner[id(pos)]] = h
                at_time[t] = dict(held)
        eq = res.equity_curve.to_numpy()
        assert at_time, "no fills recorded"
        for t, h in at_time.items():
            j = idx.get_loc(t)
            gross = sum(abs(h[k]) * prices[k]["open"].iloc[j] for k in names) / eq[j - 1]
            assert gross <= 1.0 + 1e-9, (mode, j, gross)



def _record_gross(monkeypatch, prices, sigs, cfg):
    """Run run_multi with the engine's position objects and fills recorded;
    return [(bar, gross, untraded)] after the last fill at each timestamp,
    gross = sum |holdings| * open[bar] / equity[bar-1] (the sizing equity),
    untraded = the same sum over assets with no fill at that open (holdings
    that could not or did not trade, which no order can reduce)."""
    import engine.backtest as bt
    created, fills = [], []

    def init(self, *args, _base=bt._Pos, **kwargs):
        _base.__init__(self, *args, **kwargs)
        created.append(self)

    def spy(pos, target, price, cost, t, _real=bt._apply_fill):
        out = _real(pos, target, price, cost, t)
        fills.append((pos, pos.holdings, t))
        return out

    monkeypatch.setattr(bt, "_Pos", type("Rec", (bt._Pos,), {"__init__": init}))
    monkeypatch.setattr(bt, "_apply_fill", spy)
    res = Backtester(cfg).run_multi(prices, sigs)
    monkeypatch.undo()
    names = sorted(prices)
    owner = {id(p): k for p, k in zip(created[:len(names)], names)}
    held, at, traded = {k: 0.0 for k in names}, {}, {}
    for pos, h, t in fills:
        if id(pos) in owner:
            held[owner[id(pos)]] = h
            at[t] = dict(held)
            traded.setdefault(t, set()).add(owner[id(pos)])
    idx = next(iter(prices.values())).index
    eq = res.equity_curve.to_numpy()
    out = []
    for t, h in at.items():
        j = idx.get_loc(t)
        if j == 0:
            continue
        w = {k: abs(h[k]) * prices[k]["open"].loc[t] / eq[j - 1] for k in names}
        out.append((j, sum(w.values()), sum(v for k, v in w.items() if k not in traded[t])))
    return out


def _frame(o, c, v):
    idx = pd.date_range("2024-01-01", periods=len(c), freq="h", tz="UTC")
    o, c = np.asarray(o, float), np.asarray(c, float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                         "close": c, "volume": np.asarray(v, float)}, index=idx)


def test_volume_capped_reduction_counts_at_reachable_exposure(monkeypatch):
    """A holds 1.0 (100 shares); B's signal turns 1 at bar 2; cap 1. A may
    sell only 100 * 0.1 = 10 shares per bar (volume_limit), so it can reach
    0.9, then 0.8, ...; B may only take the room left. Old: B jumped to 0.5
    while A was still 0.9 -> gross 1.4."""
    from engine.risk import RiskManager
    n = 10
    a = _frame([100] * n, [100] * n, [1e6, 1e6] + [100] * (n - 2))
    b = _frame([100] * n, [100] * n, [1e6] * n)
    sa = pd.DataFrame({"signal": 1.0}, index=a.index)
    sb = pd.DataFrame({"signal": [0, 0] + [1.0] * (n - 2)}, index=a.index)
    cfg = BacktestConfig(cost_model=ZeroCost(), rebalance_band=0.0, volume_limit=0.1,
                         risk_manager=RiskManager(max_leverage=1.0))
    gross = _record_gross(monkeypatch, {"A": a, "B": b}, {"A": sa, "B": sb}, cfg)
    assert max(g for _, g, _ in gross) <= 1.0 + 1e-9


def test_locked_position_is_valued_at_the_fill_open(monkeypatch):
    """B is short 0.5 (50 shares at 100) and cannot trade at open 3 (zero
    volume), where it gaps to 120; A's signal turns 1 at bar 2; cap 1.
    At open 3 B's exposure is 50 * 120 / 10000 = 0.6, so A may take 0.4.
    Old: B valued at close 2 (0.5) -> A 0.5 -> gross 1.1 at the open."""
    from engine.risk import RiskManager
    a = _frame([100] * 6, [100] * 6, [1e6] * 6)
    b = _frame([100, 100, 100, 120, 120, 120], [100, 100, 100, 120, 120, 120],
               [1e6, 1e6, 1e6, 0, 1e6, 1e6])
    sa = pd.DataFrame({"signal": [0, 0, 1, 1, 1, 1.0]}, index=a.index)
    sb = pd.DataFrame({"signal": -0.5}, index=a.index)
    cfg = BacktestConfig(cost_model=ZeroCost(), rebalance_band=0.0,
                         risk_manager=RiskManager(max_leverage=1.0))
    gross = {j: g for j, g, _ in _record_gross(monkeypatch, {"A": a, "B": b},
                                               {"A": sa, "B": sb}, cfg)}
    assert gross[3] <= 1.0 + 1e-9


@pytest.mark.parametrize("seed", range(4))
def test_gross_cap_with_gaps_and_binding_volume_limit(monkeypatch, seed):
    """Property with open gaps (open != previous close) and a binding volume
    limit, both caps, band and zero-volume bars: gross after every open stays
    within the cap, unless the positions that did not trade already exceed it
    on their own (price moves on holdings that cannot trade; the tradable
    assets are then at 0)."""
    from engine.risk import RiskManager
    rng = np.random.default_rng(seed)
    n, names = 200, ["A", "B", "C"]
    prices, sigs = {}, {}
    for k in names:
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
        o = c * (1 + rng.normal(0, 0.02, n))
        v = np.where(rng.random(n) < 0.2, 0.0, rng.uniform(50, 400, n))
        prices[k] = _frame(o, c, v)
        sigs[k] = pd.DataFrame({"signal": np.round(rng.uniform(-1, 1, n), 1)},
                               index=prices[k].index)
    cfg = BacktestConfig(cost_model=ZeroCost(), volume_limit=0.5, max_gross_leverage=1.0,
                         risk_manager=RiskManager(max_leverage=1.0, max_position_weight=1.0))
    gross = _record_gross(monkeypatch, prices, sigs, cfg)
    assert gross
    for j, g, untraded in gross:
        assert g <= max(1.0, untraded) + 1e-9, (j, g, untraded)


# ── Batch B12: volume-limited reduction vs the rebalance band ────────

def _reduce_case():
    """Price 100 throughout, ZeroCost, capital 10,000, default 5 pp band.
    Signal -0.5 at bar 0 -> short 50 shares at open[1] (bar-0 volume 1e6).
    Signal 0 from bar 1 on, with volume 4 and volume_limit 0.5: each fill
    can buy back at most 0.5 * 4 = 2 shares (volume of the signal bar)."""
    n = 6
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    px = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                       "volume": [1e6] + [4.0] * (n - 1)}, index=idx)
    sig = pd.DataFrame({"signal": [-0.5] + [0.0] * (n - 1)}, index=idx)
    return px, sig


@pytest.mark.parametrize("one_pos", [False, True], ids=["pyramiding", "one_position"])
@pytest.mark.parametrize("single_path", ["numba", "python"])
def test_capped_reduction_is_not_stopped_by_the_band(single_path, one_pos, monkeypatch):
    """Hand derivation: the target is 0 (signal 0); fills at opens 2..5 each
    buy the capped 2 shares: holdings -50 -> -48 -> -46 -> -44 -> -42. The
    band compares the position with its TARGET (|-0.5 - 0| = 0.5 > 0.05),
    not with the weight a capped fill can reach (-0.48, 2 pp away). Old
    run_multi compared with the reachable weight and never traded. Same in
    ONE_POSITION_ONLY: signal 0 is not a same-direction signal (old run_multi
    took the side from the reachable weight, -0.48, and skipped).
    `single_path` only switches the single-asset REFERENCE run (run_multi has
    no Numba path)."""
    from engine.costs import ZeroCost
    if single_path == "python":
        monkeypatch.setattr(Backtester, "_can_use_numba", lambda self: False)
    px, sig = _reduce_case()
    from config import PositionMode
    mode = PositionMode.ONE_POSITION_ONLY if one_pos else PositionMode.PYRAMIDING
    cfg = BacktestConfig(initial_capital=10_000.0, cost_model=ZeroCost(), volume_limit=0.5,
                         compute_regimes=False, position_mode=mode)
    single = Backtester(cfg).run(px, sig)
    multi = Backtester(cfg).run_multi({"A": px}, {"A": sig})
    for r in (single, multi):
        assert r.open_positions["shares"].iloc[0] == pytest.approx(42.0)
        assert r.traded_notional == pytest.approx((50 + 4 * 2) * 100.0)
    np.testing.assert_allclose(multi.equity_curve.values, single.equity_curve.values,
                               rtol=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_one_asset_multi_matches_single_under_volume_limits(seed):
    """The B8 reviewer's sweep: random +-1/0.5/0 signals with gaps, volume
    limit 0.5, several cost models, plain / SL-TP + close_on_end /
    max_gross_leverage / ONE_POSITION_ONLY: a one-asset run_multi equals the
    single-asset run (Python path) in costs, turnover, trades and equity."""
    from engine.costs import FlatCost, SpreadCost, SqrtImpactCost
    rng = np.random.default_rng(seed)
    n = 300
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    gap = rng.normal(0, 0.03, n) * (rng.random(n) < 0.2)
    open_ = np.r_[100, close[:-1]] * np.exp(gap)
    hi = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, n))
    lo = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, n))
    df = pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close,
                       "volume": rng.uniform(50, 2000, n)}, index=idx)
    sig = pd.DataFrame({"signal": rng.choice([-1, -0.5, 0, 0.5, 1.0], n)}, index=idx)
    from config import PositionMode
    for model in (FlatCost(10.0), SpreadCost(10.0, commission_bps=2.0),
                  SqrtImpactCost(0.1, adv=5e6, commission_bps=1.0)):
        for extra in ({}, {"stop_loss_pct": 0.02, "take_profit_pct": 0.03,
                           "close_on_end": True},
                      {"max_gross_leverage": 0.7},
                      {"position_mode": PositionMode.ONE_POSITION_ONLY}):
            cfg = BacktestConfig(initial_capital=100_000.0, cost_model=model,
                                 volume_limit=0.5, compute_regimes=False, **extra)
            orig = Backtester._can_use_numba
            Backtester._can_use_numba = lambda self: False
            try:
                s = Backtester(cfg).run(df, sig)
            finally:
                Backtester._can_use_numba = orig
            m = Backtester(cfg).run_multi({"A": df}, {"A": sig})
            assert m.costs_paid == pytest.approx(s.costs_paid, rel=1e-12), (model, extra)
            assert m.traded_notional == pytest.approx(s.traded_notional, rel=1e-12)
            np.testing.assert_allclose(m.equity_curve.values, s.equity_curve.values, rtol=1e-12)
            assert len(m.trades) == len(s.trades)


def test_capped_reduction_inside_the_band_does_not_trade():
    """Regression guard for run_multi's step-3 skip pass only: short 50
    shares (-0.5), signal -0.48 (inside the 5 pp band), cap 1 share: no trade
    on either path. It cannot fail under any change to the fill-step band:
    for capped (partial) names that test is always False by construction.
    The discriminating multi-asset case is test_gross_cap_with_a_capped_reduction."""
    from engine.costs import ZeroCost
    px, sig = _reduce_case()
    px = px.assign(volume=[1e6] + [2.0] * 5)
    sig = sig.assign(signal=[-0.5] + [-0.48] * 5)
    cfg = BacktestConfig(initial_capital=10_000.0, cost_model=ZeroCost(), volume_limit=0.5,
                         compute_regimes=False)
    for r in (Backtester(cfg).run(px, sig), Backtester(cfg).run_multi({"A": px}, {"A": sig})):
        assert r.open_positions["shares"].iloc[0] == pytest.approx(50.0)
        assert r.traded_notional == pytest.approx(50 * 100.0)



def test_gross_cap_with_a_capped_reduction():
    """Two assets, price 100, capital 10,000, ZeroCost, max_gross_leverage
    0.6, volume_limit 0.5. A: short 50 shares (-0.5), then signal 0 with a
    2-share cap -> it can only reach -48 shares (-0.48). B: flat, then
    signal +1 with ample volume. N-07: A counts at its reachable -0.48, so B
    gets 0.6 - 0.48 = 0.12 -> 12 shares; gross after the open = 0.60.
    Old run_multi skipped A's capped fill (band vs the reachable weight):
    A stayed at -50 while B took 12 shares -> gross 0.62 > cap."""
    from engine.costs import ZeroCost
    n = 4
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    a = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                      "volume": [1e6, 4.0, 4.0, 4.0]}, index=idx)
    b = a.assign(volume=1e6)
    sa = pd.DataFrame({"signal": [-0.5, 0.0, 0.0, 0.0]}, index=idx)
    sb = pd.DataFrame({"signal": [0.0, 1.0, 1.0, 1.0]}, index=idx)
    cfg = BacktestConfig(initial_capital=10_000.0, cost_model=ZeroCost(), volume_limit=0.5,
                         max_gross_leverage=0.6, compute_regimes=False)
    fills = []
    import engine.backtest as eb
    real = eb._apply_fill

    def spy(pos, target, price, cost, t):
        fills.append((t, round(pos.holdings, 9), round(target, 9)))
        return real(pos, target, price, cost, t)

    eb._apply_fill = spy
    try:
        Backtester(cfg).run_multi({"A": a, "B": b}, {"A": sa, "B": sb})
    finally:
        eb._apply_fill = real
    at_open2 = [f for f in fills if f[0] == idx[2]]
    assert sorted(t for _, _, t in at_open2) == pytest.approx([-48.0, 12.0])
    gross = sum(abs(t) for _, _, t in at_open2) * 100.0 / 10_000.0
    assert gross <= 0.6 + 1e-12



def test_one_position_capped_entry_completes_after_a_skip():
    """B12 cause (c), deterministic. ONE_POSITION_ONLY, price 100, capital
    10,000, ZeroCost, volume 20 per bar, volume_limit 0.5 -> 10 shares per
    fill. Signals 1, 0.05, 1, 1, 1, 1, 1:
    - open 1: target 100 shares, capped to 10 (capped = +1);
    - open 2: signal 0.05 is same-side -> one-position skip; capped stays +1
      (single path: `continue` before any reset);
    - opens 3..6: same-side but completing the capped entry -> +10 each.
    Holdings 10 + 4 * 10 = 50 shares; traded notional 50 * 100 = 5,000.
    Old run_multi locked the skipped asset at its exposure, hit the zero-delta
    branch, reset capped, and stopped at 10 shares (1,000)."""
    from config import PositionMode
    n = 7
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    px = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                       "volume": 20.0}, index=idx)
    sig = pd.DataFrame({"signal": [1.0, 0.05, 1.0, 1.0, 1.0, 1.0, 1.0]}, index=idx)
    cfg = BacktestConfig(initial_capital=10_000.0, cost_model=ZeroCost(), volume_limit=0.5,
                         position_mode=PositionMode.ONE_POSITION_ONLY, compute_regimes=False)
    for r in (Backtester(cfg).run(px, sig), Backtester(cfg).run_multi({"A": px}, {"A": sig})):
        assert r.open_positions["shares"].iloc[0] == pytest.approx(50.0)
        assert r.traded_notional == pytest.approx(5_000.0)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_large_share_counts_match_single(seed):
    """Condition 2 of the B12 review: at very large share counts (capital
    1e9, prices ~1e-4 -> ~1e13 shares) a band-locked asset's target,
    round-tripped as h * open / equity * equity / open, leaves a float
    residual above the 1e-10 share tolerance; with a matching capped state
    the fill step traded a phantom micro-fill that the single path's band
    skip never makes (one extra trade row, equity unaffected). One-asset
    run_multi must equal the single path, trade count included."""
    rng = np.random.default_rng(seed)
    n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    c = 1e-4 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = np.r_[c[0], c[:-1]]
    px = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01,
                       "low": np.minimum(o, c) * 0.99, "close": c,
                       "volume": rng.uniform(1e12, 1e13, n)}, index=idx)
    sig = pd.DataFrame({"signal": rng.choice([-1.0, -0.6, 0.0, 0.6, 1.0], n)}, index=idx)
    cfg = BacktestConfig(initial_capital=1e9, cost_model=FlatCost(bps=5.0), volume_limit=0.5,
                         compute_regimes=False)
    orig = Backtester._can_use_numba
    Backtester._can_use_numba = lambda self: False
    try:
        s = Backtester(cfg).run(px, sig)
    finally:
        Backtester._can_use_numba = orig
    m = Backtester(cfg).run_multi({"A": px}, {"A": sig})
    assert len(m.trades) == len(s.trades)
    np.testing.assert_allclose(m.equity_curve.values, s.equity_curve.values, rtol=1e-12)
