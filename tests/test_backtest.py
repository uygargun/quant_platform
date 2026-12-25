"""Tests for Backtester — synthetic signals on known price data."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Backtester, Result


def _make_price_df(prices: list[float]) -> pd.DataFrame:
    """Build minimal OHLCV from a list of close prices."""
    n = len(prices)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = np.array(prices, dtype=float)
    return pd.DataFrame(
        {
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": np.ones(n) * 1000,
        },
        index=idx,
    )


def _make_signals(index, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"signal": values}, index=index)


# --- core mechanics ---

def test_buy_and_hold_profit():
    """All-long on a rising market should be profitable."""
    prices = [100, 102, 104, 106, 108, 110]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [1.0] * len(prices))

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    assert result.metrics["total_return"] > 0
    assert result.equity_curve.iloc[-1] > 10_000


def test_short_on_falling_market():
    """All-short on a falling market should be profitable."""
    prices = [110, 108, 106, 104, 102, 100]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [-1.0] * len(prices))

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    assert result.metrics["total_return"] > 0


def test_flat_signal_no_pnl():
    """All-flat should keep equity at initial capital."""
    prices = [100, 105, 95, 110, 90]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [0.0] * len(prices))

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    np.testing.assert_allclose(result.equity_curve.values, 10_000, atol=1e-6)


def test_look_ahead_prevention():
    """Signal at bar N fills at bar N+1's OPEN — not bar N's close."""
    # Distinct open/close prices to verify fill uses next-bar open
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    df = pd.DataFrame({
        "open":   [95.0,  102.0, 108.0],
        "high":   [101.0, 111.0, 113.0],
        "low":    [94.0,  101.0, 107.0],
        "close":  [100.0, 110.0, 112.0],
        "volume": [1000,  1000,  1000],
    }, index=idx)
    signals = _make_signals(df.index, [1.0, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    # Signal at bar 0 → fill at bar 1 open (102)
    # Signal at bar 1 → exit at bar 2 open (108)
    # shares = 10000 / 102, final = shares * 108 = 10000 * 108/102
    expected = 10_000 * (108.0 / 102.0)

    # Bar 0 equity is still 10000 (position hasn't entered yet)
    assert result.equity_curve.iloc[0] == pytest.approx(10_000, rel=1e-10)
    # Final equity reflects open-to-open fill, NOT close-to-close
    assert result.equity_curve.iloc[-1] == pytest.approx(expected, rel=1e-6)
    # NOT 11000 (which would be close[1]/close[0] = 110/100 with look-ahead)
    assert abs(result.equity_curve.iloc[-1] - 11_000) > 100


# --- costs ---

def test_commission_reduces_return():
    prices = [100, 102, 104, 106, 108, 110]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [1.0] * len(prices))

    no_cost = Backtester(BacktestConfig(commission_bps=0, slippage_bps=0)).run(df, signals)
    with_cost = Backtester(BacktestConfig(commission_bps=10, slippage_bps=0)).run(df, signals)

    assert with_cost.equity_curve.iloc[-1] < no_cost.equity_curve.iloc[-1]


# --- trade extraction ---

def test_trade_log_structure():
    prices = [100, 105, 110, 105, 100]
    df = _make_price_df(prices)
    # long then short
    signals = _make_signals(df.index, [1.0, 1.0, -1.0, -1.0, 0.0])

    result = Backtester(BacktestConfig(commission_bps=0, slippage_bps=0)).run(df, signals)

    assert len(result.trades) > 0
    expected_cols = {
        "entry_time", "exit_time", "side", "avg_entry",
        "exit_price", "pnl", "gross_pnl", "cost",
    }
    assert expected_cols.issubset(set(result.trades.columns))


def test_trade_pnl_includes_costs():
    """Trade PnL should be net of costs, with gross_pnl and cost columns."""
    prices = [100, 110, 100]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [1.0, 0.0, 0.0])

    cfg = BacktestConfig(commission_bps=50, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    if len(result.trades) > 0:
        trade = result.trades.iloc[0]
        assert trade["cost"] > 0
        assert trade["pnl"] < trade["gross_pnl"]
        assert abs(trade["pnl"] - (trade["gross_pnl"] - trade["cost"])) < 1e-10


def test_no_trades_when_flat():
    prices = [100, 100, 100]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [0.0, 0.0, 0.0])

    result = Backtester(BacktestConfig(commission_bps=0, slippage_bps=0)).run(df, signals)
    assert len(result.trades) == 0


# --- result structure ---

def test_result_dataclass():
    prices = [100, 105, 110]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [1.0, 1.0, 0.0])

    result = Backtester().run(df, signals)

    assert isinstance(result, Result)
    assert isinstance(result.equity_curve, pd.Series)
    assert isinstance(result.trades, pd.DataFrame)
    assert isinstance(result.metrics, dict)
    expected_keys = {
        "total_return", "cagr", "sharpe", "sortino",
        "max_drawdown", "volatility", "win_rate",
        "profit_factor", "avg_trade", "total_trades",
        "alpha", "beta", "information_ratio", "tracking_error",
        "turnover",  # B-02 (user decision 2026-12-19)
    }
    assert expected_keys == set(result.metrics.keys())


# --- input validation ---

def test_run_rejects_missing_signal_column():
    prices = [100, 105, 110]
    df = _make_price_df(prices)
    bad_signals = pd.DataFrame({"wrong": [0.0] * 3}, index=df.index)
    with pytest.raises(ValueError, match="signal"):
        Backtester().run(df, bad_signals)


def test_run_rejects_misaligned_index():
    prices = [100, 105, 110]
    df = _make_price_df(prices)
    bad_idx = pd.date_range("2099-01-01", periods=3, freq="h", tz="UTC")
    bad_signals = pd.DataFrame({"signal": [0.0] * 3}, index=bad_idx)
    with pytest.raises(ValueError, match="align"):
        Backtester().run(df, bad_signals)


def test_result_summary_format():
    prices = [100, 105, 110, 108, 112]
    df = _make_price_df(prices)
    signals = _make_signals(df.index, [1.0, 1.0, -1.0, -1.0, 0.0])

    result = Backtester(BacktestConfig(commission_bps=0, slippage_bps=0)).run(df, signals)
    summary = result.summary()

    assert "Backtest Results" in summary
    assert "Total Return" in summary
    assert "Sharpe" in summary
    assert "Max Drawdown" in summary
    assert "Win Rate" in summary


# --- correctness: hand-calculated scenarios ---

def _make_ohlcv(opens, closes):
    """Build OHLCV with distinct open/close prices."""
    n = len(opens)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    o = np.array(opens, dtype=float)
    c = np.array(closes, dtype=float)
    h = np.maximum(o, c) + 1.0
    l = np.minimum(o, c) - 1.0
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": np.ones(n) * 1000},
        index=idx,
    )


def test_correctness_long_next_open_fills():
    """
    Hand-calculated long trade with next-open execution, zero costs.

    Bar 0: open=100, close=100, signal=1.0 → buy at bar 1 open (100)
    Bar 1: open=100, close=110, signal=1.0 → rebalance: already 100 shares, no trade
    Bar 2: open=110, close=120, signal=0.0 → sell at bar 3 open (115)
    Bar 3: open=115, close=118, signal=0.0 → flat
    Bar 4: open=118, close=120            → flat

    Entry at 100, exit at 115.  Equity = 10000 * 115/100 = 11500.
    """
    df = _make_ohlcv(
        opens= [100, 100, 110, 115, 118],
        closes=[100, 110, 120, 118, 120],
    )
    signals = _make_signals(df.index, [1.0, 1.0, 0.0, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    # Bar 0: flat, equity = 10000
    assert result.equity_curve.iloc[0] == pytest.approx(10_000)
    # Bar 1: holding 100 shares @ close=110, cash=0, equity = 11000
    assert result.equity_curve.iloc[1] == pytest.approx(11_000)
    # Bar 2: holding 100 shares @ close=120, cash=0, equity = 12000
    assert result.equity_curve.iloc[2] == pytest.approx(12_000)
    # Bar 3: sold at open=115, cash=11500, equity = 11500
    assert result.equity_curve.iloc[3] == pytest.approx(11_500)
    # Bar 4: flat, equity = 11500
    assert result.equity_curve.iloc[4] == pytest.approx(11_500)

    assert result.metrics["total_return"] == pytest.approx(0.15, rel=1e-6)


def test_correctness_short_with_costs():
    """
    Hand-calculated short trade with costs.

    Capital=10000, cost_rate = 15 bps (commission=10, slippage=5).
    Bar 0: open=100, close=100, signal=-1.0 → short at bar 1 open (100)
    Bar 1: open=100, close=90,  signal=0.0  → cover at bar 2 open (92)
    Bar 2: open=92,  close=95               → flat

    Entry: short 100 shares @ 100. cost = 100*100*0.0015 = 15.
      cash = 10000 + 100*100 - 15 = 19985, holdings = -100
    Bar 1 equity: 19985 + (-100)*90 = 10985
    Exit: cover 100 shares @ 92. notional = 100*92 = 9200, cost = 9200*0.0015 = 13.8.
      cash = 19985 - 100*92 - 13.8 = 10771.2
    Bar 2 equity: 10771.2

    Gross dollar PnL = (100-92)*100 = 800. Total cost = 15+13.8 = 28.8. Net = 771.2.
    """
    df = _make_ohlcv(
        opens= [100, 100, 92],
        closes=[100,  90, 95],
    )
    signals = _make_signals(df.index, [-1.0, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=10, slippage_bps=5)
    result = Backtester(cfg).run(df, signals)

    assert result.equity_curve.iloc[0] == pytest.approx(10_000)
    assert result.equity_curve.iloc[1] == pytest.approx(10_985)
    assert result.equity_curve.iloc[2] == pytest.approx(10_771.2)

    # Verify trade record (dollar-denominated PnL)
    assert len(result.trades) == 1
    trade = result.trades.iloc[0]
    assert trade["side"] == "short"
    assert trade["avg_entry"] == pytest.approx(100.0)
    assert trade["exit_price"] == pytest.approx(92.0)
    assert trade["shares"] == pytest.approx(100.0)
    assert trade["gross_pnl"] == pytest.approx(800.0)
    assert trade["cost"] == pytest.approx(28.8)
    assert trade["pnl"] == pytest.approx(771.2)


def test_correctness_partial_weight():
    """
    Continuous signal with 0.5 weight — only half of equity invested.

    Capital=10000, zero costs.
    Bar 0: open=100, close=100, signal=0.5 → buy at bar 1 open (100)
    Bar 1: open=100, close=120, signal=0.0 → sell at bar 2 open (120)
    Bar 2: open=120, close=120             → flat

    Entry: shares = 10000*0.5/100 = 50. cash = 10000 - 50*100 = 5000.
    Bar 1: equity = 5000 + 50*120 = 11000.
    Exit: sell 50 @ 120. cash = 5000 + 50*120 = 11000.
    Bar 2: equity = 11000.

    Return is 10% (half of the 20% price move), not 20%.
    """
    df = _make_ohlcv(
        opens= [100, 100, 120],
        closes=[100, 120, 120],
    )
    signals = _make_signals(df.index, [0.5, 0.0, 0.0])

    cfg = BacktestConfig(initial_capital=10_000, commission_bps=0, slippage_bps=0)
    result = Backtester(cfg).run(df, signals)

    assert result.equity_curve.iloc[0] == pytest.approx(10_000)
    assert result.equity_curve.iloc[1] == pytest.approx(11_000)
    assert result.equity_curve.iloc[2] == pytest.approx(11_000)
    assert result.metrics["total_return"] == pytest.approx(0.10, rel=1e-6)


# ── D-04: non-finite prices must fail in every engine path ───────────

def _nan_open_case(col="open", value=np.nan):
    idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    c = np.array([100.0, 101, 102, 103, 104, 105])
    px = pd.DataFrame({"open": c, "high": c + 1, "low": c - 1, "close": c,
                       "volume": 1e3}, index=idx)
    px.loc[idx[3], col] = value
    return px, pd.DataFrame({"signal": 1.0}, index=idx)


@pytest.mark.parametrize("col, value", [("open", np.nan), ("close", np.nan),
                                        ("high", np.inf)])
@pytest.mark.parametrize("cfg", [BacktestConfig(), BacktestConfig(close_on_end=True)],
                         ids=["numba-eligible", "python"])
def test_nan_price_raises_single_asset(cfg, col, value):
    """D-04. A NaN open slipped past `fill_price <= 0` (NaN compares False) and
    made the equity NaN from that bar on (3 NaN bars of 6 here); a NaN close
    did the same through mark-to-market; an inf high passed unnoticed."""
    if cfg.close_on_end is False:
        assert Backtester(cfg)._can_use_numba()  # really the Numba path
    px, sig = _nan_open_case(col, value)
    with pytest.raises(ValueError, match="non-finite"):
        Backtester(cfg).run(px, sig)


def test_nan_price_raises_multi_asset():
    px, sig = _nan_open_case()
    with pytest.raises(ValueError, match="non-finite"):
        Backtester(BacktestConfig()).run_multi(
            {"A": px, "B": px.fillna(100.0)}, {"A": sig, "B": sig})


# ── F-01: per-run model state (shared cost model / risk manager) ─────

class TestPerRunModelState:
    """F-01. A backtest result is a function of (config values, prices,
    signals) only. ``cost_model.prepare()`` and ``risk_manager.prepare()``
    store per-dataset arrays (rolling-vol scalars), so they must act on
    per-run state: a config shared between runs (optimizer threads,
    walk-forward folds, permutation loops) may not let one run's prepared
    state reach another run, and may not be left holding a dataset's arrays.

    Expected values: each run on a shared config must equal, exactly, the
    same run on a freshly built config (no other run in between). Before the
    fix, a run on dataset B between A's prepare() and A's bar loop replaced
    the shared vol scalars, so A was costed and sized with B's volatility.
    """

    N = 40

    def _frame(self, vol, seed, start):
        c = 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0, vol, self.N))
        idx = pd.date_range(start, periods=self.N, freq="D", tz="UTC")
        return pd.DataFrame({"open": c, "high": c * 1.001, "low": c * 0.999,
                             "close": c, "volume": 1e6}, index=idx)

    def _signals(self, df):
        pattern = np.resize([1.0, 1.0, 0.5, -1.0, 0.0], len(df))
        return pd.DataFrame({"signal": pattern}, index=df.index)

    def _cfg(self, **kw):
        from engine.costs import VolSlippageCost
        from engine.risk import RiskManager
        return BacktestConfig(
            initial_capital=10_000,
            cost_model=VolSlippageCost(base_slippage_bps=10.0, commission_bps=0.0,
                                       lookback=5, ref_vol=0.001),
            risk_manager=RiskManager(vol_target=0.10, vol_lookback=5,
                                     max_leverage=10.0, max_position_weight=5.0,
                                     vol_balance=True),
            **kw,
        )

    def _data(self):
        # Same length, very different volatility: B's scalars are wrong for A.
        a = self._frame(0.002, seed=1, start="2024-01-01")
        b = self._frame(0.04, seed=2, start="2025-01-01")
        return a, self._signals(a), b, self._signals(b)

    @pytest.mark.parametrize("path", ["numba", "python"])
    def test_interleaved_run_on_shared_config(self, monkeypatch, path):
        a, sa, b, sb = self._data()
        kw = {} if path == "numba" else {"close_on_end": True}
        ref_a = Backtester(self._cfg(**kw)).run(a, sa)
        ref_b = Backtester(self._cfg(**kw)).run(b, sb)
        # The two datasets give different prepared state, so a leak is visible.
        assert ref_a.trades["cost"].sum() != pytest.approx(ref_b.trades["cost"].sum())

        shared = self._cfg(**kw)
        method = "_run_numba" if path == "numba" else "_run_python"
        original = getattr(Backtester, method)
        nested = {}

        def interleave(self_, *args, **kwargs):
            # Simulate another thread: a full run on B with the same config
            # after A has prepared its models, before A's bar loop.
            if args[-1][0] == a.index[0] and not nested:
                nested["b"] = Backtester(shared).run(b, sb)
            return original(self_, *args, **kwargs)

        monkeypatch.setattr(Backtester, method, interleave)
        got_a = Backtester(shared).run(a, sa)

        assert "b" in nested
        np.testing.assert_array_equal(got_a.equity_curve.values, ref_a.equity_curve.values)
        np.testing.assert_array_equal(got_a.trades["cost"].values, ref_a.trades["cost"].values)
        np.testing.assert_array_equal(nested["b"].equity_curve.values,
                                      ref_b.equity_curve.values)

    def test_interleaved_run_multi_on_shared_config(self, monkeypatch):
        from engine.risk import RiskManager
        a, sa, b, sb = self._data()
        a2 = self._frame(0.004, seed=3, start="2024-01-01")
        b2 = self._frame(0.08, seed=4, start="2025-01-01")
        pa, ga = {"x": a, "y": a2}, {"x": sa, "y": self._signals(a2)}
        pb, gb = {"x": b, "y": b2}, {"x": sb, "y": self._signals(b2)}
        ref_a = Backtester(self._cfg()).run_multi(pa, ga)
        ref_b = Backtester(self._cfg()).run_multi(pb, gb)

        shared = self._cfg()
        original = RiskManager.adjust_multi
        nested = {}

        def interleave(self_, *args, **kwargs):
            if not nested:
                nested["b"] = None  # guard against recursion
                nested["b"] = Backtester(shared).run_multi(pb, gb)
            return original(self_, *args, **kwargs)

        monkeypatch.setattr(RiskManager, "adjust_multi", interleave)
        got_a = Backtester(shared).run_multi(pa, ga)

        np.testing.assert_array_equal(got_a.equity_curve.values, ref_a.equity_curve.values)
        np.testing.assert_array_equal(nested["b"].equity_curve.values,
                                      ref_b.equity_curve.values)

    def test_concurrent_threads_on_shared_config(self, monkeypatch):
        """Smoke test only: before the fix it failed only when the
        interpreter happened to switch threads between prepare() and the bar
        loop (1-8 of 120 runs). The interleave tests above are the
        deterministic regression anchor."""
        from concurrent.futures import ThreadPoolExecutor
        # Python path (longer bar loop, more thread switches). Since B11
        # close_on_end alone no longer selects it, so it is forced here.
        monkeypatch.setattr(Backtester, "_can_use_numba", lambda self: False)
        a, sa, b, sb = self._data()
        kw = {"close_on_end": True}
        ref = {"a": Backtester(self._cfg(**kw)).run(a, sa).equity_curve.values,
               "b": Backtester(self._cfg(**kw)).run(b, sb).equity_curve.values}
        shared = self._cfg(**kw)
        jobs = [("a", a, sa), ("b", b, sb)] * 60
        with ThreadPoolExecutor(max_workers=4) as pool:
            out = list(pool.map(
                lambda j: (j[0], Backtester(shared).run(j[1], j[2]).equity_curve.values),
                jobs))
        wrong = sum(not np.array_equal(eq, ref[k]) for k, eq in out)
        assert wrong == 0

    @pytest.mark.parametrize("kw", [{}, {"close_on_end": True}], ids=["numba", "python"])
    def test_caller_models_not_mutated(self, kw):
        a, sa, _, _ = self._data()
        cfg = self._cfg(**kw)
        Backtester(cfg).run(a, sa)
        Backtester(cfg).run_multi({"x": a, "y": a}, {"x": sa, "y": sa})
        assert cfg.cost_model._vol_scalar is None
        assert cfg.risk_manager._vol_scalars is None
        assert cfg.risk_manager._vol_scalars_multi is None
        assert cfg.risk_manager._vol_balance_scalars is None

    def test_custom_model_state_stays_on_the_run_copy(self):
        """Contract: compute() is called on a per-run copy, so a model that
        records its fills leaves the caller's instance untouched."""
        from engine.costs import FlatCost

        class Recording(FlatCost):
            def __init__(self, bps):
                super().__init__(bps)
                self.fills = []

            def compute(self, notional, price, volume, bar_idx=None):
                self.fills.append(bar_idx)
                return super().compute(notional, price, volume, bar_idx)

        a, sa, _, _ = self._data()
        cost = Recording(5.0)
        result = Backtester(BacktestConfig(initial_capital=10_000, cost_model=cost,
                                           close_on_end=True)).run(a, sa)
        assert result.trades["cost"].sum() > 0
        assert cost.fills == []

    def test_non_copyable_model_raises_clear_error(self):
        import threading

        from engine.costs import FlatCost

        class Locked(FlatCost):
            def __init__(self):
                super().__init__(5.0)
                self.lock = threading.Lock()

        a, sa, _, _ = self._data()
        with pytest.raises(TypeError, match="deep-copyable"):
            Backtester(BacktestConfig(cost_model=Locked())).run(a, sa)


# ── Batch B4a: B-07, N-02, N-05, N-06, N-08 ──────────────────────────

def _bars(opens, closes, volume=1e6):
    o, c = np.asarray(opens, float), np.asarray(closes, float)
    idx = pd.date_range("2024-01-01", periods=len(o), freq="D", tz="UTC")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                         "close": c, "volume": volume}, index=idx)


PATHS = pytest.mark.parametrize("kw", [{}, {"close_on_end": True}], ids=["numba", "python"])


class TestBenchmark:
    """B-07 (user decision 2026-12-20). Definition: the benchmark is buy and
    hold simulated by the same engine: signal 1 on every bar (first fill at
    open[1]), the strategy's cost model, volume limit, financing and
    close_on_end; no risk manager, stops or rebalancing after entry."""

    @PATHS
    def test_audit_example(self, kw):
        """Opens 100, 100, 110; closes 100, 110, 121; FlatCost 10 bps.
        Fill at open[1] = 100: 100 shares, cost 10000 * 10 bps = 10.
        Equity: 10000, 100*110 - 10 = 10990, 100*121 - 10 = 12090 (before the
        close_on_end exit). Old benchmark: close/close[0] -> 10000, 11000, 12100."""
        df = _bars([100, 100, 110], [100, 110, 121])
        from engine.costs import FlatCost
        r = Backtester(BacktestConfig(cost_model=FlatCost(bps=10), **kw)).run(
            df, pd.DataFrame({"signal": 1.0}, index=df.index))
        expected = [10_000, 10_990, 12_090]
        if kw:
            expected[-1] -= 100 * 121 * 10 / 10_000   # exit cost at the last close
        np.testing.assert_allclose(r.benchmark_equity.values, expected, rtol=1e-12)
        np.testing.assert_allclose(r.equity_curve.values, r.benchmark_equity.values, rtol=1e-12)
        assert r.metrics["beta"] == pytest.approx(1.0) and r.metrics["alpha"] == pytest.approx(0.0)

    def test_benchmark_ignores_strategy_specific_settings(self):
        """Stops, risk manager and band are the strategy's, not the benchmark's:
        it equals a plain signal-1 run with an infinite band."""
        from engine.costs import FlatCost
        from engine.risk import RiskManager
        rng = np.random.default_rng(2)
        c = 100 * np.cumprod(1 + rng.normal(0, 0.02, 200))
        df = _bars(np.r_[100, c[:-1]], c)
        sig = pd.DataFrame({"signal": np.resize([1.0, -0.5, 0.0], 200)}, index=df.index)
        cfg = BacktestConfig(cost_model=FlatCost(bps=5), stop_loss_pct=0.02,
                             risk_manager=RiskManager(vol_target=0.1))
        r = Backtester(cfg).run(df, sig)
        plain_cfg = BacktestConfig(cost_model=FlatCost(bps=5), rebalance_band=float("inf"))
        plain = Backtester(plain_cfg).run(df, pd.DataFrame({"signal": 1.0}, index=df.index))
        np.testing.assert_allclose(r.benchmark_equity.values, plain.equity_curve.values,
                                   rtol=1e-12)

    def test_zero_first_close_is_finite(self):
        """N-02: close[0] = 0 made close/close[0] infinite (NaN at bar 0) and
        the benchmark metrics meaningless. The engine benchmark only needs a
        positive fill price at open[1]."""
        df = _bars([1, 100, 110], [0.0, 110, 121])
        from engine.costs import ZeroCost
        r = Backtester(BacktestConfig(cost_model=ZeroCost())).run(
            df, pd.DataFrame({"signal": 1.0}, index=df.index))
        np.testing.assert_allclose(r.benchmark_equity.values, [10_000, 11_000, 12_100], rtol=1e-12)
        assert all(np.isfinite(r.metrics[k]) for k in ("alpha", "beta", "information_ratio",
                                                       "tracking_error"))


class TestConfigValidation:

    @pytest.mark.parametrize("key", ["stop_loss_pct", "take_profit_pct"])
    @pytest.mark.parametrize("bad", [0.0, -0.02, float("nan")])
    def test_non_positive_stop_rejected(self, key, bad):
        """N-05: a stop or target <= 0 (or NaN) is meaningless; only
        config_builder rejected it before."""
        with pytest.raises(ValueError, match=key):
            BacktestConfig(**{key: bad})

    def test_replace_commission_pct_does_not_silently_keep_old_rate(self):
        """N-06: replace(cfg, commission_pct=0.5) used to keep 0.05% (the
        back-filled bps won) and the old 7 bps cost model. Conflicting pct and
        bps now raise; passing commission_bps=None applies the new rate, and
        a cost model built from the rates follows them: 50 + 2 = 52 bps."""
        import dataclasses
        cfg = BacktestConfig()
        with pytest.raises(ValueError, match="commission_pct"):
            dataclasses.replace(cfg, commission_pct=0.5)
        c2 = dataclasses.replace(cfg, commission_pct=0.5, commission_bps=None)
        assert c2.commission_bps == pytest.approx(50.0)
        assert c2.cost_model.bps == pytest.approx(52.0)

    def test_explicit_cost_model_is_kept(self):
        import dataclasses

        from engine.costs import FlatCost
        cfg = BacktestConfig(cost_model=FlatCost(bps=3))
        c2 = dataclasses.replace(cfg, commission_pct=0.5, commission_bps=None)
        assert c2.cost_model.bps == 3

    def test_replace_with_an_explicit_model_keeps_it(self):
        """A model passed to replace() is the caller's choice and must not be
        rebuilt from the rates (cost_sensitivity relies on this)."""
        import dataclasses

        from engine.costs import FlatCost
        c2 = dataclasses.replace(BacktestConfig(), cost_model=FlatCost(bps=2000))
        assert c2.cost_model.bps == 2000
        c3 = dataclasses.replace(c2, commission_pct=0.5, commission_bps=None)
        assert c3.cost_model.bps == 2000

    def test_service_built_flat_config_follows_replace(self):
        import dataclasses

        from services.config_builder import build_config
        cfg = build_config(10_000, 0.05, 0.02)
        assert cfg.cost_model.bps == pytest.approx(7.0)
        c2 = dataclasses.replace(cfg, commission_pct=0.1, commission_bps=None)
        assert c2.cost_model.bps == pytest.approx(12.0)


class TestCappedResidual:
    """N-08. Definition: a fill cut by volume_limit leaves an unfinished
    order; the rebalance band (which suppresses small drifts) must not stop it
    from completing. Target 100 shares; bar 0 volume 97, limit 1.0 -> 97
    shares at open[1]; the 3-share residual (3% < band 5%) fills at open[2]."""

    @PATHS
    def test_residual_completes(self, kw):
        from engine.costs import ZeroCost
        df = _bars([100] * 6, [100] * 6, volume=[97, 1e6, 1e6, 1e6, 1e6, 1e6])
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), volume_limit=1.0, **kw)).run(
            df, pd.DataFrame({"signal": 1.0}, index=df.index))
        held = (r.trades["shares"].max() if kw else r.open_positions.iloc[0]["shares"])
        assert held == pytest.approx(100.0)

    def test_turnover_in_summary(self):
        from engine.metrics import format_metric_lines
        assert any("Turnover" in line for line in format_metric_lines({"turnover": 1.5}))


class TestB4aReviewConditions:

    @PATHS
    def test_benchmark_timing_with_a_gap(self, kw):
        """open[1] = 105 != close[0] = 100 pins the timing: shares =
        10000/105; ZeroCost equity = 10000, 10000/105*110, 10000/105*121.
        Old close/close[0]: 10000, 11000, 12100."""
        from engine.costs import ZeroCost
        df = _bars([100, 105, 115], [100, 110, 121])
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), **kw)).run(
            df, pd.DataFrame({"signal": 0.0}, index=df.index))
        np.testing.assert_allclose(r.benchmark_equity.values,
                                   [10_000, 10_000 / 105 * 110, 10_000 / 105 * 121], rtol=1e-12)

    def test_benchmark_ignores_the_gross_leverage_cap(self):
        """The benchmark is fully invested whatever max_gross_leverage the
        strategy uses (it is a strategy risk setting, like the risk manager)."""
        from engine.costs import ZeroCost
        df = _bars([100, 105, 115], [100, 110, 121])
        sig = pd.DataFrame({"signal": 0.0}, index=df.index)
        a = Backtester(BacktestConfig(cost_model=ZeroCost(), max_gross_leverage=0.5)).run(df, sig)
        b = Backtester(BacktestConfig(cost_model=ZeroCost())).run(df, sig)
        np.testing.assert_array_equal(a.benchmark_equity.values, b.benchmark_equity.values)

    def test_rate_link_survives_the_per_run_copy(self):
        """N-06: the engine's private per-run config (deep-copied models)
        still follows rate changes when its model was built from the rates."""
        import dataclasses
        run_cfg = Backtester(BacktestConfig())._for_this_run().cfg
        c2 = dataclasses.replace(run_cfg, commission_pct=0.5, commission_bps=None)
        assert c2.cost_model.bps == pytest.approx(52.0)

    @PATHS
    def test_capped_completion_is_same_direction_only(self, kw):
        """volume 196 * limit 0.5 = 98 shares at open[1] (target 100). The
        signal then drops to 0.97 (target 97): a 1-share SELL inside the 5%
        band is a new small rebalance, not the rest of the capped buy, so the
        band applies and the position stays 98."""
        from engine.costs import ZeroCost
        df = _bars([100] * 6, [100] * 6, volume=[196, 1e6, 1e6, 1e6, 1e6, 1e6])
        sig = pd.DataFrame({"signal": [1.0] + [0.97] * 5}, index=df.index)
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), volume_limit=0.5, **kw)).run(df, sig)
        held = r.trades["shares"].max() if kw else r.open_positions.iloc[0]["shares"]
        assert held == pytest.approx(98.0)

    def test_capped_entry_completes_under_one_position_only(self):
        """ONE_POSITION_ONLY ignores new same-direction signals, but a capped
        entry is the original order: 97 of 100 shares, then the rest."""
        from config import PositionMode
        from engine.costs import ZeroCost
        df = _bars([100] * 6, [100] * 6, volume=[97, 1e6, 1e6, 1e6, 1e6, 1e6])
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), volume_limit=1.0,
                                      position_mode=PositionMode.ONE_POSITION_ONLY)).run(
            df, pd.DataFrame({"signal": 1.0}, index=df.index))
        assert r.open_positions.iloc[0]["shares"] == pytest.approx(100.0)


# ── Batch B8 / C-07: costs paid and the effective cost ────────────────

def _two_fill_frame():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    px = pd.DataFrame({"open": [100.0, 100.0, 110.0, 110.0], "high": 111.0, "low": 99.0,
                       "close": [100.0, 100.0, 110.0, 110.0], "volume": 1e6}, index=idx)
    sig = pd.DataFrame({"signal": [1.0, 1.0, 0.0, 0.0]}, index=idx)
    return px, sig


@pytest.mark.parametrize("cost_model,bps", [("flat", 10.0), ("spread", 7.0)])
def test_costs_paid_and_effective_cost_all_paths(cost_model, bps):
    """Buy at open[1] = 100 with all equity, sell at open[3] = 110.
    Flat 10 bps: costs = 10 bps of each fill's notional, so effective =
    costs / traded notional = 10 bps exactly. Spread 10 bps + commission
    2 bps: half-spread 5 + 2 = 7 bps. Same on the Python, Numba and
    multi-asset paths."""
    from engine.costs import FlatCost, SpreadCost
    px, sig = _two_fill_frame()
    model = FlatCost(bps=10.0) if cost_model == "flat" else SpreadCost(10.0, commission_bps=2.0)
    cfg = BacktestConfig(cost_model=model, compute_regimes=False)
    bt = Backtester(cfg)
    results = {"numba_or_default": bt.run(px, sig)}
    import engine.backtest as eb
    orig = eb.Backtester._can_use_numba
    eb.Backtester._can_use_numba = lambda self: False
    try:
        results["python"] = Backtester(cfg).run(px, sig)
    finally:
        eb.Backtester._can_use_numba = orig
    results["multi"] = Backtester(cfg).run_multi({"A": px}, {"A": sig})
    for name, r in results.items():
        assert r.traded_notional > 0, name
        assert r.effective_cost_bps == pytest.approx(bps, rel=1e-9), name
        assert r.costs_paid == pytest.approx(r.traded_notional * bps / 1e4, rel=1e-9), name
        assert r.costs_paid == pytest.approx(results["python"].costs_paid, rel=1e-9), name


def test_effective_cost_nan_without_fills():
    px, sig = _two_fill_frame()
    r = Backtester(BacktestConfig(compute_regimes=False)).run(px, sig * 0.0)
    assert r.costs_paid == 0.0 and np.isnan(r.effective_cost_bps)


@pytest.mark.parametrize("variant", ["stops_gaps", "close_on_end", "volume_limit", "sqrt_impact"])
def test_costs_paid_identities_with_execution_features(variant):
    """C-07 costs_paid under stops/TP with gaps, close_on_end, volume-limited
    fills and sqrt impact, on the Python and multi-asset paths (and Numba
    where eligible). With everything closed at the end:
    costs_paid = sum of trade costs, and
    final equity - capital = sum(gross_pnl) - costs_paid - financing."""
    from engine.costs import FlatCost, SqrtImpactCost
    rng = np.random.default_rng(11)
    n = 160
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    c = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.01, n))     # gaps
    px = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01,
                       "low": np.minimum(o, c) * 0.99, "close": c,
                       "volume": rng.uniform(50, 500, n)}, index=idx)
    sig = pd.DataFrame({"signal": np.where((np.arange(n) // 7) % 2 == 0, 1.0, -0.5)}, index=idx)
    kw = dict(cost_model=FlatCost(bps=8.0), compute_regimes=False, close_on_end=True)
    if variant == "stops_gaps":
        kw.update(stop_loss_pct=0.02, take_profit_pct=0.04)
    elif variant == "volume_limit":
        kw.update(volume_limit=0.5)
    elif variant == "sqrt_impact":
        kw.update(cost_model=SqrtImpactCost(sigma=0.05, commission_bps=2.0))
    cfg = BacktestConfig(**kw)
    import engine.backtest as eb
    out = {"default": Backtester(cfg).run(px, sig),
           "multi": Backtester(cfg).run_multi({"A": px}, {"A": sig})}
    orig = eb.Backtester._can_use_numba
    eb.Backtester._can_use_numba = lambda self: False
    try:
        out["python"] = Backtester(cfg).run(px, sig)
    finally:
        eb.Backtester._can_use_numba = orig
    for name, r in out.items():
        assert r.costs_paid > 0, name
        assert r.costs_paid == pytest.approx(r.trades["cost"].sum(), rel=1e-9), name
        pnl = r.equity_curve.iloc[-1] - 10_000.0
        assert pnl == pytest.approx(r.trades["gross_pnl"].sum() - r.costs_paid - r.financing_paid,
                                    abs=1e-6), name
    assert out["default"].costs_paid == pytest.approx(out["python"].costs_paid, rel=1e-9)
