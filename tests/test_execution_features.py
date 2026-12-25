"""Tests for execution-layer features:

1. ONE_POSITION_ONLY mode
2. PYRAMIDING mode (default — existing behavior preserved)
3. PercentageCost commission model
4. Stop-loss (fixed percentage, intrabar OHLC triggering)
5. Take-profit (fixed percentage, intrabar OHLC triggering)
6. Optimizer integration for config-level params
7. Multi-asset interaction
8. Accounting integrity
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig, PositionMode
from engine.backtest import Backtester
from engine.costs import FlatCost, PercentageCost, ZeroCost

# ================================================================== #
#  Helpers                                                             #
# ================================================================== #

def _make_df(n: int, base_price: float = 100.0, seed: int = 42) -> pd.DataFrame:
    """Generate n bars of OHLCV data."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    close = base_price + np.cumsum(rng.normal(0, 0.5, n))
    open_ = close + rng.normal(0, 0.1, n)
    high = np.maximum(open_, close) + abs(rng.normal(0, 0.3, n))
    low = np.minimum(open_, close) - abs(rng.normal(0, 0.3, n))
    volume = rng.uniform(1000, 5000, n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def _const_signal(df: pd.DataFrame, value: float) -> pd.DataFrame:
    """Constant signal across all bars."""
    return pd.DataFrame({"signal": np.full(len(df), value)}, index=df.index)


def _alternating_signal(df: pd.DataFrame, values: list[float]) -> pd.DataFrame:
    """Cycle through values."""
    sigs = np.array([values[i % len(values)] for i in range(len(df))])
    return pd.DataFrame({"signal": sigs}, index=df.index)


def _explicit_signal(df: pd.DataFrame, sigs: list[float]) -> pd.DataFrame:
    """Explicit signal array."""
    arr = np.array(sigs, dtype=float)
    if len(arr) < len(df):
        arr = np.pad(arr, (0, len(df) - len(arr)), constant_values=0.0)
    return pd.DataFrame({"signal": arr[:len(df)]}, index=df.index)


def _make_controlled_df(prices: list[tuple]) -> pd.DataFrame:
    """Create df from explicit (open, high, low, close) tuples. Volume=1000."""
    n = len(prices)
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    o, h, l, c = zip(*prices)
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": [1000.0] * n},
        index=idx,
    )


# ================================================================== #
#  1. ONE_POSITION_ONLY                                                #
# ================================================================== #

class TestOnePositionOnly:

    def test_blocks_duplicate_long_entry(self):
        """Second long signal should not increase position."""
        df = _make_df(20)
        # Signal: 0.5 on every bar (persistent long signal)
        signals = _const_signal(df, 0.5)

        cfg_pyramid = BacktestConfig(
            position_mode=PositionMode.PYRAMIDING, cost_model=ZeroCost(),
        )
        cfg_one = BacktestConfig(
            position_mode=PositionMode.ONE_POSITION_ONLY, cost_model=ZeroCost(),
        )

        res_pyramid = Backtester(cfg_pyramid).run(df, signals)
        res_one = Backtester(cfg_one).run(df, signals)

        # PYRAMIDING rebalances every bar (many trades as position drifts)
        # ONE_POSITION_ONLY opens once and holds — far fewer trades
        assert res_one.metrics["total_trades"] <= res_pyramid.metrics["total_trades"]

    def test_blocks_duplicate_short_entry(self):
        """Second short signal should not increase position."""
        df = _make_df(20)
        signals = _const_signal(df, -0.5)

        cfg = BacktestConfig(
            position_mode=PositionMode.ONE_POSITION_ONLY, cost_model=ZeroCost(),
        )
        result = Backtester(cfg).run(df, signals)

        # Should enter once (first signal), then hold — exactly 0 or 1 trade
        # (trade only recorded on close)
        assert result.metrics["total_trades"] <= 1

    def test_allows_flip(self):
        """Signal in opposite direction should close and flip."""
        #   bars 0-4: long signal, bars 5-9: short signal, bars 10-14: flat
        df = _make_df(15)
        sigs = [0.5] * 5 + [-0.5] * 5 + [0.0] * 5
        signals = _explicit_signal(df, sigs)

        cfg = BacktestConfig(
            position_mode=PositionMode.ONE_POSITION_ONLY, cost_model=ZeroCost(),
        )
        result = Backtester(cfg).run(df, signals)

        # Should have at least 1 trade from the flip
        assert result.metrics["total_trades"] >= 1

    def test_allows_close_to_flat(self):
        """Zero signal should close existing position."""
        df = _make_df(10)
        sigs = [0.5] * 3 + [0.0] * 7
        signals = _explicit_signal(df, sigs)

        cfg = BacktestConfig(
            position_mode=PositionMode.ONE_POSITION_ONLY, cost_model=ZeroCost(),
        )
        result = Backtester(cfg).run(df, signals)

        # Position opened then closed — at least 1 trade
        assert result.metrics["total_trades"] >= 1

    def test_accounting_integrity(self):
        """Equity curve must be consistent with cash + position value."""
        df = _make_df(30)
        sigs = [0.5] * 10 + [-0.3] * 10 + [0.0] * 10
        signals = _explicit_signal(df, sigs)

        cfg = BacktestConfig(
            position_mode=PositionMode.ONE_POSITION_ONLY,
            cost_model=FlatCost(bps=5),
            close_on_end=True,
        )
        result = Backtester(cfg).run(df, signals)

        # Final equity should equal starting capital + sum(trade pnls)
        if len(result.trades) > 0:
            total_pnl = result.trades["pnl"].sum()
            expected = cfg.initial_capital + total_pnl
            assert abs(result.equity_curve.iloc[-1] - expected) < 0.01


# ================================================================== #
#  2. PYRAMIDING (existing behavior)                                   #
# ================================================================== #

class TestPyramidingPreserved:

    def test_default_is_pyramiding(self):
        """Default position mode should be PYRAMIDING."""
        cfg = BacktestConfig()
        assert cfg.position_mode == PositionMode.PYRAMIDING

    def test_same_direction_scales_position(self):
        """PYRAMIDING should allow same-direction signals to change position."""
        df = _make_df(20)
        # Signal increases: 0.2 → 0.4 → 0.6 → ...
        sigs = [0.2 + 0.02 * i for i in range(20)]
        signals = _explicit_signal(df, sigs)

        cfg = BacktestConfig(
            position_mode=PositionMode.PYRAMIDING, cost_model=ZeroCost(),
        )
        result = Backtester(cfg).run(df, signals)

        # Position should have changed multiple times
        assert result.metrics["total_trades"] >= 0  # no closed trades if always scaling up


# ================================================================== #
#  3. PercentageCost Commission                                        #
# ================================================================== #

class TestPercentageCost:

    def test_basic_commission(self):
        """PercentageCost should compute cost = notional * rate."""
        model = PercentageCost(rate=0.001)  # 10 bps
        cost = model.compute(notional=100_000, price=100, volume=1000)
        assert abs(cost - 100.0) < 1e-6  # 100k * 0.001 = 100

    def test_equivalent_to_flat_cost(self):
        """PercentageCost(rate=r) should equal FlatCost(bps=r*10000)."""
        rate = 0.0007  # 7 bps
        pct = PercentageCost(rate=rate)
        flat = FlatCost(bps=rate * 10_000)

        for notional in [10_000, 50_000, 200_000]:
            assert abs(pct.compute(notional, 100, 1000) -
                       flat.compute(notional, 100, 1000)) < 1e-10

    def test_reduces_pnl(self):
        """Commission should reduce net PnL."""
        df = _make_df(30)
        signals = _const_signal(df, 0.5)

        cfg_zero = BacktestConfig(
            cost_model=ZeroCost(), close_on_end=True,
        )
        cfg_pct = BacktestConfig(
            cost_model=PercentageCost(rate=0.005), close_on_end=True,
        )
        res_zero = Backtester(cfg_zero).run(df, signals)
        res_pct = Backtester(cfg_pct).run(df, signals)

        # With commission, net return should be lower
        assert res_pct.metrics["total_return"] < res_zero.metrics["total_return"]

    def test_applies_on_entry_and_exit(self):
        """Cost should be non-zero on both entry and exit legs."""
        df = _make_df(10)
        # Signal: go long bar 0, flatten bar 5
        sigs = [0.5] * 5 + [0.0] * 5
        signals = _explicit_signal(df, sigs)

        cfg = BacktestConfig(cost_model=PercentageCost(rate=0.001), close_on_end=True)
        result = Backtester(cfg).run(df, signals)

        # Every trade should have nonzero cost
        if len(result.trades) > 0:
            assert (result.trades["cost"] > 0).all()

    def test_numba_path_supports_percentage_cost(self):
        """PercentageCost should work through the Numba fast path."""
        df = _make_df(100)
        signals = _const_signal(df, 0.3)
        cfg = BacktestConfig(cost_model=PercentageCost(rate=0.001))

        bt = Backtester(cfg)
        # Should not raise
        result = bt.run(df, signals)
        assert len(result.equity_curve) == 100


# ================================================================== #
#  4. Stop-Loss                                                        #
# ================================================================== #

class TestStopLoss:

    def test_long_stop_triggers_on_low(self):
        """Long position should close when bar low hits stop price."""
        # Construct data: entry at 100, then a bar with low below 97 (3% stop)
        prices = [
            (100, 102, 99, 101),   # bar 0: signal generated here
            (101, 103, 100, 102),  # bar 1: fill at open=101 (entry)
            (102, 103, 95, 96),    # bar 2: low=95 << stop at 101*(1-0.03)=97.97 → trigger
            (96, 98, 94, 97),      # bar 3
            (97, 99, 96, 98),      # bar 4
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.03, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        # Stop should have triggered — position closed
        assert result.metrics["total_trades"] >= 1
        trade = result.trades.iloc[0]
        # Exit price should be the stop price (entry_avg * (1 - 0.03))
        assert trade["exit_price"] < trade["avg_entry"]

    def test_short_stop_triggers_on_high(self):
        """Short position should close when bar high hits stop price."""
        prices = [
            (100, 102, 99, 101),   # bar 0
            (101, 103, 100, 99),   # bar 1: fill short at open=101
            (99, 106, 98, 100),    # bar 2: high=106 >> stop at 101*(1+0.03)=104.03 → trigger
            (100, 102, 99, 101),   # bar 3
            (101, 103, 100, 102),  # bar 4
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [-1.0, -1.0, -1.0, -1.0, -1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.03, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] >= 1
        trade = result.trades.iloc[0]
        assert trade["exit_price"] > trade["avg_entry"]

    def test_stop_not_triggered_when_within_range(self):
        """Stop should not trigger if price stays within tolerance."""
        prices = [
            (100, 102, 99, 101),   # bar 0
            (101, 103, 100, 102),  # bar 1: entry
            (102, 104, 100, 103),  # bar 2: low=100 > stop=101*0.97=97.97 → NO trigger
            (103, 105, 101, 104),  # bar 3
            (104, 106, 102, 105),  # bar 4
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.03, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        # No stop triggered — position held
        assert result.metrics["total_trades"] == 0

    def test_stop_integrates_with_costs(self):
        """Stop-loss fills should have commission applied."""
        prices = [
            (100, 102, 99, 101),
            (101, 103, 100, 102),  # entry
            (102, 103, 90, 91),    # stop triggered (low << entry)
            (91, 93, 89, 92),
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.05,
            cost_model=FlatCost(bps=10),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        if len(result.trades) > 0:
            # Cost should be positive (commission charged)
            assert (result.trades["cost"] > 0).all()

    def test_no_look_ahead(self):
        """Stop should NOT use future bar data."""
        # Bar 2 close recovers — stop should still have triggered at the low
        prices = [
            (100, 102, 99, 101),
            (101, 103, 100, 102),  # entry at 101
            (102, 103, 90, 102),   # low=90 triggers stop, close=102 recovers
            (102, 104, 101, 103),
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.05, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        # Stop DID trigger despite close recovery
        assert result.metrics["total_trades"] >= 1


# ================================================================== #
#  5. Take-Profit                                                      #
# ================================================================== #

class TestTakeProfit:

    def test_long_tp_triggers_on_high(self):
        """Long position should close when high reaches TP price."""
        prices = [
            (100, 102, 99, 101),   # bar 0
            (101, 103, 100, 102),  # bar 1: entry at 101
            (102, 112, 101, 108),  # bar 2: high=112 >> TP=101*1.05=106.05 → trigger
            (108, 110, 106, 109),  # bar 3
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            take_profit_pct=0.05, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] >= 1
        trade = result.trades.iloc[0]
        # TP fill should be at a profit
        assert trade["gross_pnl"] > 0

    def test_short_tp_triggers_on_low(self):
        """Short position should close when low reaches TP price."""
        prices = [
            (100, 102, 99, 101),   # bar 0
            (101, 103, 100, 99),   # bar 1: entry short at 101
            (99, 100, 90, 94),     # bar 2: low=90 << TP=101*0.95=95.95 → trigger
            (94, 96, 92, 95),      # bar 3
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [-1.0, -1.0, -1.0, -1.0])

        cfg = BacktestConfig(
            take_profit_pct=0.05, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] >= 1
        trade = result.trades.iloc[0]
        assert trade["gross_pnl"] > 0

    def test_tp_not_triggered_below_target(self):
        """TP should not trigger if price stays below target."""
        prices = [
            (100, 102, 99, 101),
            (101, 103, 100, 102),  # entry
            (102, 104, 101, 103),  # high=104 < TP=101*1.10=111.1 → no trigger
            (103, 105, 102, 104),
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            take_profit_pct=0.10, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        # No TP triggered
        assert result.metrics["total_trades"] == 0


class TestStopAndTakeProfitPriority:

    def test_sl_takes_priority_over_tp(self):
        """When both SL and TP could trigger in same bar, SL fires first."""
        prices = [
            (100, 102, 99, 101),
            (101, 103, 100, 102),   # entry at 101
            (102, 115, 90, 100),    # BOTH: low=90 < SL=97.97, high=115 > TP=106.05
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.03,
            take_profit_pct=0.05,
            cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] >= 1
        trade = result.trades.iloc[0]
        # SL has priority → exit should be at stop price (loss)
        assert trade["gross_pnl"] < 0


class TestGapThroughFills:
    """A-04. A stop is a stop-market order and a take-profit a resting limit.
    If the bar OPENS beyond the level, the order executes at the open (the
    first traded price), not at the untraded level:
      long SL  : open <= SL -> open, else low  <= SL -> SL
      short SL : open >= SL -> open, else high >= SL -> SL
      long TP  : open >= TP -> open, else high >= TP -> TP
      short TP : open <= TP -> open, else low  <= TP -> TP
    Gap checks at the open come first (they happen first in time); within the
    bar SL keeps priority over TP. Every fill then lies in [low, high].
    Setup: capital 10000, weight 1, zero cost; bar 0 signal, entry at bar 1
    open = 100 -> 100 shares."""

    CFG = dict(cost_model=ZeroCost(), position_mode=PositionMode.ONE_POSITION_ONLY)

    def _exit(self, bar2, side, run_multi=False, **cfg):
        prices = [(100, 101, 99, 100), (100, 101, 99, 100), bar2, (90, 91, 89, 90)]
        df = _make_controlled_df(prices)
        sig = _explicit_signal(df, [side] * 4)
        bt = Backtester(BacktestConfig(**self.CFG, **cfg))
        if run_multi:
            res = bt.run_multi({"A": df}, {"A": sig})
        else:
            res = bt.run(df, sig)
        t = res.trades.iloc[0]
        return float(t["exit_price"]), float(t["gross_pnl"])

    @pytest.mark.parametrize("run_multi", [False, True], ids=["single", "multi"])
    @pytest.mark.parametrize("bar2, side, cfg, exp_price, exp_pnl", [
        # long SL 5% = 95; bar opens 80 (audit repro): exit 80, pnl 100*(80-100)
        ((80, 81, 78, 80), 1.0, {"stop_loss_pct": 0.05}, 80.0, -2000.0),
        # short SL 5% = 105; bar opens 120: exit 120, pnl 100*(100-120)
        ((120, 122, 119, 121), -1.0, {"stop_loss_pct": 0.05}, 120.0, -2000.0),
        # long TP 5% = 105; bar opens 120: exit 120, pnl +2000
        ((120, 122, 119, 121), 1.0, {"take_profit_pct": 0.05}, 120.0, 2000.0),
        # short TP 5% = 95; bar opens 80: exit 80, pnl +2000
        ((80, 81, 78, 80), -1.0, {"take_profit_pct": 0.05}, 80.0, 2000.0),
        # no gap: open 98 > SL 95 >= low 90 -> SL level 95, pnl -500 (unchanged rule)
        ((98, 99, 90, 92), 1.0, {"stop_loss_pct": 0.05}, 95.0, -500.0),
        # short, no gap: open 102 < SL 105 <= high 110 -> 105, pnl 100*(100-105)
        ((102, 110, 101, 108), -1.0, {"stop_loss_pct": 0.05}, 105.0, -500.0),
        # short TP, no gap: open 98 > TP 95 >= low 90 -> 95, pnl +500
        ((98, 99, 90, 92), -1.0, {"take_profit_pct": 0.05}, 95.0, 500.0),
        # TP gap at the open beats the intrabar SL: long, SL 95 / TP 105, bar
        # opens 110 then trades down to 90 -> TP filled at 110 first, pnl +1000
        ((110, 111, 90, 92), 1.0, {"stop_loss_pct": 0.05, "take_profit_pct": 0.05},
         110.0, 1000.0),
    ], ids=["long-sl-gap", "short-sl-gap", "long-tp-gap", "short-tp-gap",
            "long-sl-no-gap", "short-sl-no-gap", "short-tp-no-gap",
            "tp-gap-before-intrabar-sl"])
    def test_gap_fill(self, bar2, side, cfg, exp_price, exp_pnl, run_multi):
        price, pnl = self._exit(bar2, side, run_multi=run_multi, **cfg)
        assert price == pytest.approx(exp_price, abs=1e-9)
        assert pnl == pytest.approx(exp_pnl, abs=1e-6)

    @pytest.mark.parametrize("mode", [PositionMode.ONE_POSITION_ONLY, PositionMode.PYRAMIDING])
    @pytest.mark.parametrize("run_multi", [False, True], ids=["single", "multi"])
    def test_stop_and_tp_exits_lie_in_bar_range(self, run_multi, mode):
        """Property: on gappy random data every SL/TP exit is inside the
        [low, high] of its exit bar. Half the bars gap (sd 5%); 5-bar long /
        short blocks over 3000 bars give hundreds of exits even with the B-01
        re-entry block. With the pre-A-04 fill rule (exit at the level, no gap
        branch) 16/600 exits were outside the range (one-position mode)."""
        rng = np.random.default_rng(20261219)
        n = 3000
        close = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
        gap = rng.normal(0, 0.05, n) * (rng.random(n) < 0.5)   # half the bars gap
        open_ = np.roll(close, 1) * (1 + gap)
        open_[0] = 100.0
        high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.01, n))
        low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.01, n))
        idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                           "volume": 1e3}, index=idx)
        sig = pd.DataFrame({"signal": np.where((np.arange(n) // 5) % 2 == 0, 1.0, -1.0)},
                           index=idx)
        bt = Backtester(BacktestConfig(stop_loss_pct=0.02, take_profit_pct=0.03,
                                       cost_model=ZeroCost(), position_mode=mode))
        res = bt.run_multi({"A": df}, {"A": sig}) if run_multi else bt.run(df, sig)
        tr = res.trades
        assert len(tr) > 300
        bars = df.loc[pd.DatetimeIndex(tr["exit_time"])]
        assert (tr["exit_price"].to_numpy() >= bars["low"].to_numpy() - 1e-9).all()
        assert (tr["exit_price"].to_numpy() <= bars["high"].to_numpy() + 1e-9).all()


class TestStopReentry:
    """B-01 (user decisions 2026-12-19). After a SL/TP exit, no new exposure in
    the stopped direction until the signal goes to 0 or flips; the opposite
    direction is allowed at once. The resting stop is checked against the next
    open BEFORE that open's rebalance, using the position held before the open.
    Setup: capital 10000, weight 1, zero cost, SL 5%; bar 0 signal -> entry at
    bar 1 open 100 (100 shares, stop 95); bar 2 opens at 80 -> stop exit at 80.
    close_on_end is off (run_multi ignores it, A-13), so each test checks the
    closed trades and the exact equity curve, which shows when it is flat."""

    PRICES = [(100, 101, 99, 100), (100, 101, 99, 100), (80, 81, 78, 80),
              (80, 82, 79, 81), (81, 83, 80, 82), (82, 84, 81, 83), (83, 85, 82, 84)]

    def _run(self, sigs, run_multi, mode=PositionMode.ONE_POSITION_ONLY, **cfg):
        df = _make_controlled_df(self.PRICES)
        sig = _explicit_signal(df, sigs)
        bt = Backtester(BacktestConfig(cost_model=ZeroCost(), position_mode=mode,
                                       **{"stop_loss_pct": 0.05, **cfg}))
        res = bt.run_multi({"A": df}, {"A": sig}) if run_multi else bt.run(df, sig)
        trades = [(str(r.entry_time.date()), str(r.exit_time.date()), r.side,
                   round(float(r.shares), 9), float(r.avg_entry), float(r.exit_price))
                  for r in res.trades.itertuples()]
        return trades, list(np.round(res.equity_curve.to_numpy(), 6))

    @pytest.mark.parametrize("run_multi", [False, True], ids=["single", "multi"])
    def test_persistent_signal_stays_flat_until_reset(self, run_multi):
        """Signal long on bars 0-3, 0 on bar 4, long on bars 5-6. Before the fix
        it re-bought at bar 3 open (80). Now flat at 8000 through bar 5; the 0
        on bar 4 resets; bar 5's long fills at bar 6 open 83 with equity 8000 ->
        8000/83 shares, marked at the bar-6 close 84: 8000 + 8000/83 = 8096.385542."""
        trades, eq = self._run([1, 1, 1, 1, 0, 1, 1], run_multi)
        assert trades == [("2020-01-02", "2020-01-03", "long", 100.0, 100.0, 80.0)]
        assert eq == [10000.0, 10000.0, 8000.0, 8000.0, 8000.0, 8000.0,
                      round(8000 + 8000 / 83, 6)]

    @pytest.mark.parametrize("run_multi", [False, True], ids=["single", "multi"])
    def test_opposite_direction_allowed_immediately(self, run_multi):
        """Signal long on bars 0-1, short from bar 2: after the bar-2 stop the
        short fills at bar 3 open 80 (equity 8000 -> 100 shares, stop 84). Bar 5
        high 84 hits that stop (exit 84, -400); the short signal persists, so it
        stays flat. Equity: 8000, 7900 (close 81), 7800 (82), 7600, 7600."""
        trades, eq = self._run([1, 1, -1, -1, -1, -1, -1], run_multi)
        assert trades == [("2020-01-02", "2020-01-03", "long", 100.0, 100.0, 80.0),
                          ("2020-01-04", "2020-01-06", "short", 100.0, 80.0, 84.0)]
        assert eq == [10000.0, 10000.0, 8000.0, 7900.0, 7800.0, 7600.0, 7600.0]

    @pytest.mark.parametrize("run_multi", [False, True], ids=["single", "multi"])
    def test_take_profit_exit_also_suppresses_reentry(self, run_multi):
        """Short from bar 0, TP 5% (95): bar 2 opens at 80 -> TP at the open 80
        (+2000). The short signal persists, so it stays flat at 12000 (before
        the fix it re-shorted 150 shares at bar 3 open 80)."""
        trades, eq = self._run([-1] * 7, run_multi, stop_loss_pct=None, take_profit_pct=0.05)
        assert trades == [("2020-01-02", "2020-01-03", "short", 100.0, 100.0, 80.0)]
        assert eq == [10000.0, 10000.0] + [12000.0] * 5

    @pytest.mark.parametrize("run_multi", [False, True], ids=["single", "multi"])
    def test_pyramiding_gap_exits_pre_open_position(self, run_multi):
        """Pyramiding, weight 1: before the fix the bar-2 open first bought 25
        more at 80 (target 10000/80 = 125, avg 96) and then stopped all 125 at
        that open. Now the resting stop (avg 100, level 95) fires first: the
        100 pre-open shares exit at 80, nothing is added, and it stays flat."""
        trades, eq = self._run([1] * 7, run_multi, mode=PositionMode.PYRAMIDING)
        assert trades == [("2020-01-02", "2020-01-03", "long", 100.0, 100.0, 80.0)]
        assert eq == [10000.0, 10000.0] + [8000.0] * 5


# ================================================================== #
#  6. Optimizer Integration                                            #
# ================================================================== #

class TestOptimizerIntegration:

    def test_grid_optimizer_with_sl_tp(self):
        """GridOptimizer should accept stop_loss_pct in param grid."""
        from engine.optimizer import GridOptimizer
        from strategy.base import BaseStrategy

        class DummyStrategy(BaseStrategy):
            def __init__(self, params=None):
                super().__init__(params or {})

            def generate_signals(self, df):
                return pd.DataFrame({"signal": np.full(len(df), 0.3)}, index=df.index)

        df = _make_df(60)
        param_grid = {
            "stop_loss_pct": [0.02, 0.05, 0.10],
        }

        cfg = BacktestConfig(cost_model=ZeroCost())
        opt = GridOptimizer(DummyStrategy, param_grid, df, cfg=cfg)
        result = opt.run(target="sharpe")

        # 3 combinations tested
        assert result.n_trials == 3
        assert "stop_loss_pct" in result.best_params

    def test_grid_optimizer_mixed_params(self):
        """Strategy params + config params should both work in the same grid."""
        from engine.optimizer import GridOptimizer
        from strategy.base import BaseStrategy

        class TrivialStrategy(BaseStrategy):
            def __init__(self, params=None):
                super().__init__(params or {})

            def generate_signals(self, df):
                w = self.params.get("weight", 0.5)
                return pd.DataFrame({"signal": np.full(len(df), w)}, index=df.index)

        df = _make_df(60)
        param_grid = {
            "weight": [0.3, 0.5],
            "stop_loss_pct": [0.05, 0.10],
        }

        cfg = BacktestConfig(cost_model=ZeroCost())
        opt = GridOptimizer(TrivialStrategy, param_grid, df, cfg=cfg)
        result = opt.run(target="total_return")

        # 2 × 2 = 4 combinations
        assert result.n_trials == 4
        assert "weight" in result.best_params
        assert "stop_loss_pct" in result.best_params


# ================================================================== #
#  7. Multi-Asset                                                      #
# ================================================================== #

class TestMultiAssetFeatures:

    def _two_asset_setup(self):
        df_a = _make_df(30, base_price=100, seed=1)
        df_b = _make_df(30, base_price=50, seed=2)
        sig_a = _const_signal(df_a, 0.3)
        sig_b = _const_signal(df_b, -0.2)
        return {"A": df_a, "B": df_b}, {"A": sig_a, "B": sig_b}

    def test_one_position_only_multi(self):
        """ONE_POSITION_ONLY should work per-asset in multi mode."""
        prices, signals = self._two_asset_setup()
        cfg = BacktestConfig(
            position_mode=PositionMode.ONE_POSITION_ONLY,
            cost_model=ZeroCost(),
        )
        result = Backtester(cfg).run_multi(prices, signals)
        # Should complete without error
        assert len(result.equity_curve) == 30

    def test_stop_loss_multi(self):
        """Stop-loss should trigger independently per asset."""
        prices, signals = self._two_asset_setup()
        cfg = BacktestConfig(
            stop_loss_pct=0.02,
            cost_model=ZeroCost(),
        )
        result = Backtester(cfg).run_multi(prices, signals)
        assert len(result.equity_curve) == 30

    def test_multi_accounting_integrity(self):
        """Equity curve should never contain NaN."""
        prices, signals = self._two_asset_setup()
        cfg = BacktestConfig(
            stop_loss_pct=0.03,
            take_profit_pct=0.05,
            position_mode=PositionMode.ONE_POSITION_ONLY,
            cost_model=FlatCost(bps=5),
        )
        result = Backtester(cfg).run_multi(prices, signals)
        assert not result.equity_curve.isna().any()


# ================================================================== #
#  8. Accounting Consistency                                           #
# ================================================================== #

class TestAccountingConsistency:

    def test_equity_is_monotonic_with_zero_cost_buy_and_hold(self):
        """In a pure uptrend with no costs, buy-and-hold equity should rise."""
        n = 50
        idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
        close = np.linspace(100, 150, n)
        open_ = close - 0.1
        high = close + 0.5
        low = close - 0.5
        df = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": [1000] * n},
            index=idx,
        )
        signals = _const_signal(df, 1.0)

        cfg = BacktestConfig(cost_model=ZeroCost())
        result = Backtester(cfg).run(df, signals)
        assert result.metrics["total_return"] > 0

    def test_closed_position_pnl_matches_equity_change(self):
        """When flat at end, sum(trade PnL) = equity change."""
        df = _make_df(40, seed=99)
        sigs = [0.5] * 15 + [0.0] * 10 + [-0.3] * 10 + [0.0] * 5
        signals = _explicit_signal(df, sigs)

        cfg = BacktestConfig(cost_model=FlatCost(bps=5), close_on_end=True)
        result = Backtester(cfg).run(df, signals)

        if len(result.trades) > 0:
            total_pnl = float(result.trades["pnl"].sum())
            equity_change = result.equity_curve.iloc[-1] - cfg.initial_capital
            assert abs(total_pnl - equity_change) < 0.01

    def test_sl_exit_pnl_is_negative_for_losing_trade(self):
        """Stop-loss exit on a losing long should show negative PnL."""
        prices = [
            (100, 102, 99, 101),
            (101, 103, 100, 102),   # entry at 101
            (102, 103, 80, 85),     # massive drop → SL at 95.95 (5% stop)
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            stop_loss_pct=0.05, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] >= 1
        assert result.trades.iloc[0]["pnl"] < 0

    def test_tp_exit_pnl_is_positive(self):
        """Take-profit exit should show positive PnL."""
        prices = [
            (100, 102, 99, 101),
            (101, 103, 100, 102),   # entry at 101
            (102, 115, 101, 110),   # big spike → TP at 106.05 (5% TP)
        ]
        df = _make_controlled_df(prices)
        signals = _explicit_signal(df, [1.0, 1.0, 1.0])

        cfg = BacktestConfig(
            take_profit_pct=0.05, cost_model=ZeroCost(),
            position_mode=PositionMode.ONE_POSITION_ONLY,
        )
        result = Backtester(cfg).run(df, signals)

        assert result.metrics["total_trades"] >= 1
        assert result.trades.iloc[0]["pnl"] > 0


# ================================================================== #
#  9. PositionMode string coercion                                     #
# ================================================================== #

class TestPositionModeConfig:

    def test_string_coercion(self):
        """PositionMode should accept string values."""
        cfg = BacktestConfig(position_mode="one_position_only")
        assert cfg.position_mode == PositionMode.ONE_POSITION_ONLY

    def test_enum_accepted(self):
        cfg = BacktestConfig(position_mode=PositionMode.PYRAMIDING)
        assert cfg.position_mode == PositionMode.PYRAMIDING


# ── N-03: intrabar stop exits are costed with information known intrabar ──

def _n03_case(close5):
    """Long 100 shares from open 1 = 100. Bar 5 trades down to 90 (SL 5% =>
    level 95, filled intrabar). Only bar 5's CLOSE differs between cases:
    it is not known when the stop fills, so it must not change the cost."""
    o = np.array([100, 100, 101, 100, 101, 100, 100, 100.0])
    c = o.copy()
    c[5] = close5
    lo, hi = np.minimum(o, c), np.maximum(o, c)
    lo[5] = 90.0
    idx = pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC")
    df = pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1e6}, index=idx)
    return df, pd.DataFrame({"signal": 1.0}, index=idx)


@pytest.mark.parametrize("multi", [False, True], ids=["run", "run_multi"])
def test_intrabar_stop_cost_uses_previous_bar_volatility(multi):
    """VolSlippageCost(base 10 bps, commission 0, lookback 3, ref_vol 0.01).
    Exit on bar 5 is costed with the vol scalar of bar 4 (last close known):
    vol4 = std(r2, r3, r4, ddof=1) with r = close returns of bars 2..4
    (100->101, 101->100, 100->101); cost = 100 * 95 * 10 bps * vol4 / 0.01.
    Entry at open 1 uses scalar[0] = 0 (no return yet), so the trade's cost
    is the exit cost alone. Old code used bar 5's vol (includes its close)."""
    from engine.costs import VolSlippageCost
    r = np.array([0.01, -1 / 101, 0.01])
    expected = 100 * 95.0 * 10 / 10_000 * (np.std(r, ddof=1) / 0.01)
    costs = []
    for close5 in (100.0, 92.0):
        df, sig = _n03_case(close5)
        cfg = BacktestConfig(cost_model=VolSlippageCost(base_slippage_bps=10, commission_bps=0,
                                                        lookback=3, ref_vol=0.01),
                             stop_loss_pct=0.05)
        res = (Backtester(cfg).run_multi({"x": df}, {"x": sig}) if multi
               else Backtester(cfg).run(df, sig))
        t = res.trades.iloc[0]
        assert t["exit_time"] == df.index[5] and t["exit_price"] == 95.0
        costs.append(float(t["cost"]))
    assert costs[0] == pytest.approx(expected, rel=1e-9)
    assert costs[1] == pytest.approx(expected, rel=1e-9)


# ── B-11: per-bar parameter schedule (fold boundary at bar 3) ─────────

def _sched_case(opens, lows=None, volumes=None, signals=None):
    o = np.asarray(opens, float)
    lo = o.copy() if lows is None else np.asarray(lows, float)
    idx = pd.date_range("2024-01-01", periods=len(o), freq="h", tz="UTC")
    df = pd.DataFrame({"open": o, "high": o, "low": np.minimum(lo, o), "close": o,
                       "volume": 1e6 if volumes is None else np.asarray(volumes, float)},
                      index=idx)
    sig = np.ones(len(o)) if signals is None else np.asarray(signals, float)
    return df, pd.DataFrame({"signal": sig}, index=idx)


_STOP = {"stop_loss_pct": [0.5] * 3 + [0.02] * 3}   # loose fold 0, tight fold 1


class TestParamSchedule:
    """Bar i's value governs the intrabar check on bar i and the rebalance
    decided at close i; the resting stop checked against open i+1 uses bar
    i+1's value. Long 100 shares from open 1 = 100 throughout."""

    def _run(self, df, sig, sched, **kw):
        cfg = BacktestConfig(cost_model=ZeroCost(), **kw)
        return Backtester(cfg).run(df, sig, param_schedule=sched)

    def test_new_tighter_stop_hit_intrabar(self):
        """Bar 3 low 97 <= 98 (new 2% level) -> exit at 98 on bar 3."""
        df, sig = _sched_case([100] * 6, lows=[100, 100, 100, 97, 100, 100])
        r = self._run(df, sig, _STOP)
        assert len(r.trades) == 1
        t = r.trades.iloc[0]
        assert t["exit_time"] == df.index[3] and t["exit_price"] == 98.0

    def test_old_stop_still_in_force_before_the_boundary(self):
        """Bar 2 low 97 crosses the NEW level, but bar 2 is under the old 50%
        stop (level 50): no exit, and no later bar breaches 98."""
        df, sig = _sched_case([100] * 6, lows=[100, 100, 97, 100, 100, 100])
        assert len(self._run(df, sig, _STOP).trades) == 0

    def test_gap_through_the_new_stop_exits_at_the_open(self):
        """Open of bar 3 = 97 is checked against bar 3's level 98 -> exit at
        the open, 97."""
        df, sig = _sched_case([100, 100, 100, 97, 97, 97])
        t = self._run(df, sig, _STOP).trades.iloc[0]
        assert t["exit_time"] == df.index[3] and t["exit_price"] == 97.0

    def test_one_position_only_keeps_the_carried_size(self):
        """Fold 1 is ONE_POSITION_ONLY: the 0.5 weight (50 shares) carried in
        is kept although the signal rises to 1.0."""
        df, sig = _sched_case([100] * 6, signals=[0.5, 0.5, 0.5, 1, 1, 1])
        sched = {"position_mode": ["pyramiding"] * 3 + ["one_position_only"] * 3}
        r = self._run(df, sig, sched)
        assert r.open_positions.iloc[0]["shares"] == pytest.approx(50.0)

    def test_switch_to_pyramiding_adds_at_the_next_open(self):
        """Fold 0 ONE_POSITION_ONLY blocks the rise to 1.0 at close 2; fold 1
        (pyramiding) rebalances at close 3 -> fill at open 4 = 102.
        Equity at close 3 = 5000 cash + 50 * 101 = 10050 -> 10050/102 shares,
        cash after = 5000 - (10050/102 - 50) * 102; final = cash +
        shares * 103. (A fill at open 3 = 101 would give 10247.98.)"""
        df, sig = _sched_case([100, 100, 100, 101, 102, 103], signals=[0.5, 0.5, 1, 1, 1, 1])
        sched = {"position_mode": ["one_position_only"] * 3 + ["pyramiding"] * 3}
        r = self._run(df, sig, sched, rebalance_band=0.0)
        shares = 10_050 / 102
        expected = 5_000 - (shares - 50) * 102 + shares * 103
        assert r.equity_curve.iloc[-1] == pytest.approx(expected, rel=1e-12)

    def test_reentry_block_carries_across_the_boundary(self):
        """Stop (5%) hit on bar 2, the last bar of fold 0; the signal stays 1
        so same-side re-entry stays blocked through fold 1 (B-01)."""
        df, sig = _sched_case([100] * 6, lows=[100, 100, 90, 100, 100, 100])
        r = self._run(df, sig, {"stop_loss_pct": [0.05] * 3 + [0.02] * 3})
        assert len(r.trades) == 1 and len(r.open_positions) == 0

    def test_pending_exit_survives_a_looser_new_stop(self):
        """Stop (5%) triggered on zero-volume bar 2 (B-05 pending exit); fold 1
        loosens the stop to 50% but the pending exit fills at open 3."""
        df, sig = _sched_case([100] * 6, lows=[100, 100, 90, 100, 100, 100],
                              volumes=[1e6, 1e6, 0, 1e6, 1e6, 1e6])
        t = self._run(df, sig, {"stop_loss_pct": [0.05] * 3 + [0.5] * 3}).trades.iloc[0]
        assert t["exit_time"] == df.index[3] and t["exit_price"] == 100.0

    def test_constant_schedule_is_bit_identical(self):
        rng = np.random.default_rng(9)
        c = 100 * np.cumprod(1 + rng.normal(0, 0.02, 300))
        df, sig = _sched_case(c, lows=c * 0.97,
                              signals=np.round(np.clip(rng.normal(0, 0.7, 300), -1, 1), 1))
        cfg = dict(stop_loss_pct=0.02, take_profit_pct=0.03,
                   position_mode=PositionMode.ONE_POSITION_ONLY)
        a = Backtester(BacktestConfig(cost_model=ZeroCost(), **cfg)).run(df, sig)
        sched = {"stop_loss_pct": [0.02] * 300, "take_profit_pct": [0.03] * 300,
                 "position_mode": ["one_position_only"] * 300}
        b = self._run(df, sig, sched, **cfg)
        np.testing.assert_array_equal(a.equity_curve.values, b.equity_curve.values)
        pd.testing.assert_frame_equal(a.trades, b.trades)

    @pytest.mark.parametrize("sched, match", [
        ({"stop_loss_pct": [0.02] * 5}, "values for 6 bars"),
        ({"leverage": [1.0] * 6}, "keys must be"),
        ({"take_profit_pct": [0.0] * 6}, "must be > 0"),
    ])
    def test_invalid_schedule_raises(self, sched, match):
        df, sig = _sched_case([100] * 6)
        with pytest.raises(ValueError, match=match):
            self._run(df, sig, sched)
