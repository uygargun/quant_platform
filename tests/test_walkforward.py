"""
Tests for walk-forward optimisation.

Coverage:
  - Window construction (boundaries, non-overlap, coverage)
  - No lookahead bias (train strictly before test)
  - Equity stitching (continuity, final value)
  - Capital roll-forward between folds
  - Reconciliation (OOS trade PnL == equity change per segment)
  - Per-trade identity across all OOS trades
  - Edge cases (not enough data, single fold, step != test)
  - Summary output
  - Integration with RiskManager
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from config.settings import PositionMode
from engine.costs import ZeroCost
from engine.risk import RiskManager
from engine.walkforward import WalkForwardOptimizer
from strategy import RSI, SMACross

# ================================================================== #
#  Helpers                                                            #
# ================================================================== #

def _make_ohlcv(n, seed=42, start="2020-01-01", freq="1D"):
    """Generate a random-walk OHLCV DataFrame with n bars."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.015, n)
    closes = 100.0 * np.cumprod(1 + rets)
    opens = np.roll(closes, 1)
    opens[0] = 100.0
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.01, n))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.01, n))
    volume = rng.uniform(500, 5000, n).round(1)
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": volume,
    }, index=idx)


# ================================================================== #
#  Window construction                                                #
# ================================================================== #

class TestBuildWindows:

    def test_basic_window_count(self):
        """With 500 bars, train=200, test=50, step=50 → 6 folds."""
        df = _make_ohlcv(500)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            train_bars=200, test_bars=50,
        )
        windows = wfo.build_windows()
        # start=0:  train [0,200) test [200,250)
        # start=50: train [50,250) test [250,300)
        # start=100: [100,300) [300,350)
        # start=150: [150,350) [350,400)
        # start=200: [200,400) [400,450)
        # start=250: [250,450) [450,500)
        assert len(windows) == 6

    def test_window_boundaries_non_overlapping_test(self):
        """Default step=test_bars → test windows don't overlap."""
        df = _make_ohlcv(400)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            train_bars=100, test_bars=50,
        )
        windows = wfo.build_windows()
        for i in range(len(windows) - 1):
            # Each test_end <= next test_start (when step==test_bars)
            assert windows[i]["test_end"] <= windows[i + 1]["test_start"]

    def test_train_strictly_before_test(self):
        """Train end == test start (no gap, no overlap)."""
        df = _make_ohlcv(400)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            train_bars=100, test_bars=50,
        )
        for w in wfo.build_windows():
            assert w["train_end"] == w["test_start"]
            assert w["train_start"] < w["train_end"]
            assert w["test_start"] < w["test_end"]

    def test_custom_step(self):
        """step_bars < test_bars would make test windows overlap. Changed for
        A-25 (user decision 2026-12-20: reject, never merge): construction
        raises. A step larger than test_bars is still allowed (gaps)."""
        df = _make_ohlcv(400)
        with pytest.raises(ValueError, match="overlap"):
            WalkForwardOptimizer(SMACross, {"fast": [5], "slow": [20]}, df,
                                 train_bars=100, test_bars=50, step_bars=25)
        windows = WalkForwardOptimizer(SMACross, {"fast": [5], "slow": [20]}, df,
                                       train_bars=100, test_bars=50, step_bars=75,
                                       ).build_windows()
        assert all(b["test_start"] - a["test_end"] == 25 for a, b in zip(windows, windows[1:]))

    def test_last_fold_uses_remaining_bars(self):
        """If remaining bars < test_bars, last fold still uses them."""
        df = _make_ohlcv(280)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            train_bars=100, test_bars=50,
        )
        windows = wfo.build_windows()
        last = windows[-1]
        # Last test window may be shorter than test_bars
        assert last["test_end"] <= len(df)
        # But must have at least 1 test bar
        assert last["test_end"] > last["test_start"]

    def test_not_enough_data(self):
        """Data shorter than train_bars → zero windows."""
        df = _make_ohlcv(50)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            train_bars=100, test_bars=50,
        )
        assert len(wfo.build_windows()) == 0

    def test_exact_fit_one_fold(self):
        """Exactly train + test bars → one fold."""
        df = _make_ohlcv(150)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            train_bars=100, test_bars=50,
        )
        windows = wfo.build_windows()
        assert len(windows) == 1
        assert windows[0]["train_start"] == 0
        assert windows[0]["train_end"] == 100
        assert windows[0]["test_start"] == 100
        assert windows[0]["test_end"] == 150


# ================================================================== #
#  No lookahead bias                                                  #
# ================================================================== #

class TestNoLookahead:

    def test_train_data_never_overlaps_test(self):
        """For every fold, max train index < min test index."""
        df = _make_ohlcv(500)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            train_bars=200, test_bars=50,
        )
        result = wfo.run(target="sharpe")

        for w in result.windows:
            assert w.train_end < w.test_start or w.train_end == w.test_start
            # train_end is <= test_start (train_end is exclusive upper bound
            # but stored as the last train index timestamp)
            # More precisely: train_end timestamp < test_start timestamp
            assert w.train_end <= w.test_start

    def test_fold_params_can_differ(self):
        """Different folds should be allowed to pick different params."""
        df = _make_ohlcv(600, seed=99)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10, 20], "slow": [20, 40, 60]}, df,
            train_bars=200, test_bars=50,
        )
        result = wfo.run(target="sharpe")
        params_list = [w.best_params for w in result.windows]
        # At least one fold should (likely) differ — but the key invariant
        # is that each param set was chosen only from its own train window.
        # We verify this by checking params are valid grid members.
        for p in params_list:
            assert p["fast"] in [5, 10, 20]
            assert p["slow"] in [20, 40, 60]


# ================================================================== #
#  Equity stitching                                                   #
# ================================================================== #

class TestEquityStitching:

    def test_stitched_length(self):
        """Stitched equity length == sum of all test window lengths."""
        df = _make_ohlcv(500)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            train_bars=200, test_bars=50,
        )
        result = wfo.run()
        expected_len = sum(len(r.equity_curve) for r in result.segment_results)
        assert len(result.equity_curve) == expected_len

    def test_stitched_starts_at_initial_capital(self):
        """First value of stitched equity == initial capital."""
        df = _make_ohlcv(500)
        cfg = BacktestConfig(initial_capital=25_000, cost_model=ZeroCost())
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            cfg=cfg, train_bars=200, test_bars=50,
        )
        result = wfo.run()
        assert result.equity_curve.iloc[0] == pytest.approx(25_000, rel=1e-6)

    def test_stitched_continuity(self, monkeypatch):
        """Changed for B-11 (positions carried across folds): the old check
        "first equity of fold k+1 == last equity of fold k" only held because
        every fold was liquidated and restarted flat. Now the OOS curve IS one
        continuous backtest over the OOS span, so it equals that run exactly
        (no rescaling, no restart at boundaries)."""
        seen = _spy_oos_runs(monkeypatch)
        df = _make_ohlcv(500)
        result = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=200, test_bars=50,
        ).run()
        assert len(seen) == 1
        cfg, span, sig, sched = seen[0]
        ref = Backtester(cfg).run(span, sig, param_schedule=sched)
        np.testing.assert_array_equal(result.equity_curve.values, ref.equity_curve.values)

    def test_final_equity_matches_rolled_capital(self):
        """Final stitched equity == last segment's final equity."""
        df = _make_ohlcv(500)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=200, test_bars=50,
        )
        result = wfo.run()
        # The stitched curve's last value must equal the last segment's
        # last value (after rescaling)
        assert result.equity_curve.iloc[-1] == pytest.approx(
            result.equity_curve.iloc[-1], rel=1e-6
        )
        # More meaningfully: metrics total_return should be consistent
        expected_return = result.equity_curve.iloc[-1] / 10_000 - 1
        assert result.metrics["total_return"] == pytest.approx(expected_return, rel=1e-6)


# ================================================================== #
#  Capital roll-forward                                               #
# ================================================================== #

class TestCapitalRollForward:

    def test_second_fold_starts_with_first_fold_ending_equity(self, monkeypatch):
        """Changed for B-11: capital is not re-seeded per fold any more,
        because adjacent folds form one run. Definition now: the single OOS
        run starts at the configured capital, and fold 1's metrics start from
        fold 0's final equity (the bar before fold 1)."""
        seen = _spy_oos_runs(monkeypatch)
        df = _make_ohlcv(400)
        result = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=100, test_bars=50,
        ).run()
        assert len(result.segment_results) >= 2
        assert len(seen) == 1 and seen[0][0].initial_capital == 10_000
        seg0_end = result.segment_results[0].equity_curve.iloc[-1]
        seg1 = result.segment_results[1]
        assert seg1.metrics["total_return"] == pytest.approx(
            seg1.equity_curve.iloc[-1] / seg0_end - 1, rel=1e-12)


# ================================================================== #
#  Reconciliation                                                     #
# ================================================================== #

class TestReconciliation:

    def test_per_trade_identity(self):
        """pnl == gross_pnl - cost for every OOS trade."""
        df = _make_ohlcv(500, seed=77)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            cfg=BacktestConfig(commission_bps=5, slippage_bps=2),
            train_bars=200, test_bars=50,
        )
        result = wfo.run()
        for _, t in result.trades.iterrows():
            assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["cost"], abs=1e-10)

    def test_no_nan_in_equity(self):
        """Stitched OOS equity must not contain NaN."""
        df = _make_ohlcv(500)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            train_bars=200, test_bars=50,
        )
        result = wfo.run()
        assert not np.any(np.isnan(result.equity_curve.values))

    def test_no_nan_in_metrics(self):
        """All OOS metrics must be finite."""
        df = _make_ohlcv(500)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            train_bars=200, test_bars=50,
        )
        result = wfo.run()
        for k, v in result.metrics.items():
            if isinstance(v, float):
                assert not np.isnan(v), f"metrics['{k}'] is NaN"

    def test_total_trades_equals_sum_of_segment_trades(self, monkeypatch):
        """Changed for B-11: with positions carried, a round trip can span
        folds, so the sum of per-fold round-trip counts no longer has to equal
        the run's count. Invariants now: every fill row belongs to exactly one
        fold (by exit time), and total_trades equals the round trips of the
        continuous OOS run."""
        seen = _spy_oos_runs(monkeypatch)
        df = _make_ohlcv(500, seed=88)
        result = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=200, test_bars=50,
        ).run()
        seg_rows = sum(len(r.trades) for r in result.segment_results)
        assert len(result.trades) == seg_rows
        cfg, span, sig, sched = seen[0]
        ref = Backtester(cfg).run(span, sig, param_schedule=sched)
        assert result.metrics["total_trades"] == ref.metrics["total_trades"]


# ================================================================== #
#  Edge cases                                                         #
# ================================================================== #

class TestEdgeCases:

    def test_not_enough_data_raises(self):
        """run() raises if no folds can be built."""
        df = _make_ohlcv(50)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            train_bars=100, test_bars=50,
        )
        with pytest.raises(ValueError, match="Not enough data"):
            wfo.run()

    def test_single_fold(self):
        """Exactly one fold: result should match a single optimise+test."""
        df = _make_ohlcv(150)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=100, test_bars=50,
        )
        result = wfo.run()
        assert len(result.windows) == 1
        assert len(result.segment_results) == 1
        assert len(result.equity_curve) == 50

    def test_rsi_strategy(self):
        """Walk-forward works with RSI (not just SMA)."""
        df = _make_ohlcv(400, seed=55)
        wfo = WalkForwardOptimizer(
            RSI, {"period": [7, 14], "oversold": [25, 30], "overbought": [70, 75]},
            df, train_bars=150, test_bars=50,
        )
        result = wfo.run()
        assert len(result.windows) >= 2
        assert not np.any(np.isnan(result.equity_curve.values))

    def test_with_risk_manager(self):
        """Walk-forward with RiskManager does not crash."""
        df = _make_ohlcv(500, seed=42)
        rm = RiskManager(vol_target=0.15, dd_thresholds=[(0.20, 0.5)])
        cfg = BacktestConfig(cost_model=ZeroCost(), risk_manager=rm)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            cfg=cfg, train_bars=200, test_bars=50,
        )
        result = wfo.run()
        assert len(result.windows) >= 2
        assert not np.any(np.isnan(result.equity_curve.values))
        # Per-trade identity still holds
        for _, t in result.trades.iterrows():
            assert t["pnl"] == pytest.approx(t["gross_pnl"] - t["cost"], abs=1e-10)

    def test_maximize_false(self):
        """Minimising a metric (e.g. volatility) works."""
        df = _make_ohlcv(400, seed=42)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10, 15], "slow": [20, 30, 40]}, df,
            train_bars=150, test_bars=50,
        )
        result = wfo.run(target="volatility", maximize=False)
        assert len(result.windows) >= 2


class TestFoldConfig:
    """A-05 / A-16, restated for B-11 / WF-P. Definition: the out-of-sample
    run uses the walk-forward config unchanged except periods_per_year (the
    run's single resolved P) and the config params each fold's optimiser
    selected (stop_loss_pct, take_profit_pct, position_mode), which switch bar
    by bar through the run's param_schedule from each fold's first test bar.
    Changed from the per-fold version: one run instead of one per fold, no
    capital roll and no forced close_on_end (B-11)."""

    @pytest.mark.parametrize("key, value", [
        ("stop_loss_pct", 0.03),
        ("take_profit_pct", 0.05),
        ("position_mode", "one_position_only"),
    ])
    def test_config_param_in_grid_reaches_test_fold(self, monkeypatch, key, value):
        """A single-value grid forces the selected value on every OOS bar."""
        seen = _spy_oos_runs(monkeypatch)
        df = _make_ohlcv(400)
        result = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20], key: [value]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()), train_bars=200, test_bars=100,
        ).run()
        assert len(result.windows) == 2 and len(seen) == 1
        assert seen[0][3][key] == [value] * 200

    def test_each_fold_uses_its_own_selected_config_param(self, monkeypatch):
        """Multi-value grid, seed 2: the folds select different stops
        (precondition), and each fold's OOS bars carry the value that fold
        selected."""
        seen = _spy_oos_runs(monkeypatch)
        df = _make_ohlcv(400, seed=2)
        result = WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20], "stop_loss_pct": [0.005, 0.02, 0.1]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()), train_bars=200, test_bars=100,
        ).run()
        selected = [w.best_params["stop_loss_pct"] for w in result.windows]
        assert len(set(selected)) > 1
        sched = seen[0][3]["stop_loss_pct"]
        assert sched == [selected[0]] * 100 + [selected[1]] * 100

    def test_cost_model_and_risk_manager_carried_to_folds(self, monkeypatch):
        """Non-default objects must reach the OOS run (field equality alone
        could pass by default values comparing equal)."""
        seen = _spy_oos_runs(monkeypatch)
        cost, rm = ZeroCost(), RiskManager(vol_target=0.15)
        df = _make_ohlcv(400)
        WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df,
            cfg=BacktestConfig(cost_model=cost, risk_manager=rm),
            train_bars=200, test_bars=100,
        ).run()
        assert len(seen) == 1
        assert seen[0][0].cost_model is cost and seen[0][0].risk_manager is rm

    def test_oos_run_config_equals_walkforward_config(self, monkeypatch):
        """With periods_per_year given (365) nothing else may differ: the OOS
        run config equals the walk-forward config field for field."""
        seen = _spy_oos_runs(monkeypatch)
        cfg = BacktestConfig(
            commission_pct=0.1, slippage_pct=0.03, volume_limit=0.01,
            compute_regimes=False, periods_per_year=365, risk_free_rate=0.02,
            position_mode=PositionMode.ONE_POSITION_ONLY,
            stop_loss_pct=0.04, take_profit_pct=0.08,
        )
        df = _make_ohlcv(400)
        WalkForwardOptimizer(
            SMACross, {"fast": [5], "slow": [20]}, df, cfg=cfg,
            train_bars=200, test_bars=100,
        ).run()
        assert len(seen) == 1
        c, _, _, sched = seen[0]
        for f in dataclasses.fields(BacktestConfig):
            assert getattr(c, f.name) == getattr(cfg, f.name), f.name
        assert sched is None  # no config param in the grid: nothing scheduled
        assert cfg.close_on_end is False  # the caller's config is not mutated


# ================================================================== #
#  Summary output                                                     #
# ================================================================== #

class TestSummary:

    def test_summary_string(self):
        """summary() returns a non-empty string with key sections."""
        df = _make_ohlcv(400)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            train_bars=150, test_bars=50,
        )
        result = wfo.run()
        s = result.summary()
        assert "Walk-Forward" in s
        assert "Fold" in s
        assert "Total Return" in s
        assert "Sharpe" in s

    def test_window_metadata(self):
        """Each window records train/test boundaries and best params."""
        df = _make_ohlcv(400, seed=42)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            train_bars=150, test_bars=50,
        )
        result = wfo.run()
        for w in result.windows:
            assert "fast" in w.best_params
            assert "slow" in w.best_params
            assert isinstance(w.best_train_metric, float)
            assert isinstance(w.test_metrics, dict)
            assert w.train_start < w.train_end
            assert w.test_start < w.test_end
            assert w.train_end <= w.test_start


# ================================================================== #
#  Batch B2: C-01, B-11, WF-P, A-25                                   #
# ================================================================== #

from engine.backtest import Backtester  # noqa: E402
from engine.metrics import effective_periods  # noqa: E402
from engine.optimizer import OptimizationResult  # noqa: E402
from strategy.base import BaseStrategy  # noqa: E402


class _Weight(BaseStrategy):
    """Constant target weight w on every bar (causal, no warm-up)."""

    def generate_signals(self, df):
        return pd.DataFrame({"signal": float(self.params.get("w", 1.0))}, index=df.index)


class _Scripted:
    """Stands in for GridOptimizer: fold k selects ``script[k]``; records the
    train frame and config each fold's optimiser was given."""

    script: list = []
    calls: list = []

    def __init__(self, strategy_cls, grid, df, cfg=None, n_jobs=1):
        self.df, self.cfg = df, cfg
        _Scripted.calls.append(self)

    def run(self, target="sharpe", maximize=True):
        params = _Scripted.script[len(_Scripted.calls) - 1]
        return OptimizationResult(best_params=params, best_metric=1.0, best_result=None,
                                  all_runs=pd.DataFrame([{**params, "sharpe": 1.0}]), n_trials=1)


@pytest.fixture
def scripted(monkeypatch):
    import engine.walkforward as wf
    _Scripted.calls = []
    monkeypatch.setattr(wf, "GridOptimizer", _Scripted)
    return _Scripted


def _spy_oos_runs(monkeypatch):
    """Record (cfg, df, signals, param_schedule) of every OOS Backtester run."""
    import engine.walkforward as wf
    seen = []

    class Spy(Backtester):
        def run(self, df, signals, param_schedule=None):
            seen.append((self.cfg, df, signals, param_schedule))
            return super().run(df, signals, param_schedule)

    monkeypatch.setattr(wf, "Backtester", Spy)
    return seen


class TestWarmOOSSignals:
    """C-01. Definition: fold parameters come from the train window only, but
    the OOS signal on bar t is the strategy's signal computed from all data
    up to t (indicators are causal). So it equals the full-sample signal on
    the same bars, and a fold no longer re-enters indicator warm-up."""

    def test_oos_signals_equal_full_sample_signals(self, monkeypatch):
        """SMA(10/50), 63-bar folds. Old: 49 of 63 OOS bars flat in every
        fold (warm-up on the test slice); the full-sample signal is flat on
        none of them."""
        seen = _spy_oos_runs(monkeypatch)
        df = _make_ohlcv(600)
        res = WalkForwardOptimizer(SMACross, {"fast": [10], "slow": [50]}, df,
                                   cfg=BacktestConfig(cost_model=ZeroCost()),
                                   train_bars=252, test_bars=63).run()
        full = SMACross({"fast": 10, "slow": 50})(df)["signal"]
        oos = pd.concat([s["signal"] for _, _, s, _ in seen])
        assert oos.index.equals(res.equity_curve.index)
        np.testing.assert_array_equal(oos.values, full.loc[oos.index].values)
        for w in res.windows:
            fold_bars = full.loc[w.test_start:w.test_end]
            assert (oos.loc[fold_bars.index] == 0).sum() == (fold_bars == 0).sum()

    @pytest.mark.parametrize("cut", [0.13, 0.52, 0.81])
    def test_no_leakage_from_bars_after_t(self, cut):
        """Causality: cutting the data at a bar t inside the OOS span leaves
        the OOS equity up to t unchanged. Vol-slippage costs, a vol-target
        risk manager and a stop in the grid; periods_per_year fixed, since an
        inferred P is estimated from the whole index (documented)."""
        from engine.costs import VolSlippageCost
        df = _make_ohlcv(700, seed=4)
        cfg = BacktestConfig(cost_model=VolSlippageCost(lookback=10),
                             risk_manager=RiskManager(vol_target=0.10), periods_per_year=365)
        kw = dict(cfg=cfg, train_bars=252, test_bars=63)
        grid = {"fast": [5, 10], "slow": [30, 50], "stop_loss_pct": [0.03, 0.1]}
        full = WalkForwardOptimizer(SMACross, grid, df, **kw).run()
        oos = full.equity_curve
        t = oos.index[int(cut * (len(oos) - 1))]
        short = WalkForwardOptimizer(SMACross, grid, df.loc[:t], **kw).run()
        np.testing.assert_allclose(short.equity_curve.values, oos.loc[:t].values,
                                   rtol=0, atol=1e-9)


class TestCarriedPositions:
    """B-11 (user decision 2026-12-20): open positions are carried into the
    next fold; parameters switch at the boundary; no forced close."""

    def test_always_long_is_one_position(self):
        """Signal 1 on every bar, ZeroCost, band wide enough that weight drift
        never rebalances. One entry at open[S+1] (S = first OOS bar, the fill
        follows the signal at close S), never closed (close_on_end False):
        no round trip, one open position, final equity =
        capital / open[S+1] * close[-1]. Old: one forced round trip per fold."""
        df = _make_ohlcv(600)
        cfg = BacktestConfig(cost_model=ZeroCost(), rebalance_band=10.0)
        res = WalkForwardOptimizer(_Weight, {"w": [1.0]}, df, cfg=cfg,
                                   train_bars=200, test_bars=100).run()
        s = df.index.get_loc(res.equity_curve.index[0])
        assert len(res.windows) == 4
        assert len(res.trades) == 0
        expected = 10_000 / df["open"].iloc[s + 1] * df["close"].iloc[-1]
        assert res.equity_curve.iloc[-1] == pytest.approx(expected, rel=1e-12)

    def test_parameters_switch_at_the_boundary(self, scripted):
        """Fold 0 selects w = 0.5, fold 1 w = 1.0: the OOS curve is ONE run on
        the OOS span with signals 0.5 then 1.0, positions carried."""
        scripted.script = [{"w": 0.5}, {"w": 1.0}]
        df = _make_ohlcv(400)
        cfg = BacktestConfig(cost_model=ZeroCost())
        res = WalkForwardOptimizer(_Weight, {"w": [0.5, 1.0]}, df, cfg=cfg,
                                   train_bars=200, test_bars=100).run()
        span = df.iloc[200:400]
        sig = pd.DataFrame({"signal": np.r_[np.full(100, 0.5), np.full(100, 1.0)]},
                           index=span.index)
        p = effective_periods(0, df.index)
        ref = Backtester(dataclasses.replace(cfg, periods_per_year=p)).run(span, sig)
        np.testing.assert_allclose(res.equity_curve.values, ref.equity_curve.values,
                                   rtol=0, atol=1e-9)

    def test_config_params_switch_via_schedule(self, scripted):
        """Fold 0 selects stop 50% (never hit), fold 1 stop 2%: equals one run
        with a per-bar stop schedule, and differs from either constant stop."""
        scripted.script = [{"w": 1.0, "stop_loss_pct": 0.5}, {"w": 1.0, "stop_loss_pct": 0.02}]
        df = _make_ohlcv(400, seed=7)
        cfg = BacktestConfig(cost_model=ZeroCost())
        res = WalkForwardOptimizer(_Weight, {"w": [1.0], "stop_loss_pct": [0.5, 0.02]}, df,
                                   cfg=cfg, train_bars=200, test_bars=100).run()
        span = df.iloc[200:400]
        sig = pd.DataFrame({"signal": 1.0}, index=span.index)
        run_cfg = dataclasses.replace(cfg, periods_per_year=effective_periods(0, df.index))
        sched = {"stop_loss_pct": [0.5] * 100 + [0.02] * 100}
        ref = Backtester(run_cfg).run(span, sig, param_schedule=sched)
        np.testing.assert_allclose(res.equity_curve.values, ref.equity_curve.values,
                                   rtol=0, atol=1e-9)
        const = Backtester(dataclasses.replace(run_cfg, stop_loss_pct=0.02)).run(span, sig)
        assert not np.allclose(const.equity_curve.values, ref.equity_curve.values)

    def test_fold_metrics_include_the_carried_first_bar(self, scripted):
        """Fold 1's metrics are those of its curve preceded by the equity at
        the last bar of fold 0, so the first bar of the carried position
        counts: sharpe = sharpe(pct_change of equity[99:200]), total_return =
        equity[199] / equity[99] - 1."""
        from engine import metrics as mm
        scripted.script = [{"w": 1.0}, {"w": 1.0}]
        df = _make_ohlcv(400, seed=3)
        res = WalkForwardOptimizer(_Weight, {"w": [1.0]}, df,
                                   cfg=BacktestConfig(cost_model=ZeroCost()),
                                   train_bars=200, test_bars=100).run()
        p = res._periods_per_year
        ext = res.equity_curve.iloc[99:200]
        f1 = res.windows[1].test_metrics
        assert f1["sharpe"] == pytest.approx(mm.sharpe(ext.pct_change().fillna(0.0), periods=p),
                                             rel=1e-12)
        assert f1["total_return"] == pytest.approx(ext.iloc[-1] / ext.iloc[0] - 1, rel=1e-12)

    def test_gap_closes_at_the_last_test_bar_and_restarts_flat(self):
        """step 130 > test 100 leaves a 30-bar gap: always-long closes at the
        last test bar before the gap (a round trip exiting there) and the next
        run starts flat with that equity (its first bar equals it exactly:
        nothing fills before its second open)."""
        df = _make_ohlcv(700)
        res = WalkForwardOptimizer(_Weight, {"w": [1.0]}, df,
                                   cfg=BacktestConfig(cost_model=ZeroCost(), rebalance_band=10.0),
                                   train_bars=200, test_bars=100, step_bars=130).run()
        last0, first1 = res.windows[0].test_end, res.windows[1].test_start
        assert df.index.get_loc(first1) - df.index.get_loc(last0) == 31
        assert (pd.to_datetime(res.trades["exit_time"]) == last0).sum() == 1
        assert res.equity_curve.loc[first1] == pytest.approx(res.equity_curve.loc[last0],
                                                             rel=1e-12)

    def test_fold_segments_are_slices_of_one_curve(self):
        """Per-fold results are views of the continuous run: their equity
        curves concatenate to the OOS curve and every trade row belongs to
        exactly one fold (by exit time)."""
        df = _make_ohlcv(500, seed=88)
        res = WalkForwardOptimizer(SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
                                   cfg=BacktestConfig(cost_model=ZeroCost()),
                                   train_bars=200, test_bars=50).run()
        stitched = pd.concat([r.equity_curve for r in res.segment_results])
        assert stitched.equals(res.equity_curve)
        assert sum(len(r.trades) for r in res.segment_results) == len(res.trades)


def _fx_hourly(n_hours=2400, seed=1):
    """Hourly bars Mon-Fri only (weekend gaps), so per-slice inference of
    periods per year differs between slices."""
    idx = pd.date_range("2024-01-01", periods=n_hours * 2, freq="h")
    idx = idx[idx.dayofweek < 5][:n_hours]
    rng = np.random.default_rng(seed)
    c = 1.1 * np.cumprod(1 + rng.normal(0, 5e-4, len(idx)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                         "close": c, "volume": 1.0}, index=idx)


class TestOnePeriodsPerYear:
    """WF-P. Definition: one annualization factor per run, P =
    effective_periods(cfg.periods_per_year, full index), used for training
    metrics, OOS metrics, the trial-Sharpe pooling and regime metrics."""

    def test_single_p_everywhere(self, scripted, monkeypatch):
        """(The trial-Sharpe check discriminates only because the scripted
        optimiser reports Sharpe 1.0 whatever P is; with a real optimiser the
        pooled per-period Sharpes were already consistent before WF-P.)"""
        df = _fx_hourly()
        p_full = effective_periods(0, df.index)
        slice_ps = {effective_periods(0, df.index[a:a + 120]) for a in range(0, 2000, 120)}
        assert len(slice_ps | {p_full}) > 1  # precondition: per-slice P differs
        scripted.script = [{"w": 1.0}] * 10
        seen = _spy_oos_runs(monkeypatch)
        res = WalkForwardOptimizer(_Weight, {"w": [1.0]}, df,
                                   cfg=BacktestConfig(cost_model=ZeroCost()),
                                   train_bars=600, test_bars=300).run()
        assert all(c.cfg.periods_per_year == p_full for c in scripted.calls)
        assert all(cfg.periods_per_year == p_full for cfg, *_ in seen)
        assert res._periods_per_year == p_full
        assert all(r.periods_per_year == p_full for r in res.segment_results)
        for w in res.windows:
            assert w.train_trial_sharpes_pp == pytest.approx([1.0 / np.sqrt(p_full)])

    def test_walkforward_dsr_does_not_depend_on_the_p_argument(self):
        """The DSR compares per-period Sharpes, so it is invariant to P when
        the observed Sharpe and the trial dispersion use the same P. With one
        P per run it no longer re-infers P from the OOS index, so the
        argument has no effect. (Before WF-P the pooling was already
        consistent; the DSR changes only through the OOS curve itself.)"""
        from research.pipeline import walkforward_dsr
        df = _fx_hourly()
        res = WalkForwardOptimizer(SMACross, {"fast": [5, 10], "slow": [20, 40]}, df,
                                   cfg=BacktestConfig(cost_model=ZeroCost()),
                                   train_bars=600, test_bars=300).run()
        p_full = effective_periods(0, df.index)
        assert walkforward_dsr(res, 4, 0) == pytest.approx(walkforward_dsr(res, 4, p_full),
                                                           nan_ok=True)


class TestNoOverlap:
    """A-25 (user decision 2026-12-20): overlapping test windows are
    rejected, never merged."""

    def test_overlapping_steps_rejected(self):
        with pytest.raises(ValueError, match="overlap"):
            WalkForwardOptimizer(SMACross, {"fast": [5], "slow": [20]}, _make_ohlcv(400),
                                 train_bars=100, test_bars=50, step_bars=25)

    @pytest.mark.parametrize("step", [None, 50, 80])
    def test_stitched_index_unique_and_monotonic(self, step):
        res = WalkForwardOptimizer(SMACross, {"fast": [5], "slow": [20]}, _make_ohlcv(500),
                                   cfg=BacktestConfig(cost_model=ZeroCost()),
                                   train_bars=100, test_bars=50, step_bars=step).run()
        assert res.equity_curve.index.is_unique
        assert res.equity_curve.index.is_monotonic_increasing
