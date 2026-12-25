"""Tests for GridOptimizer — correctness and edge cases."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Result
from engine.optimizer import GridOptimizer, OptimizationResult, _TopNHeap
from strategy.rsi import RSI
from strategy.sma_cross import SMACross


def _make_trending(n: int = 300) -> pd.DataFrame:
    """Trending data with noise — enough bars for SMA warmup."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    trend = 100.0 + np.arange(n, dtype=float) * 0.3
    noise = rng.normal(0, 0.5, n)
    close = trend + noise
    return pd.DataFrame(
        {
            "open": close - rng.uniform(0, 0.5, n),
            "high": close + abs(rng.standard_normal(n)),
            "low": close - abs(rng.standard_normal(n)),
            "close": close,
            "volume": rng.uniform(100, 1000, n),
        },
        index=idx,
    )


# --- basic functionality ---

def test_grid_optimizer_returns_result():
    df = _make_trending()
    grid = {"fast": [5, 10], "slow": [20, 30]}

    opt = GridOptimizer(SMACross, grid, df)
    result = opt.run(target="sharpe")

    assert isinstance(result, OptimizationResult)
    assert isinstance(result.best_params, dict)
    assert "fast" in result.best_params
    assert "slow" in result.best_params
    assert isinstance(result.best_result, Result)
    assert isinstance(result.best_metric, float)


def test_all_runs_has_correct_shape():
    df = _make_trending()
    grid = {"fast": [5, 10, 15], "slow": [20, 30]}

    opt = GridOptimizer(SMACross, grid, df)
    result = opt.run(target="sharpe")

    # 3 fast × 2 slow = 6 combinations
    assert len(result.all_runs) == 6
    assert "fast" in result.all_runs.columns
    assert "slow" in result.all_runs.columns
    assert "sharpe" in result.all_runs.columns


def test_all_runs_sorted_by_target():
    df = _make_trending()
    grid = {"fast": [5, 10], "slow": [20, 30]}

    opt = GridOptimizer(SMACross, grid, df)
    result = opt.run(target="sharpe", maximize=True)

    sharpes = result.all_runs["sharpe"].values
    assert all(sharpes[i] >= sharpes[i + 1] for i in range(len(sharpes) - 1))


def test_best_params_match_best_row():
    df = _make_trending()
    grid = {"fast": [5, 10], "slow": [20, 30]}

    opt = GridOptimizer(SMACross, grid, df)
    result = opt.run(target="sharpe")

    best_row = result.all_runs.iloc[0]
    assert result.best_params["fast"] == best_row["fast"]
    assert result.best_params["slow"] == best_row["slow"]
    assert result.best_metric == pytest.approx(best_row["sharpe"], rel=1e-6)


# --- minimize mode ---

def test_minimize_mode():
    df = _make_trending()
    grid = {"fast": [5, 10], "slow": [20, 30]}

    opt = GridOptimizer(SMACross, grid, df)
    result = opt.run(target="max_drawdown", maximize=False)

    # sorted ascending (least negative = best drawdown at top)
    dds = result.all_runs["max_drawdown"].values
    assert all(dds[i] <= dds[i + 1] for i in range(len(dds) - 1))


# --- different strategy ---

def test_works_with_rsi():
    df = _make_trending(400)
    grid = {"period": [10, 14], "oversold": [25, 30], "overbought": [70, 75]}

    opt = GridOptimizer(RSI, grid, df)
    result = opt.run(target="total_return")

    # 2 × 2 × 2 = 8 combinations
    assert len(result.all_runs) == 8
    assert "period" in result.best_params


# --- custom config ---

def test_custom_backtest_config():
    df = _make_trending()
    grid = {"fast": [5, 10], "slow": [20, 30]}
    cfg = BacktestConfig(initial_capital=50_000, commission_bps=10)

    opt = GridOptimizer(SMACross, grid, df, cfg=cfg)
    result = opt.run(target="sharpe")

    # equity should reflect the higher capital
    assert result.best_result.equity_curve.iloc[0] == pytest.approx(50_000, rel=0.01)


# --- single combination ---

def test_single_combination():
    df = _make_trending()
    grid = {"fast": [10], "slow": [30]}

    opt = GridOptimizer(SMACross, grid, df)
    result = opt.run(target="sharpe")

    assert len(result.all_runs) == 1
    assert result.best_params == {"fast": 10, "slow": 30}


# --- parallel execution ---

def test_parallel_same_result_as_serial():
    df = _make_trending()
    grid = {"fast": [5, 10, 15], "slow": [20, 30]}

    serial = GridOptimizer(SMACross, grid, df, n_jobs=1).run(target="sharpe")
    parallel = GridOptimizer(SMACross, grid, df, n_jobs=2).run(target="sharpe")

    assert serial.best_params == parallel.best_params
    assert serial.best_metric == pytest.approx(parallel.best_metric, rel=1e-6)
    assert len(serial.all_runs) == len(parallel.all_runs)


# ================================================================== #
#  Memory-safe top-N behavior                                         #
# ================================================================== #

class TestTopNHeap:
    """Unit tests for the _TopNHeap data structure."""

    def test_capacity_one_keeps_best_maximize(self):
        heap = _TopNHeap(capacity=1)
        # Push three values; only the best (highest) should survive
        heap.push(1.0, "result_a", 0, maximize=True)
        heap.push(3.0, "result_c", 2, maximize=True)
        heap.push(2.0, "result_b", 1, maximize=True)

        retained = heap.get_results_by_index()
        assert len(retained) == 1
        assert retained[2] == "result_c"  # index 2 had metric 3.0

    def test_capacity_one_keeps_best_minimize(self):
        heap = _TopNHeap(capacity=1)
        heap.push(3.0, "result_c", 2, maximize=False)
        heap.push(1.0, "result_a", 0, maximize=False)
        heap.push(2.0, "result_b", 1, maximize=False)

        retained = heap.get_results_by_index()
        assert len(retained) == 1
        assert retained[0] == "result_a"  # index 0 had metric 1.0

    def test_capacity_matches_input_keeps_all(self):
        heap = _TopNHeap(capacity=5)
        for i in range(5):
            heap.push(float(i), f"result_{i}", i, maximize=True)
        assert len(heap) == 5

    def test_capacity_larger_than_input(self):
        heap = _TopNHeap(capacity=100)
        for i in range(3):
            heap.push(float(i), f"result_{i}", i, maximize=True)
        assert len(heap) == 3

    def test_deterministic_tie_breaking(self):
        """When metrics are equal, the heap is deterministic."""
        heap = _TopNHeap(capacity=2)
        heap.push(5.0, "first", 0, maximize=True)
        heap.push(5.0, "second", 1, maximize=True)
        heap.push(5.0, "third", 2, maximize=True)

        retained = heap.get_results_by_index()
        assert len(retained) == 2
        # All sort_keys are equal (5.0). Min-heap minimum is the
        # entry with the smallest (sort_key, tie_breaker).
        # First two fill the heap: [tie=0, tie=1].
        # Third (tie=2, sort_key=5.0) tries to replace heap[0]
        # which has tie=0. Since sort_keys are equal (5.0 == 5.0),
        # the condition entry.sort_key > heap[0].sort_key is False,
        # so "third" is DISCARDED. The first two entries survive.
        assert 0 in retained  # "first"
        assert 1 in retained  # "second"

    def test_best_returns_correct_entry_maximize(self):
        heap = _TopNHeap(capacity=3)
        heap.push(1.0, "a", 0, maximize=True)
        heap.push(5.0, "e", 4, maximize=True)
        heap.push(3.0, "c", 2, maximize=True)

        best = heap.best(maximize=True)
        assert best.result == "e"
        assert best.index == 4

    def test_best_returns_correct_entry_minimize(self):
        heap = _TopNHeap(capacity=3)
        heap.push(10.0, "a", 0, maximize=False)
        heap.push(2.0, "b", 1, maximize=False)
        heap.push(5.0, "c", 2, maximize=False)

        best = heap.best(maximize=False)
        assert best.result == "b"
        assert best.index == 1

    def test_empty_heap_best_returns_none(self):
        heap = _TopNHeap(capacity=5)
        assert heap.best(maximize=True) is None

    def test_minimum_capacity_is_one(self):
        heap = _TopNHeap(capacity=0)  # should clamp to 1
        heap.push(1.0, "a", 0, maximize=True)
        heap.push(2.0, "b", 1, maximize=True)
        assert len(heap) == 1


class TestGridOptimizerMemorySafe:
    """Tests that GridOptimizer correctly limits retained Result objects."""

    def test_top_n_default_is_ten(self):
        df = _make_trending()
        opt = GridOptimizer(SMACross, {"fast": [5], "slow": [20]}, df)
        assert opt.top_n == 10

    def test_top_n_custom(self):
        df = _make_trending()
        opt = GridOptimizer(SMACross, {"fast": [5], "slow": [20]}, df, top_n=3)
        assert opt.top_n == 3

    def test_top_n_clamps_to_one(self):
        df = _make_trending()
        opt = GridOptimizer(SMACross, {"fast": [5], "slow": [20]}, df, top_n=0)
        assert opt.top_n == 1

    def test_best_result_always_available(self):
        """Even with top_n=1, best_result must be the actual best."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15, 20], "slow": [20, 30, 40, 50]}

        result = GridOptimizer(SMACross, grid, df, top_n=1).run(target="sharpe")

        assert isinstance(result.best_result, Result)
        # best_result's equity should match best_metric
        assert result.best_metric == pytest.approx(
            result.all_runs.iloc[0]["sharpe"], rel=1e-6
        )

    def test_all_runs_complete_regardless_of_top_n(self):
        """all_runs must contain ALL combinations even when top_n is small."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15], "slow": [20, 30]}

        result = GridOptimizer(SMACross, grid, df, top_n=1).run(target="sharpe")

        # 3 × 2 = 6 combinations — all present in all_runs
        assert len(result.all_runs) == 6
        assert "fast" in result.all_runs.columns
        assert "sharpe" in result.all_runs.columns

    def test_top_n_one_matches_full_best(self):
        """top_n=1 should produce identical best_params as default top_n."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15], "slow": [20, 30, 40]}

        full = GridOptimizer(SMACross, grid, df, top_n=100).run(target="sharpe")
        small = GridOptimizer(SMACross, grid, df, top_n=1).run(target="sharpe")

        assert full.best_params == small.best_params
        assert full.best_metric == pytest.approx(small.best_metric, rel=1e-6)

    def test_top_n_does_not_affect_all_runs_sort(self):
        """all_runs sort order should be identical regardless of top_n."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15], "slow": [20, 30]}

        r1 = GridOptimizer(SMACross, grid, df, top_n=1).run(target="sharpe")
        r2 = GridOptimizer(SMACross, grid, df, top_n=100).run(target="sharpe")

        pd.testing.assert_frame_equal(r1.all_runs, r2.all_runs)

    def test_minimize_with_top_n(self):
        """top_n should work correctly in minimize mode."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15], "slow": [20, 30]}

        result = GridOptimizer(SMACross, grid, df, top_n=2).run(
            target="max_drawdown", maximize=False
        )

        assert isinstance(result.best_result, Result)
        # Best drawdown (least negative) should be first row
        dds = result.all_runs["max_drawdown"].values
        assert all(dds[i] <= dds[i + 1] for i in range(len(dds) - 1))

    def test_top_n_larger_than_combos(self):
        """If top_n > total combinations, all Results should be retained."""
        df = _make_trending()
        grid = {"fast": [5, 10], "slow": [20, 30]}

        result = GridOptimizer(SMACross, grid, df, top_n=100).run(target="sharpe")

        assert len(result.all_runs) == 4
        assert isinstance(result.best_result, Result)

    def test_deflated_sharpe_with_top_n(self):
        """DSR computation should work correctly with bounded heap."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15], "slow": [20, 30, 40]}

        full = GridOptimizer(SMACross, grid, df, top_n=100).run(target="sharpe")
        small = GridOptimizer(SMACross, grid, df, top_n=1).run(target="sharpe")

        assert full.deflated_sharpe == pytest.approx(
            small.deflated_sharpe, rel=1e-6
        )

    def test_parallel_with_top_n(self):
        """Multiprocessing should produce same results with bounded heap."""
        df = _make_trending()
        grid = {"fast": [5, 10, 15], "slow": [20, 30]}

        serial = GridOptimizer(SMACross, grid, df, n_jobs=1, top_n=2).run(
            target="sharpe"
        )
        parallel = GridOptimizer(SMACross, grid, df, n_jobs=2, top_n=2).run(
            target="sharpe"
        )

        assert serial.best_params == parallel.best_params
        assert serial.best_metric == pytest.approx(parallel.best_metric, rel=1e-6)
        pd.testing.assert_frame_equal(serial.all_runs, parallel.all_runs)


# ── Batch B7: A-06 grid validation, A-18 / F-04 parallel combos ──────

def test_grid_rejects_bayesian_range_tuples():
    """A-06: (lo, hi) / (lo, hi, "float") are Bayesian ranges; a grid of
    them tested only the endpoints or the literal string "float"."""
    df = _make_trending()
    for bad in ({"fast": (5, 20), "slow": [30]}, {"fast": [5], "slow": (30.0, 60.0, "float")}):
        with pytest.raises(ValueError, match="grid"):
            GridOptimizer(SMACross, bad, df)


def test_explicit_combination_list():
    """A list of parameter dicts is an explicit grid (E-05 subsampling)."""
    df = _make_trending()
    combos = [{"fast": 5, "slow": 30}, {"fast": 10, "slow": 40}]
    r = GridOptimizer(SMACross, combos, df).run()
    assert len(r.all_runs) == 2 and r.trial_accounting.parameter_combinations_tested == 2
    assert set(r.best_params) == {"fast", "slow"}


def test_bound_combo_parallel_equals_serial():
    """A-18: a bound IndicatorComboStrategy class was not picklable, so
    n_jobs > 1 raised PicklingError. It must run and equal n_jobs = 1."""
    from indicators import RSI as RSIInd
    from indicators import SMACrossover
    from strategy.indicator_combo import IndicatorComboStrategy
    df = _make_trending()
    combo = IndicatorComboStrategy.bind([SMACrossover(), RSIInd()])
    grid = {"sma_crossover__fast": [10, 20], "sma_crossover__slow": [50], "rsi__period": [7, 14]}
    serial = GridOptimizer(combo, grid, df, n_jobs=1).run()
    parallel = GridOptimizer(combo, grid, df, n_jobs=2).run()
    cols = list(grid) + ["sharpe", "total_return"]
    pd.testing.assert_frame_equal(
        serial.all_runs[cols].sort_values(list(grid)).reset_index(drop=True),
        parallel.all_runs[cols].sort_values(list(grid)).reset_index(drop=True))


def test_bound_combo_class_pickles_round_trip():
    import pickle

    from indicators import SMACrossover
    from strategy.indicator_combo import IndicatorComboStrategy
    df = _make_trending()
    combo = IndicatorComboStrategy.bind([SMACrossover()])
    clone = pickle.loads(pickle.dumps(combo))
    p = {"sma_crossover__fast": 10, "sma_crossover__slow": 50}
    pd.testing.assert_frame_equal(clone(p)(df), combo(p)(df))
    assert clone.data_requirements == combo.data_requirements


def test_parallel_workers_get_the_frame_once(monkeypatch):
    """F-04: the pool is built with an initializer that receives the
    DataFrame, and tasks carry only parameter dicts (old: the whole
    optimizer, DataFrame included, was pickled per task)."""
    import multiprocessing as mp

    import engine.optimizer as opt_mod
    seen = {}
    real_pool = mp.Pool

    def spy_pool(*a, **k):
        seen.update(k)
        return real_pool(*a, **k)

    monkeypatch.setattr(opt_mod.mp, "Pool", spy_pool)
    df = _make_trending()
    GridOptimizer(SMACross, {"fast": [5, 10], "slow": [30, 40]}, df, n_jobs=2).run()
    assert seen.get("initializer") is opt_mod._init_worker
    assert any(isinstance(x, pd.DataFrame) for x in seen.get("initargs", ()))


def test_range_and_array_grids_are_accepted():
    import numpy as np
    df = _make_trending()
    r = GridOptimizer(SMACross, {"fast": range(5, 15, 5), "slow": np.array([30, 40])}, df).run()
    assert len(r.all_runs) == 4


# ── B7 review conditions ─────────────────────────────────────────────

from indicators import RSI as _RSIInd  # noqa: E402
from indicators import SMACrossover as _SMAInd  # noqa: E402
from indicators.base import Category as _Cat  # noqa: E402
from indicators.base import Indicator as _Ind  # noqa: E402
from strategy.indicator_combo import IndicatorComboStrategy as _Combo  # noqa: E402


class _ScaledMomentum(_Ind):
    """Instance-parameterised custom indicator (state set in __init__)."""
    name = "scaled_mom"
    category = _Cat.MOMENTUM
    param_space = {"lb": [5, 10]}

    def __init__(self, scale):
        self.scale = scale

    def generate(self, df, **params):
        lb = int(params.get("lb", 5))
        return (df["close"].pct_change(lb) * self.scale).clip(-1, 1).fillna(0.0)


_BOUND_A = _Combo.bind([_SMAInd(), _ScaledMomentum(scale=50)])


class _NegOfBound(_BOUND_A):
    """Subclass of a bound class with its own override: must pickle by
    reference, not be rebuilt as the plain bound class."""

    def generate_signals(self, df):
        out = super().generate_signals(df)
        out["signal"] = -out["signal"]
        return out


class _AddsRSI(_Combo):
    @classmethod
    def bind(cls, indicators):
        return super().bind(list(indicators) + [_RSIInd()])


@pytest.mark.parametrize("cls", [_BOUND_A, _NegOfBound], ids=["bound", "subclass_of_bound"])
def test_parallel_equals_serial_for_custom_and_subclassed_combos(cls):
    df = _make_trending()
    grid = {"sma_crossover__fast": [10, 20], "sma_crossover__slow": [50],
            "scaled_mom__lb": [5, 10]}
    s = GridOptimizer(cls, grid, df, n_jobs=1).run()
    p = GridOptimizer(cls, grid, df, n_jobs=2).run()
    keys = list(grid)
    pd.testing.assert_frame_equal(
        s.all_runs[keys + ["total_return"]].sort_values(keys).reset_index(drop=True),
        p.all_runs[keys + ["total_return"]].sort_values(keys).reset_index(drop=True))
    assert s.best_params == p.best_params


def test_pickle_rebuild_does_not_reapply_an_overridden_bind():
    import pickle
    bound = _AddsRSI.bind([_SMAInd()])
    names = [i.name for i in bound._indicators]
    assert names == ["sma_crossover", "rsi"]
    assert [i.name for i in pickle.loads(pickle.dumps(bound))._indicators] == names
    assert pickle.loads(pickle.dumps(_NegOfBound)) is _NegOfBound


@pytest.mark.parametrize("grid", [
    {"fast": {5, 10}, "slow": [30]},
    {"fast": [], "slow": [30]},
    {"fast": np.array(5), "slow": [30]},
    [{"fast": 5, "slow": 30}, {"fast": 10, "slow": 40, "stop_loss_pct": 0.5}],
], ids=["set", "empty", "0d_array", "mixed_keys"])
def test_grid_shape_errors(grid):
    with pytest.raises(ValueError):
        GridOptimizer(SMACross, grid, _make_trending())


def test_one_shot_iterables_are_materialised_once():
    """A range survives repeated use (walk-forward folds rebuild combos)."""
    opt = GridOptimizer(SMACross, {"fast": range(5, 15, 5), "slow": [30]}, _make_trending())
    assert opt._build_combinations() == opt._build_combinations()
    assert opt.param_grid["fast"] == [5, 10]
