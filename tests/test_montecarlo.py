"""Tests for Monte Carlo simulation layer."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from engine.montecarlo import (
    MonteCarloResult,
    _block_bootstrap_returns,
    _bootstrap_returns,
    _equity_from_returns,
    _max_drawdown_array,
    run_montecarlo,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_equity(n: int = 200, mu: float = 0.0005, sigma: float = 0.01,
                 capital: float = 10_000.0, seed: int = 42) -> pd.Series:
    """Synthetic equity curve via GBM returns."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(mu, sigma, size=n)
    rets[0] = 0.0
    growth = np.cumprod(1.0 + rets) * capital
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    return pd.Series(growth, index=idx)


# ---------------------------------------------------------------------------
# Bootstrap internals
# ---------------------------------------------------------------------------

class TestBootstrapReturns:

    def test_shape(self):
        rng = np.random.default_rng(0)
        ret = np.random.randn(100)
        out = _bootstrap_returns(ret, 50, rng)
        assert out.shape == (50, 100)

    def test_values_from_original(self):
        rng = np.random.default_rng(1)
        ret = np.array([0.01, -0.02, 0.03])
        out = _bootstrap_returns(ret, 500, rng)
        unique_vals = set(np.unique(out))
        assert unique_vals.issubset({0.01, -0.02, 0.03})


class TestBlockBootstrapReturns:

    def test_shape(self):
        rng = np.random.default_rng(0)
        ret = np.random.randn(100)
        out = _block_bootstrap_returns(ret, 50, block_size=10, rng=rng)
        assert out.shape == (50, 100)

    def test_blocks_are_contiguous(self):
        """Each block is a contiguous slice of the input modulo n (C-06: the
        bootstrap is circular, so a block may wrap from the end to the start;
        a wrap shows as a step of -(n-1))."""
        rng = np.random.default_rng(2)
        n = 60
        ret = np.arange(n, dtype=float)  # 0,1,...,59
        out = _block_bootstrap_returns(ret, 1, block_size=10, rng=rng)
        path = out[0]
        for b in range(n // 10):
            block = path[b * 10:(b + 1) * 10]
            diffs = np.diff(block)
            assert np.isin(diffs, [1.0, -(n - 1.0)]).all()
            assert (diffs < 0).sum() <= 1     # at most one wrap per block

    def test_block_size_larger_than_half(self):
        rng = np.random.default_rng(3)
        ret = np.random.randn(20)
        out = _block_bootstrap_returns(ret, 10, block_size=15, rng=rng)
        assert out.shape == (10, 20)


# ---------------------------------------------------------------------------
# Equity reconstruction
# ---------------------------------------------------------------------------

class TestEquityFromReturns:

    def test_known_values(self):
        rets = np.array([[0.10, -0.05, 0.02]])
        eq = _equity_from_returns(rets, 1000.0)
        expected = np.array([1100.0, 1045.0, 1065.9])
        np.testing.assert_allclose(eq[0], expected, rtol=1e-10)

    def test_zero_returns(self):
        rets = np.zeros((5, 10))
        eq = _equity_from_returns(rets, 500.0)
        np.testing.assert_array_equal(eq, np.full((5, 10), 500.0))


# ---------------------------------------------------------------------------
# Max drawdown array
# ---------------------------------------------------------------------------

class TestMaxDrawdownArray:

    def test_monotonic_up(self):
        """No drawdown on a rising path."""
        paths = np.array([[100, 110, 120, 130]])
        dd = _max_drawdown_array(paths)
        assert dd[0] == 0.0

    def test_known_drawdown(self):
        paths = np.array([[100, 120, 90, 110]])
        dd = _max_drawdown_array(paths)
        expected = (90 - 120) / 120  # -0.25
        np.testing.assert_almost_equal(dd[0], expected)

    def test_multiple_paths(self):
        paths = np.array([
            [100, 110, 100, 105],  # dd = -10/110
            [100,  80,  90,  95],  # dd = -20/100
        ])
        dd = _max_drawdown_array(paths)
        np.testing.assert_almost_equal(dd[0], -10 / 110)
        np.testing.assert_almost_equal(dd[1], -20 / 100)


# ---------------------------------------------------------------------------
# run_montecarlo integration
# ---------------------------------------------------------------------------

class TestRunMontecarlo:

    def test_basic_output_shape(self):
        eq = _make_equity(100, seed=0)
        mc = run_montecarlo(eq, n_paths=200, method="bootstrap", seed=10)
        assert mc.paths.shape == (200, 100)
        assert mc.final_returns.shape == (200,)
        assert mc.max_drawdowns.shape == (200,)

    def test_block_method(self):
        eq = _make_equity(100, seed=1)
        mc = run_montecarlo(eq, n_paths=100, method="block", block_size=10, seed=20)
        assert mc.paths.shape == (100, 100)

    def test_percentile_keys(self):
        eq = _make_equity(50, seed=2)
        mc = run_montecarlo(eq, n_paths=50, seed=30)
        assert set(mc.percentiles.keys()) == {5, 25, 50, 75, 95}
        for pct in (5, 25, 50, 75, 95):
            assert len(mc.percentiles[pct]) == 50

    def test_percentile_ordering(self):
        """5th percentile <= 50th <= 95th at every bar."""
        eq = _make_equity(100, seed=3)
        mc = run_montecarlo(eq, n_paths=500, seed=40)
        p5 = mc.percentiles[5].values
        p50 = mc.percentiles[50].values
        p95 = mc.percentiles[95].values
        assert np.all(p5 <= p50 + 1e-10)
        assert np.all(p50 <= p95 + 1e-10)

    def test_deterministic_with_seed(self):
        eq = _make_equity(80, seed=4)
        mc1 = run_montecarlo(eq, n_paths=50, seed=99)
        mc2 = run_montecarlo(eq, n_paths=50, seed=99)
        np.testing.assert_array_equal(mc1.paths, mc2.paths)

    def test_initial_capital_preserved(self):
        eq = _make_equity(60, capital=25_000.0, seed=5)
        mc = run_montecarlo(eq, n_paths=30, seed=50)
        assert mc.initial_capital == pytest.approx(25_000.0, rel=1e-6)

    def test_prob_ruin_range(self):
        eq = _make_equity(100, seed=6)
        mc = run_montecarlo(eq, n_paths=100, seed=60)
        assert 0.0 <= mc.prob_ruin <= 1.0

    def test_prob_ruin_easy_threshold(self):
        """With a -99% ruin threshold, almost no paths should hit it."""
        eq = _make_equity(100, mu=0.001, sigma=0.005, seed=7)
        mc = run_montecarlo(eq, n_paths=500, ruin_threshold=-0.99, seed=70)
        assert mc.prob_ruin < 0.05

    def test_zero_drawdown_curve_is_never_ruined(self):
        """A-01. Definition: a path is ruined when its max drawdown (<= 0) is at or
        below ruin_threshold (< 0). Rising equity has every per-bar return >= 0, so
        every resampled path is non-decreasing, max drawdown is 0 on every path,
        and prob_ruin at -50% is exactly 0."""
        eq = pd.Series(100 * 1.01 ** np.arange(200))
        mc = run_montecarlo(eq, n_paths=200, ruin_threshold=-0.5, seed=1)
        assert np.all(mc.max_drawdowns == 0.0)
        assert mc.prob_ruin == 0.0

    def test_steady_decline_is_always_ruined(self):
        """A-01. Equity falling 1%/bar for 200 bars: per-bar returns are 0 (bar 0)
        or -1%. A path reaches -50% after 69 losing draws (0.99**69 = 0.4998).
        Only one of the 200 source returns is 0, so under IID or block resampling
        a 200-bar path holds at most a few zeros and at least ~180 losses: every
        path is ruined and prob_ruin at -50% is 1.0. (Not an A-01 discriminator:
        it checks the definition at the engine, which always took the sign right.)"""
        eq = pd.Series(100 * 0.99 ** np.arange(200))
        mc = run_montecarlo(eq, n_paths=200, ruin_threshold=-0.5, seed=1)
        assert mc.prob_ruin == 1.0

    @pytest.mark.parametrize("bad", [0.5, 0.0, -1.5])
    def test_ruin_threshold_must_be_a_negative_drawdown(self, bad):
        """A-01. The engine takes a drawdown level in [-1, 0). A positive loss
        fraction (the old caller bug) made every path count as ruined; it must
        raise instead of being silently accepted."""
        eq = _make_equity(50, seed=8)
        with pytest.raises(ValueError, match="ruin_threshold"):
            run_montecarlo(eq, n_paths=10, ruin_threshold=bad, seed=1)

    def test_invalid_method(self):
        eq = _make_equity(50, seed=8)
        with pytest.raises(ValueError, match="method must be"):
            run_montecarlo(eq, method="invalid")

    def test_final_returns_match_paths(self):
        eq = _make_equity(80, seed=9)
        mc = run_montecarlo(eq, n_paths=100, seed=80)
        computed = mc.paths[:, -1] / mc.initial_capital - 1.0
        np.testing.assert_allclose(mc.final_returns, computed, rtol=1e-10)

    def test_max_drawdowns_match_paths(self):
        eq = _make_equity(80, seed=10)
        mc = run_montecarlo(eq, n_paths=100, seed=90)
        recomputed = _max_drawdown_array(mc.paths)
        np.testing.assert_allclose(mc.max_drawdowns, recomputed, rtol=1e-10)

    def test_no_nan_in_paths(self):
        eq = _make_equity(200, seed=11)
        mc = run_montecarlo(eq, n_paths=300, seed=100)
        assert not np.any(np.isnan(mc.paths))
        assert not np.any(np.isinf(mc.paths))


# ---------------------------------------------------------------------------
# MonteCarloResult methods
# ---------------------------------------------------------------------------

class TestMonteCarloResult:

    def test_summary_runs(self):
        eq = _make_equity(50, seed=12)
        mc = run_montecarlo(eq, n_paths=50, seed=110)
        text = mc.summary()
        assert "Monte Carlo" in text
        assert "Median Final Return" in text
        assert "Prob of Ruin" in text

    def test_plot_returns_figure(self):
        eq = _make_equity(50, seed=13)
        mc = run_montecarlo(eq, n_paths=30, seed=120)
        fig = mc.plot()
        assert isinstance(fig, matplotlib.figure.Figure)
        assert len(fig.axes) == 3
        plt.close(fig)

    def test_plot_save(self, tmp_path):
        eq = _make_equity(50, seed=14)
        mc = run_montecarlo(eq, n_paths=20, seed=130)
        path = str(tmp_path / "mc.png")
        fig = mc.plot(save_path=path)
        import os
        assert os.path.exists(path)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Result.montecarlo() convenience method
# ---------------------------------------------------------------------------

class TestRunMontecarloFromEquityCurve:

    def test_run_montecarlo_on_equity_curve(self):
        """run_montecarlo works directly on an equity curve."""
        eq = _make_equity(80, seed=15)
        mc = run_montecarlo(eq, n_paths=50, seed=140)
        assert isinstance(mc, MonteCarloResult)
        assert mc.paths.shape[0] == 50


# ---------------------------------------------------------------------------
# C-06: construction
# ---------------------------------------------------------------------------

class TestMonteCarloConstruction:
    """C-06. (a) every path starts at the initial capital; (c) the pool is
    the n-1 real returns (no artificial first 0); (d) the block bootstrap is
    circular, so every return is drawn equally often in expectation; (b) a
    capital-ruin probability is reported next to the drawdown ruin."""

    def _eq(self, n=100, seed=0):
        rng = np.random.default_rng(seed)
        return pd.Series(10_000 * np.cumprod(np.r_[1.0, 1 + rng.normal(0, 0.01, n - 1)]),
                         index=pd.date_range("2020-01-01", periods=n, freq="D"))

    @pytest.mark.parametrize("method", ["block", "bootstrap"])
    def test_paths_start_at_capital(self, method):
        eq = self._eq()
        mc = run_montecarlo(eq, n_paths=20, method=method, seed=0)
        assert mc.paths.shape == (20, len(eq))
        assert (mc.paths[:, 0] == 10_000).all()

    def test_pool_excludes_the_artificial_first_zero(self):
        """Equity rising 1% every bar: every real return is exactly 0.01, so
        every resampled step is 0.01 (old pool also held a 0)."""
        eq = pd.Series(10_000 * 1.01 ** np.arange(50),
                       index=pd.date_range("2020-01-01", periods=50, freq="D"))
        mc = run_montecarlo(eq, n_paths=30, method="bootstrap", seed=3)
        steps = mc.paths[:, 1:] / mc.paths[:, :-1] - 1
        np.testing.assert_allclose(steps, 0.01, rtol=1e-12)

    def test_circular_block_bootstrap_is_uniform(self):
        """Counts of each position over many draws: circular blocks give
        every position the same expected count (old: both ends under-drawn)."""
        cnt = np.zeros(10)
        rng = np.random.default_rng(0)
        out = _block_bootstrap_returns(np.arange(10.0), 4000, block_size=4, rng=rng)
        for v in out.ravel():
            cnt[int(v)] += 1
        assert cnt.min() / cnt.max() > 0.95

    def test_capital_ruin(self):
        """Capital ruin = the path's lowest equity at or below capital * (1 +
        threshold). Steady 2% decline over 40 bars: min = 0.98^39 = 0.455 of
        capital -> ruined at -0.50 (capital) and drawdown alike."""
        eq = pd.Series(10_000 * 0.98 ** np.arange(40),
                       index=pd.date_range("2020-01-01", periods=40, freq="D"))
        mc = run_montecarlo(eq, n_paths=10, method="bootstrap", seed=0, ruin_threshold=-0.5)
        assert mc.prob_capital_ruin == 1.0
        up = pd.Series(10_000 * 1.01 ** np.arange(40),
                       index=pd.date_range("2020-01-01", periods=40, freq="D"))
        assert run_montecarlo(up, n_paths=10, method="bootstrap", seed=0).prob_capital_ruin == 0.0

    def test_summary_labels_conditional_dispersion(self):
        assert "conditional" in run_montecarlo(self._eq(), n_paths=5, seed=0).summary().lower()



class TestMonteCarloReviewConditions:

    def test_wiped_out_curve_is_ruined_not_nan(self):
        """[100, 80, 60, 40, 20, 0, 0, 0, 0, 0]: returns -0.2, -0.25,
        -0.333, -0.5, -1, then 0 (0 -> 0 is no change, not NaN). Paths stay
        finite, and every path that draws the -1 return ends at 0 (capital
        ruin). Old: 0/0 made ~99% of the paths NaN and ruin ~0.7%."""
        eq = pd.Series([100, 80, 60, 40, 20, 0, 0, 0, 0, 0.0],
                       index=pd.date_range("2020-01-01", periods=10, freq="D"))
        mc = run_montecarlo(eq, n_paths=500, method="bootstrap", seed=1)
        assert np.isfinite(mc.paths).all()
        zeroed = (mc.paths[:, -1] == 0).mean()
        assert zeroed > 0.5 and mc.prob_capital_ruin >= zeroed

    def test_recovery_from_zero_raises(self):
        eq = pd.Series([100, 0, 50.0], index=pd.date_range("2020-01-01", periods=3, freq="D"))
        with pytest.raises(ValueError, match="recovers from 0"):
            run_montecarlo(eq, n_paths=5, seed=0)

    def test_capital_ruin_differs_from_drawdown_ruin(self):
        """Paths [100, 200, 100]: max DD -50% (ruin at -0.5) but never below
        capital (no capital ruin); [100, 40, 50]: DD -60% and min 40 <= 50
        (both). Drawdown ruin 2/2 = 1.0, capital ruin 1/2 = 0.5."""
        from engine.montecarlo import _max_drawdown_array, _ruin_probabilities
        paths = np.array([[100, 200, 100], [100, 40, 50.0]])
        dd, cap = _ruin_probabilities(paths, _max_drawdown_array(paths), 100.0, -0.5)
        assert (dd, cap) == (1.0, 0.5)


# ── Batch B11: F-03 streaming Monte Carlo ────────────────────────────

def _reference_mc(equity_curve, n_paths, method, block_size, ruin_threshold, seed):
    """Frozen pre-B11 implementation (all paths in memory) = the definition."""
    rng = np.random.default_rng(seed)
    eq = equity_curve.to_numpy(dtype=np.float64)
    cap = float(eq[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = eq[1:] / eq[:-1] - 1.0
    rets[(eq[:-1] == 0) & (eq[1:] == 0)] = 0.0
    n = len(rets)
    if method == "bootstrap" or block_size >= n:
        idx = rng.integers(0, n, size=(n_paths, n))
    else:
        nb = int(np.ceil(n / block_size))
        starts = rng.integers(0, n, size=(n_paths, nb))
        idx = ((starts[:, :, None] + np.arange(block_size)[None, None, :]) % n
               ).reshape(n_paths, nb * block_size)[:, :n]
    paths = np.hstack([np.full((n_paths, 1), cap), cap * np.cumprod(1 + rets[idx], axis=1)])
    peak = np.maximum.accumulate(paths, axis=1)
    dds = ((paths - peak) / peak).min(axis=1)
    return dict(paths=paths, final=paths[:, -1] / cap - 1, dds=dds,
                ruin=float((dds <= ruin_threshold).mean()),
                cap_ruin=float((paths.min(axis=1) <= cap * (1 + ruin_threshold)).mean()),
                bands={p: np.percentile(paths, p, axis=0) for p in (5, 25, 50, 75, 95)})


def _eq(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(10_000 * np.cumprod(1 + rng.normal(0.0002, 0.01, n)),
                     index=pd.date_range("2024-01-01", periods=n, freq="h"))


@pytest.mark.parametrize("method", ["bootstrap", "block"])
@pytest.mark.parametrize("n_bars,n_paths", [(300, 50), (300, 450), (5000, 120)])
def test_streaming_matches_the_reference(method, n_bars, n_paths):
    """F-03 (user decision 2026-12-21): per-path statistics are identical to
    the all-in-memory computation with the same seed (chunked draws consume
    the generator exactly like one draw); percentile bands are exact at the
    grid bars (every bar when n_bars <= the grid size); the kept paths are
    the first max_paths_kept paths at the grid bars."""
    eq = _eq(n_bars)
    ref = _reference_mc(eq, n_paths, method, 20, -0.5, seed=3)
    mc = run_montecarlo(eq, n_paths=n_paths, method=method, block_size=20, seed=3)
    np.testing.assert_array_equal(mc.final_returns, ref["final"])
    np.testing.assert_array_equal(mc.max_drawdowns, ref["dds"])
    assert mc.prob_ruin == ref["ruin"] and mc.prob_capital_ruin == ref["cap_ruin"]
    grid = mc.grid
    assert grid[0] == 0 and grid[-1] == n_bars - 1
    if n_bars <= 2000:
        np.testing.assert_array_equal(grid, np.arange(n_bars))
    else:
        assert len(grid) <= 2000
    for p in (5, 25, 50, 75, 95):
        np.testing.assert_allclose(mc.percentiles[p].values, ref["bands"][p][grid], rtol=1e-12)
        assert mc.percentiles[p].index.equals(eq.index[grid])
    keep = min(n_paths, 200)
    np.testing.assert_array_equal(mc.paths, ref["paths"][:keep, grid])


def test_streaming_memory_is_bounded():
    """1000 paths x 100k bars would need ~0.8 GB per full array (several
    arrays: ~3 GB). Streaming keeps the peak far below that."""
    import tracemalloc
    eq = _eq(100_001)
    tracemalloc.start()
    run_montecarlo(eq, n_paths=1000, method="block", seed=1)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 400e6, peak / 1e6


def test_plot_handles_grid_paths():
    mc = run_montecarlo(_eq(5000), n_paths=30, seed=2)
    fig = mc.plot()
    assert fig is not None
    plt.close(fig)


@pytest.mark.parametrize("budget", [997, 61, 1])
def test_chunked_draws_equal_one_draw(budget, monkeypatch):
    """F-03 review: force many chunks (chunk = max(1, budget // n_bars),
    including chunk sizes where m * n is odd and one path per chunk); every
    statistic, band and kept path still equals the one-draw reference."""
    import engine.montecarlo as mcmod
    monkeypatch.setattr(mcmod, "_CHUNK_ELEMENTS", budget)
    for method, bs in (("bootstrap", 20), ("block", 3), ("block", 10**6)):
        eq = _eq(301, seed=5)
        ref = _reference_mc(eq, 37, method, bs, -0.5, seed=11)
        mc = run_montecarlo(eq, n_paths=37, method=method, block_size=bs, seed=11)
        np.testing.assert_array_equal(mc.final_returns, ref["final"])
        np.testing.assert_array_equal(mc.max_drawdowns, ref["dds"])
        assert (mc.prob_ruin, mc.prob_capital_ruin) == (ref["ruin"], ref["cap_ruin"])
        for p in (5, 25, 50, 75, 95):
            np.testing.assert_array_equal(mc.percentiles[p].values, ref["bands"][p])
        np.testing.assert_array_equal(mc.paths, ref["paths"])


@pytest.mark.parametrize("kw", [{"max_grid": 1}, {"max_grid": 0}, {"max_paths_kept": -1}])
def test_grid_and_sample_sizes_are_validated(kw):
    """max_grid = 1 would drop the last bar (the service reads the last band
    value); a negative sample size is meaningless."""
    with pytest.raises(ValueError):
        run_montecarlo(_eq(50), n_paths=5, seed=0, **kw)
