"""Tests for engine.portfolio — portfolio weight optimisation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from engine.portfolio import (
    equal_weight,
    max_sharpe_weights,
    mean_variance_weights,
    min_variance_weights,
    portfolio_weights,
    rebalance_schedule,
    risk_parity_weights,
)

# ── Helpers ─────────────────────────────────────────────────────────

def _returns_df(n_assets: int = 3, n_bars: int = 252, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic daily returns for *n_assets*."""
    rng = np.random.RandomState(seed)
    data = rng.randn(n_bars, n_assets) * 0.01
    cols = [f"asset_{i}" for i in range(n_assets)]
    # Daily dates (B10a: max_sharpe infers bars/year from a DatetimeIndex and
    # refuses to guess for any other index).
    idx = pd.bdate_range("2024-01-01", periods=n_bars)
    return pd.DataFrame(data, columns=cols, index=idx)


def _cov_from_vols(vols: list[float], corr: float = 0.0) -> np.ndarray:
    """Build a covariance matrix from per-asset volatilities and a uniform
    pairwise correlation."""
    n = len(vols)
    v = np.array(vols)
    corr_mat = np.full((n, n), corr)
    np.fill_diagonal(corr_mat, 1.0)
    return np.outer(v, v) * corr_mat


# ── Equal weight ────────────────────────────────────────────────────

class TestEqualWeight:
    def test_uniform(self):
        w = equal_weight(4)
        assert_allclose(w, [0.25, 0.25, 0.25, 0.25])

    def test_single_asset(self):
        w = equal_weight(1)
        assert_allclose(w, [1.0])

    def test_sums_to_one(self):
        w = equal_weight(10)
        assert_allclose(w.sum(), 1.0)

    def test_invalid(self):
        with pytest.raises(ValueError):
            equal_weight(0)


# ── Minimum variance ───────────────────────────────────────────────

class TestMinVariance:
    def test_two_assets_uncorrelated(self):
        """Lower-vol asset should get more weight."""
        cov = _cov_from_vols([0.10, 0.30])
        w = min_variance_weights(cov)
        assert w[0] > w[1], "lower-vol asset should have higher weight"
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_equal_vol_uncorrelated(self):
        """Equal vols → roughly equal weights."""
        cov = _cov_from_vols([0.15, 0.15])
        w = min_variance_weights(cov)
        assert_allclose(w[0], w[1], atol=0.05)

    def test_single_asset(self):
        cov = np.array([[0.04]])
        w = min_variance_weights(cov)
        assert_allclose(w, [1.0])

    def test_non_negative(self):
        cov = _cov_from_vols([0.10, 0.20, 0.30], corr=0.3)
        w = min_variance_weights(cov)
        assert np.all(w >= -1e-10)
        assert_allclose(w.sum(), 1.0, atol=1e-6)


# ── Maximum Sharpe ──────────────────────────────────────────────────

class TestMaxSharpe:
    def test_higher_sharpe_gets_more_weight(self):
        """Asset with better risk-adjusted return gets more allocation."""
        mu = np.array([0.10, 0.02])  # asset 0 has much higher return
        cov = _cov_from_vols([0.15, 0.15])  # same vol
        w = max_sharpe_weights(mu, cov)
        assert w[0] > w[1]
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_single_asset(self):
        mu = np.array([0.05])
        cov = np.array([[0.04]])
        w = max_sharpe_weights(mu, cov)
        assert_allclose(w, [1.0])

    def test_non_negative(self):
        mu = np.array([0.08, 0.05, 0.03])
        cov = _cov_from_vols([0.15, 0.20, 0.25], corr=0.2)
        w = max_sharpe_weights(mu, cov)
        assert np.all(w >= -1e-10)


# ── Mean-variance ───────────────────────────────────────────────────

class TestMeanVariance:
    def test_achieves_target(self):
        mu = np.array([0.10, 0.04])
        cov = _cov_from_vols([0.20, 0.10])
        target = 0.06
        w = mean_variance_weights(mu, cov, target)
        achieved = w @ mu
        assert achieved >= target - 1e-6
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_single_asset(self):
        mu = np.array([0.05])
        cov = np.array([[0.04]])
        w = mean_variance_weights(mu, cov, 0.05)
        assert_allclose(w, [1.0])


# ── Risk parity ─────────────────────────────────────────────────────

class TestRiskParity:
    def test_equal_vol_gives_equal_weights(self):
        """If all assets have identical vol and zero correlation,
        risk parity should give roughly equal weights."""
        cov = _cov_from_vols([0.15, 0.15, 0.15])
        w = risk_parity_weights(cov)
        assert_allclose(w, [1 / 3, 1 / 3, 1 / 3], atol=0.05)

    def test_higher_vol_lower_weight(self):
        """Higher-vol asset gets less weight in risk parity."""
        cov = _cov_from_vols([0.10, 0.30])
        w = risk_parity_weights(cov)
        assert w[0] > w[1], "lower-vol asset should have higher weight"

    def test_single_asset(self):
        cov = np.array([[0.04]])
        w = risk_parity_weights(cov)
        assert_allclose(w, [1.0])

    def test_sums_to_one(self):
        cov = _cov_from_vols([0.10, 0.20, 0.30], corr=0.2)
        w = risk_parity_weights(cov)
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_non_negative(self):
        cov = _cov_from_vols([0.10, 0.20, 0.30], corr=0.5)
        w = risk_parity_weights(cov)
        assert np.all(w >= -1e-10)


# ── Rebalance schedule ──────────────────────────────────────────────

class TestRebalanceSchedule:
    def test_monthly(self):
        idx = pd.bdate_range("2023-01-01", periods=60)
        sched = rebalance_schedule(idx, "M")
        assert sched[0] == 0
        # Should have at least 2 months in 60 business days
        assert len(sched) >= 2
        # All indices valid
        assert all(0 <= i < len(idx) for i in sched)

    def test_quarterly(self):
        idx = pd.bdate_range("2023-01-01", periods=252)
        sched = rebalance_schedule(idx, "Q")
        assert sched[0] == 0
        assert len(sched) >= 3  # ~4 quarters in a year

    def test_yearly(self):
        idx = pd.bdate_range("2022-01-01", periods=504)
        sched = rebalance_schedule(idx, "Y")
        assert sched[0] == 0
        assert len(sched) >= 2

    def test_empty_index(self):
        idx = pd.DatetimeIndex([])
        assert rebalance_schedule(idx, "M") == []

    def test_invalid_freq(self):
        idx = pd.bdate_range("2023-01-01", periods=10)
        with pytest.raises(ValueError):
            rebalance_schedule(idx, "X")


# ── Dispatcher ──────────────────────────────────────────────────────

class TestPortfolioWeights:
    def test_equal(self):
        r = _returns_df(3)
        w = portfolio_weights(r, method="equal")
        assert_allclose(w, [1 / 3, 1 / 3, 1 / 3])

    def test_min_variance(self):
        r = _returns_df(3)
        w = portfolio_weights(r, method="min_variance")
        assert_allclose(w.sum(), 1.0, atol=1e-6)
        assert np.all(w >= -1e-10)

    def test_max_sharpe(self):
        r = _returns_df(3)
        w = portfolio_weights(r, method="max_sharpe")
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_mean_variance(self):
        r = _returns_df(2)
        mu = r.mean().values
        target = mu.mean()
        w = portfolio_weights(r, method="mean_variance", target_return=target)
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_mean_variance_requires_target(self):
        r = _returns_df(2)
        with pytest.raises(ValueError, match="target_return"):
            portfolio_weights(r, method="mean_variance")

    def test_risk_parity(self):
        r = _returns_df(3)
        w = portfolio_weights(r, method="risk_parity")
        assert_allclose(w.sum(), 1.0, atol=1e-6)

    def test_lookback(self):
        """Lookback restricts covariance estimation to trailing window."""
        rng = np.random.RandomState(99)
        # First 400 bars: asset 0 low vol, asset 1 high vol
        r1 = pd.DataFrame({
            "a": rng.randn(400) * 0.005,
            "b": rng.randn(400) * 0.05,
        })
        # Last 100 bars: reversed vol profile
        r2 = pd.DataFrame({
            "a": rng.randn(100) * 0.05,
            "b": rng.randn(100) * 0.005,
        })
        r = pd.concat([r1, r2], ignore_index=True)
        w_full = portfolio_weights(r, method="min_variance")
        w_short = portfolio_weights(r, method="min_variance", lookback=100)
        # Full history favours asset 0 (overall lower vol),
        # but last 100 bars favour asset 1
        assert w_full[0] > w_full[1]
        assert w_short[1] > w_short[0]

    def test_unknown_method(self):
        r = _returns_df(2)
        with pytest.raises(ValueError, match="Unknown method"):
            portfolio_weights(r, method="foobar")

    def test_empty_returns(self):
        r = pd.DataFrame()
        w = portfolio_weights(r, method="equal")
        assert len(w) == 0

    def test_single_asset(self):
        r = _returns_df(1)
        for method in ("equal", "min_variance", "max_sharpe", "risk_parity"):
            w = portfolio_weights(r, method=method)
            assert_allclose(w, [1.0])


# ── Batch B10a: A-29 ─────────────────────────────────────────────────

def _two_asset_returns(n=500, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"A": rng.normal(0.001, 0.01, n), "B": rng.normal(0.0005, 0.002, n)},
                        index=idx)


def test_max_sharpe_converts_the_annual_risk_free_rate():
    """A-29: Sharpe = (w'mu - rf_pp) / sqrt(w'Cov w) with per-bar means, so
    the annual rate must be per bar: rf_pp = rf / P (the engine's
    metrics.sharpe convention). Long-only tangency (both z > 0):
    w = Cov^-1 (mu - rf_pp) / sum. Old code subtracted 0.05 from per-bar
    means (~0.001): every excess ~ -0.05, giving 100% in the riskiest asset."""
    from engine.portfolio import portfolio_weights
    r = _two_asset_returns()
    mu, cov = r.mean().values, r.cov().values
    z = np.linalg.solve(cov, mu - 0.05 / 252)
    assert (z > 0).all()
    tangency = z / z.sum()
    w = portfolio_weights(r, method="max_sharpe", risk_free=0.05, periods_per_year=252)
    np.testing.assert_allclose(w, tangency, atol=1e-4)


def test_periods_per_year_inferred_from_the_index():
    """Without periods_per_year the factor is inferred from the index (as the
    engine does), never assumed to be 252."""
    from engine.metrics import infer_periods
    from engine.portfolio import portfolio_weights
    r = _two_asset_returns()
    p = infer_periods(r.index)
    w = portfolio_weights(r, method="max_sharpe", risk_free=0.05)
    np.testing.assert_allclose(
        w, portfolio_weights(r, method="max_sharpe", risk_free=0.05, periods_per_year=p),
        atol=1e-9)


@pytest.mark.parametrize("method", ["min_variance", "max_sharpe", "mean_variance",
                                    "risk_parity"])
def test_optimizer_failure_raises(method, monkeypatch):
    """A-29: SLSQP's result.success was never checked; a failed solve
    returned its last iterate as if optimal."""
    import engine.portfolio as ep
    real = ep.minimize

    def failing(*a, **k):
        res = real(*a, **k)
        res.success, res.message = False, "forced failure"
        return res

    monkeypatch.setattr(ep, "minimize", failing)
    r = _two_asset_returns()
    kw = {"target_return": float(r.mean().mean())} if method == "mean_variance" else {}
    with pytest.raises(RuntimeError, match="did not converge"):
        ep.portfolio_weights(r, method=method, **kw)


def test_annualized_stats_use_the_given_periods():
    """Portfolio stats (UI cards, frontier): return = w'mu * P, vol =
    sqrt(w'Cov w * P), Sharpe = (return - rf) / vol, with the data's P (old
    UI: hard-coded 252)."""
    from engine.portfolio import annualized_stats
    mu, cov, w = np.array([0.001, 0.002]), np.diag([1e-4, 4e-4]), np.array([0.5, 0.5])
    ret, vol, sr = annualized_stats(w, mu, cov, risk_free=0.02, periods_per_year=365)
    assert ret == pytest.approx(0.0015 * 365)
    assert vol == pytest.approx(np.sqrt(0.25e-4 + 1e-4) * np.sqrt(365))
    assert sr == pytest.approx((0.0015 * 365 - 0.02) / (np.sqrt(1.25e-4) * np.sqrt(365)))


# ── B10a review conditions (A-29) ────────────────────────────────────

@pytest.mark.parametrize("scale", [1.0, 1e-2, 1e-4, 1e-6])
def test_min_variance_matches_closed_form_at_daily_scale(scale):
    """Two assets, Cov = s * [[4, c], [c, 1]] with c = 0.5: the long-only
    minimum-variance weight is w1 = (s2^2 - c) / (s1^2 + s2^2 - 2c)
    = (1 - 0.5) / (4 + 1 - 1) = 0.125 (interior), for ANY scale s. At daily
    variance (s ~ 1e-4) SLSQP used to stop at the start point (0.5, 0.5)
    while reporting success."""
    from engine.portfolio import min_variance_weights
    cov = scale * np.array([[4.0, 0.5], [0.5, 1.0]])
    np.testing.assert_allclose(min_variance_weights(cov), [0.125, 0.875], atol=1e-4)


def test_min_variance_realistic_four_assets_beats_equal_weight():
    """Daily vols 1-3 %: the solution's variance equals the brute-force
    simplex minimum (Dirichlet sample of 200k points, tolerance 0.1 %), not
    the 1/N start point."""
    from engine.portfolio import min_variance_weights
    rng = np.random.default_rng(0)
    vols = np.array([0.01, 0.015, 0.02, 0.03])
    corr = np.array([[1, .3, .2, .1], [.3, 1, .4, .2], [.2, .4, 1, .3], [.1, .2, .3, 1]])
    cov = np.outer(vols, vols) * corr
    w = min_variance_weights(cov)
    cand = rng.dirichlet(np.ones(4), 200_000)
    best = np.min(np.einsum("ij,jk,ik->i", cand, cov, cand))
    assert w @ cov @ w <= best * 1.001
    assert w @ cov @ w < 0.9 * (np.full(4, .25) @ cov @ np.full(4, .25))


def test_mean_variance_at_daily_scale():
    """Target return above the min-variance portfolio's: the solution is the
    minimum variance on the line w'mu = target (binding constraint). Two
    assets: w1 = (target - mu2) / (mu1 - mu2) exactly."""
    from engine.portfolio import mean_variance_weights
    mu = np.array([0.001, 0.0002])
    cov = 1e-4 * np.array([[4.0, 0.5], [0.5, 1.0]])
    target = 0.0006
    w = mean_variance_weights(mu, cov, target)
    np.testing.assert_allclose(w, [0.5, 0.5], atol=1e-4)
    assert w @ mu == pytest.approx(target, abs=1e-8)


def test_zero_variance_asset_gets_all_the_weight():
    from engine.portfolio import min_variance_weights
    np.testing.assert_allclose(min_variance_weights(np.diag([1e-4, 0.0])), [0.0, 1.0],
                               atol=1e-6)


def test_hourly_crypto_index_uses_its_own_periods():
    """A 24x7 hourly index: P is inferred from it (about 8766), and the
    weights differ from those an assumed 252 would give (old code ignored P)."""
    from engine.metrics import infer_periods
    from engine.portfolio import portfolio_weights
    r = _two_asset_returns()
    r.index = pd.date_range("2024-01-01", periods=len(r), freq="h")
    p = infer_periods(r.index)
    assert p > 8000
    w = portfolio_weights(r, method="max_sharpe", risk_free=0.05)
    np.testing.assert_allclose(
        w, portfolio_weights(r, method="max_sharpe", risk_free=0.05, periods_per_year=p),
        atol=1e-9)
    w252 = portfolio_weights(r, method="max_sharpe", risk_free=0.05, periods_per_year=252)
    assert np.abs(w - w252).max() > 1e-3


def test_non_datetime_index_needs_explicit_periods():
    """No silent 252: with a RangeIndex (e.g. dates that did not parse) and no
    periods_per_year, max_sharpe raises."""
    from engine.portfolio import portfolio_weights
    r = _two_asset_returns().reset_index(drop=True)
    with pytest.raises(ValueError, match="periods_per_year"):
        portfolio_weights(r, method="max_sharpe", risk_free=0.05)
    portfolio_weights(r, method="max_sharpe", risk_free=0.05, periods_per_year=252)
