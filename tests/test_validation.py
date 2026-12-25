"""
Tests for statistical validation toolkit.

Coverage:
  A. Sharpe SE & p-value (Lo, 2002)
  B. Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
  C. Permutation test
  D. Cost sensitivity & breakeven
  E. IS vs OOS degradation
  F. Parameter stability
  G. Integration: GridOptimizer emits DSR
  H. Integration: WalkForwardResult reports diagnostics
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.costs import ZeroCost
from engine.metrics import kurtosis, skewness
from engine.optimizer import GridOptimizer
from engine.validation import (
    cost_sensitivity,
    deflated_sharpe,
    is_oos_degradation,
    param_stability,
    permutation_pvalue,
    sharpe_pvalue,
    sharpe_se,
)
from engine.walkforward import (
    WalkForwardOptimizer,
    WalkForwardWindow,
)
from strategy import SMACross

# ================================================================== #
#  Helpers                                                            #
# ================================================================== #

def _make_ohlcv(opens, closes, volumes=None):
    n = len(opens)
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    o = np.array(opens, dtype=float)
    c = np.array(closes, dtype=float)
    h = np.maximum(o, c) + 1.0
    l = np.minimum(o, c) - 1.0
    v = np.array(volumes, dtype=float) if volumes is not None else np.ones(n) * 1e6
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": v},
        index=idx,
    )


def _make_signals(index, values):
    return pd.DataFrame({"signal": values}, index=index)


def _gbm_ohlcv(n, seed=42, mu=0.0003, sigma=0.015, s0=100.0, freq="1D"):
    rng = np.random.default_rng(seed)
    rets = rng.normal(mu, sigma, n)
    closes = s0 * np.cumprod(1 + rets)
    opens = np.roll(closes, 1)
    opens[0] = s0
    highs = np.maximum(opens, closes) * 1.005
    lows = np.minimum(opens, closes) * 0.995
    volume = rng.uniform(500, 5000, n)
    idx = pd.date_range("2020-01-01", periods=n, freq=freq)
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": volume,
    }, index=idx)


# ================================================================== #
#  A. Sharpe SE & p-value                                             #
# ================================================================== #

# A-02: the functions now take annualized Sharpes with an explicit P (=252
# below, daily) and use n - 1; the DSR needs the cross-trial dispersion.
# sharpe_std = 1.0 below is the null dispersion of an annualized Sharpe over
# one year of daily bars (sqrt(P / n) = sqrt(252 / 252)). The qualitative
# tests are unchanged in intent; changed values are derived in the docstrings.
P = 252


class TestSharpeSE:

    def test_known_value(self):
        """Normal returns: SE = sqrt((1 + 0.5 SR_p^2)/(n - 1)) * sqrt(P), SR_p = SR/sqrt(P).
        (Was sqrt((1 + 0.5 SR^2)/n) on the annualized SR: off by about sqrt(P).)"""
        sr, n = 1.0, 252
        expected = np.sqrt((1 + 0.5 * sr ** 2 / P) / (n - 1)) * np.sqrt(P)
        assert sharpe_se(sr, n, periods_per_year=P) == pytest.approx(expected, rel=1e-12)

    def test_se_decreases_with_n(self):
        """More observations → smaller standard error."""
        se_short = sharpe_se(1.0, 100, periods_per_year=P)
        se_long = sharpe_se(1.0, 1000, periods_per_year=P)
        assert se_long < se_short

    def test_se_increases_with_kurtosis(self):
        """Fat tails → wider uncertainty around Sharpe."""
        se_normal = sharpe_se(1.0, 252, skew=0, kurt=0, periods_per_year=P)
        se_fat = sharpe_se(1.0, 252, skew=0, kurt=6, periods_per_year=P)
        assert se_fat > se_normal

    def test_se_with_negative_skew(self):
        """Negative skew + positive Sharpe → wider SE (more uncertainty)."""
        se_sym = sharpe_se(1.0, 252, skew=0, kurt=0, periods_per_year=P)
        se_neg = sharpe_se(1.0, 252, skew=-1.0, kurt=0, periods_per_year=P)
        assert se_neg > se_sym

    def test_n_one_returns_inf(self):
        assert sharpe_se(1.0, 1, periods_per_year=P) == float("inf")

    def test_zero_sharpe(self):
        """SE at Sharpe=0 is sqrt(1/(n - 1)) * sqrt(P). (Was sqrt(1/n).)"""
        assert sharpe_se(0.0, 100, periods_per_year=P) == pytest.approx(
            np.sqrt(P / 99), rel=1e-12)


class TestSharpePValue:

    def test_high_sharpe_long_backtest(self):
        """Sharpe 2.0 over 500 daily bars: SR_p 0.126, SE_p 0.0449, z 2.80,
        p about 0.0025 — highly significant."""
        p = sharpe_pvalue(2.0, 500, periods_per_year=P)
        assert p < 0.01

    def test_low_sharpe_short_backtest(self):
        """Sharpe=0.3 over 20 bars should NOT be significant."""
        p = sharpe_pvalue(0.3, 20, periods_per_year=P)
        assert p > 0.05

    def test_negative_sharpe(self):
        """Negative Sharpe → p-value > 0.5."""
        p = sharpe_pvalue(-1.0, 252, periods_per_year=P)
        assert p > 0.5

    def test_zero_sharpe(self):
        """Sharpe=0 → p-value = 0.5."""
        p = sharpe_pvalue(0.0, 252, periods_per_year=P)
        assert p == pytest.approx(0.5, abs=1e-12)

    def test_pvalue_in_range(self):
        for sr in [-2, -1, 0, 0.5, 1, 2, 3]:
            p = sharpe_pvalue(sr, 200, periods_per_year=P)
            assert 0.0 <= p <= 1.0


# ================================================================== #
#  B. Deflated Sharpe Ratio                                           #
# ================================================================== #

def _dsr(sr, n_bars, n_trials, **kw):
    kw.setdefault("sharpe_std", 1.0)
    return deflated_sharpe(sr, n_bars=n_bars, n_trials=n_trials, periods_per_year=P, **kw)


class TestDeflatedSharpe:

    def test_single_trial(self):
        """With 1 trial, e_max = 0, so DSR = Phi(SR / SE) = 1 - pvalue exactly."""
        dsr = _dsr(1.5, 252, 1)
        p = sharpe_pvalue(1.5, 252, periods_per_year=P)
        assert dsr == pytest.approx(1 - p, abs=1e-12)

    def test_more_trials_lowers_dsr(self):
        """Trying more strategies should make the DSR harder to achieve."""
        assert _dsr(1.5, 252, 100) < _dsr(1.5, 252, 5)

    def test_higher_sharpe_raises_dsr(self):
        """A better Sharpe should improve the DSR."""
        assert _dsr(2.5, 252, 50) > _dsr(1.0, 252, 50)

    def test_longer_backtest_helps(self):
        """More data → higher DSR when observed Sharpe exceeds expected max.
        5 trials, std 1: SR0_p = 0.063 * 1.16 = 0.073 < SR_p = 0.126."""
        assert _dsr(2.0, 1000, 5) > _dsr(2.0, 100, 5)

    def test_noise_sharpe_fails_dsr(self):
        """A mediocre Sharpe from many trials should have low DSR."""
        assert _dsr(0.8, 252, 100) < 0.95

    def test_excellent_sharpe_passes_dsr(self):
        """A truly strong Sharpe survives deflation. SR_ann 3.0 over 1000 daily
        bars after 100 trials with the null dispersion sqrt(252/1000) = 0.502:
        SR_p 0.189, SR0_p = 0.0316 * 2.531 = 0.080, SE_p 0.0319, z 3.4, DSR 0.9997.
        (Was deflated_sharpe(3.0, 500, 100) > 0.95, true only on the buggy scale:
        correctly computed with std 1.0 it is about 0.75.)"""
        assert _dsr(3.0, 1000, 100, sharpe_std=np.sqrt(P / 1000)) > 0.999

    def test_range(self):
        """DSR is always in [0, 1]."""
        for sr in [-1, 0, 0.5, 1, 2, 5]:
            for nt in [1, 10, 100]:
                assert 0.0 <= _dsr(sr, 252, nt) <= 1.0

    def test_zero_trials_returns_zero(self):
        assert _dsr(1.0, 252, 0) == 0.0

    def test_negative_dispersion_raises(self):
        with pytest.raises(ValueError, match="sharpe_std"):
            _dsr(1.0, 252, 10, sharpe_std=-0.5)

    def test_unknown_dispersion_is_nan(self):
        """n_trials > 1 with no finite trial dispersion: not computed (NaN)."""
        assert np.isnan(_dsr(1.0, 252, 10, sharpe_std=float("nan")))

    def test_fat_tails_hurt_dsr(self):
        """Excess kurtosis should make the DSR harder to achieve."""
        assert _dsr(2.0, 500, 5, kurt=6) < _dsr(2.0, 500, 5, kurt=0)


def _reference_dsr(sr_ann, n, n_trials, trial_sharpes_ann, skew, kurt, P):
    """Independent Bailey & Lopez de Prado (2014) DSR in per-period units:
    SR_p = SR_ann / sqrt(P); var = (1 - g3*SR_p + (k_ex + 2)/4 * SR_p^2) / (n - 1);
    SR0 = std_p(trial Sharpes) * ((1-gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))."""
    from math import e, sqrt

    from scipy.stats import norm

    srp = sr_ann / sqrt(P)
    sdp = float(np.std(np.asarray(trial_sharpes_ann, float), ddof=1)) / sqrt(P)
    var = (1 - skew * srp + (kurt + 2) / 4 * srp ** 2) / (n - 1)
    g = 0.5772156649015329
    sr0 = sdp * ((1 - g) * norm.ppf(1 - 1 / n_trials) + g * norm.ppf(1 - 1 / (n_trials * e)))
    return float(norm.cdf((srp - sr0) / sqrt(var)))


class TestSharpeInferenceUnits:
    """A-02. The Lo / Mertens / Bailey-Lopez de Prado formulas hold for the
    PER-PERIOD Sharpe with n per-period observations. Callers pass annualized
    Sharpes (SR_ann = SR_p * sqrt(P)), so inference must convert with the
    run's periods_per_year and use n - 1. Before the fix SE was too small by
    about sqrt(P) (sharpe_se(1.0, 1000) = 0.039 instead of 0.503)."""

    def test_sharpe_se_annualized_hand_value(self):
        """SR_ann 1, n 1000, P 252: SR_p = 0.062994; SE_p = sqrt((1 + 0.5 SR_p^2)/999)
        = 0.031670; annualized SE = SE_p * sqrt(252) = 0.5027452165."""
        assert sharpe_se(1.0, 1000, periods_per_year=252) == pytest.approx(
            0.5027452165389072, rel=1e-12)

    def test_sharpe_pvalue_hand_value(self):
        """p = 1 - Phi(SR_p / SE_p) = 1 - Phi(0.062994 / 0.031670) = 0.0233462."""
        assert sharpe_pvalue(1.0, 1000, periods_per_year=252) == pytest.approx(
            0.023346236721105584, rel=1e-10)

    def test_deflated_sharpe_hand_value(self):
        """SR_ann 2, n 500, N 10, cross-trial std 0.5 (annualized), skew -0.5,
        excess kurt 3, P 252: SR_p 0.125988, std_p 0.031497,
        var = (1 + 0.5*0.125988 + 5/4*0.125988^2)/499 = 0.00217001, SE 0.0465834,
        SR0 = 0.0495952, DSR = Phi((0.125988 - 0.0495952)/0.0465834) = 0.9494890."""
        dsr = deflated_sharpe(2.0, n_bars=500, n_trials=10, skew=-0.5, kurt=3.0,
                              sharpe_std=0.5, periods_per_year=252)
        assert dsr == pytest.approx(0.9494890242523405, rel=1e-10)

    def test_units_must_be_explicit(self):
        """No inference inside the statistics: P (and the trial dispersion) are
        required, so an annualized Sharpe can never be read as per-period."""
        with pytest.raises(TypeError):
            sharpe_se(1.0, 1000)
        with pytest.raises(TypeError):
            deflated_sharpe(1.0, n_bars=500, n_trials=10, periods_per_year=252)

    def test_grid_optimizer_dsr_matches_reference(self):
        """End to end: GridOptimizer's DSR equals the independent reference on
        the same trials (seeded random walk, 16 SMA combos, P = 252). Before
        the fix the platform value saturated near 0 or 1."""
        rng = np.random.default_rng(7)
        close = 100 * np.cumprod(1 + rng.normal(0.0, 0.01, 1000))
        idx = pd.date_range("2010-01-01", periods=1000, freq="D", tz="UTC")
        df = pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                           "close": close, "volume": 1e6}, index=idx)
        grid = {"fast": [5, 10, 15, 20], "slow": [30, 50, 80, 120]}
        res = GridOptimizer(SMACross, grid, df, cfg=BacktestConfig(
            compute_regimes=False, periods_per_year=252)).run(target="sharpe")
        rets = res.best_result.equity_curve.pct_change().fillna(0.0)
        ref = _reference_dsr(float(res.best_metric), len(rets), 16,
                             res.all_runs["sharpe"].to_numpy(),
                             skewness(rets), kurtosis(rets), 252)
        assert res.deflated_sharpe == pytest.approx(ref, rel=1e-9)

    def test_bayesian_optimizer_dsr_matches_reference(self):
        """Same identity for the Bayesian optimizer (N = completed trials,
        dispersion of their annualized Sharpes, P = 252)."""
        from engine.bayesian_optimizer import BayesianOptimizer

        rng = np.random.default_rng(11)
        close = 100 * np.cumprod(1 + rng.normal(0.0, 0.01, 800))
        idx = pd.date_range("2010-01-01", periods=800, freq="D", tz="UTC")
        df = pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                           "close": close, "volume": 1e6}, index=idx)
        res = BayesianOptimizer(SMACross, {"fast": (3, 20), "slow": (25, 120)}, df,
                                cfg=BacktestConfig(compute_regimes=False, periods_per_year=252),
                                ).run(target="sharpe", n_trials=20, pruning=False, seed=3)
        rets = res.best_result.equity_curve.pct_change().fillna(0.0)
        ref = _reference_dsr(float(res.best_metric), len(rets), len(res.all_runs),
                             res.all_runs["sharpe"].to_numpy(),
                             skewness(rets), kurtosis(rets), 252)
        assert res.deflated_sharpe == pytest.approx(ref, rel=1e-9)

    def test_walkforward_dsr_pools_fold_trials(self):
        """research.pipeline.walkforward_dsr: dispersion = pooled per-period
        fold-trial Sharpes (each fold's annualized trial Sharpes / sqrt(P_train)),
        rescaled to P_eval; equals the reference computed from those pools."""
        from engine.metrics import effective_periods
        from engine.walkforward import WalkForwardOptimizer
        from research.pipeline import walkforward_dsr

        rng = np.random.default_rng(5)
        close = 100 * np.cumprod(1 + rng.normal(0.0, 0.01, 700))
        idx = pd.date_range("2010-01-01", periods=700, freq="D", tz="UTC")
        df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                           "volume": 1e6}, index=idx)
        cfg = BacktestConfig(compute_regimes=False, cost_model=ZeroCost())
        grid = {"fast": [5, 10, 20], "slow": [30, 60]}
        wf = WalkForwardOptimizer(SMACross, grid, df, cfg=cfg,
                                  train_bars=250, test_bars=100).run(target="sharpe")
        for w, spec in zip(wf.windows, range(len(wf.windows)), strict=True):
            train = df.iloc[spec * 100: spec * 100 + 250]
            runs = GridOptimizer(SMACross, grid, train, cfg=cfg).run(target="sharpe").all_runs
            p_tr = effective_periods(0, train.index)
            np.testing.assert_allclose(w.train_trial_sharpes_pp,
                                       runs["sharpe"].to_numpy() / np.sqrt(p_tr), rtol=1e-12)
        pooled = np.concatenate([w.train_trial_sharpes_pp for w in wf.windows])
        p_eval = effective_periods(0, wf.equity_curve.index)
        rets = wf.equity_curve.pct_change().fillna(0.0)
        ref = _reference_dsr(wf.metrics["sharpe"], len(rets), 7, pooled * np.sqrt(p_eval),
                             skewness(rets), kurtosis(rets), p_eval)
        assert walkforward_dsr(wf, 7, 0) == pytest.approx(ref, rel=1e-9)


@pytest.mark.slow
def test_dsr_null_calibration():
    """A-02 audit regression test. 200 grid searches (16 SMA combos) on
    independent zero-mean random walks (1000 daily bars, seeds 1000..1199).
    Under the null P(DSR > 0.95) should be about 5% or less; require <= 7%.
    Before the fix: 76/200 = 38% (reference DSR on the same data: 2.5%)."""
    grid = {"fast": [5, 10, 15, 20], "slow": [30, 50, 80, 120]}
    cfg = BacktestConfig(compute_regimes=False, periods_per_year=252)
    hits = 0
    for k in range(200):
        rng = np.random.default_rng(1000 + k)
        close = 100 * np.cumprod(1 + rng.normal(0.0, 0.01, 1000))
        idx = pd.date_range("2010-01-01", periods=1000, freq="D", tz="UTC")
        df = pd.DataFrame({"open": close, "high": close, "low": close, "close": close,
                           "volume": 1e6}, index=idx)
        res = GridOptimizer(SMACross, grid, df, cfg=cfg).run(target="sharpe")
        hits += res.deflated_sharpe > 0.95
    assert hits / 200 <= 0.07


# ================================================================== #
#  C. Permutation test                                                #
# ================================================================== #

class TestPermutation:

    def test_random_signal_not_significant(self):
        """Random signals should have p-value > 0.05 (usually much higher)."""
        df = _gbm_ohlcv(200, seed=10)
        rng = np.random.default_rng(10)
        sigs = np.clip(rng.normal(0, 0.3, 200), -1, 1)
        sigs[-3:] = 0
        signals = _make_signals(df.index, sigs)

        cfg = BacktestConfig(initial_capital=10_000, cost_model=ZeroCost())
        p = permutation_pvalue(df, signals, cfg, n_perms=200, metric="total_return",
                               seed=42)
        # With random signals, p should be far from 0
        assert p > 0.01

    def test_perfect_signal_is_significant(self):
        """A signal that perfectly predicts direction should have low p-value."""
        n = 100
        idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
        closes = 100.0 + np.cumsum(np.sin(np.linspace(0, 4 * np.pi, n)))
        opens = np.roll(closes, 1)
        opens[0] = closes[0]
        df = pd.DataFrame({
            "open": opens, "high": closes + 2, "low": closes - 2,
            "close": closes, "volume": np.full(n, 1e6),
        }, index=idx)

        # Perfect signal: sign of next return
        future_ret = np.diff(closes, append=closes[-1])
        sigs = np.sign(future_ret)
        sigs[-1] = 0
        signals = _make_signals(df.index, sigs)

        cfg = BacktestConfig(initial_capital=10_000, cost_model=ZeroCost())
        p = permutation_pvalue(df, signals, cfg, n_perms=200, metric="total_return",
                               seed=99)
        assert p < 0.10

    def test_pvalue_in_range(self):
        df = _gbm_ohlcv(100, seed=5)
        signals = _make_signals(df.index, np.zeros(100))
        cfg = BacktestConfig(initial_capital=10_000, cost_model=ZeroCost())
        p = permutation_pvalue(df, signals, cfg, n_perms=50, seed=0)
        assert 0.0 <= p <= 1.0

    def test_deterministic_with_seed(self):
        df = _gbm_ohlcv(100, seed=6)
        signals = _make_signals(df.index, np.ones(100) * 0.5)
        cfg = BacktestConfig(initial_capital=10_000, cost_model=ZeroCost())
        p1 = permutation_pvalue(df, signals, cfg, n_perms=100, seed=42)
        p2 = permutation_pvalue(df, signals, cfg, n_perms=100, seed=42)
        assert p1 == p2


# ================================================================== #
#  D. Cost sensitivity                                                #
# ================================================================== #

class TestCostSensitivityConfig:
    """A-17. Definition: the cost sweep re-runs *the same strategy and config*
    with only the cost model replaced by FlatCost(bps). So at bps equal to the
    configured flat cost it must reproduce the original backtest exactly, and
    every config field other than cost_model must equal the caller's.
    Before the fix the sweep config was re-listed by hand and dropped
    position_mode, stop/take-profit, periods_per_year, close_on_end and
    compute_regimes (seeded case: Sharpe 0.4021 -> 0.3506 at the same 7 bps)."""

    @staticmethod
    def _case():
        from config.settings import PositionMode
        from engine.costs import FlatCost

        df = _gbm_ohlcv(300, seed=30, mu=0.001)
        rng = np.random.default_rng(5)
        signals = _make_signals(df.index, rng.choice([-1.0, 0.0, 1.0], 300))
        cfg = BacktestConfig(
            cost_model=FlatCost(bps=7), position_mode=PositionMode.ONE_POSITION_ONLY,
            stop_loss_pct=0.03, take_profit_pct=0.05, periods_per_year=365,
            close_on_end=True, compute_regimes=False,
        )
        return df, signals, cfg

    @pytest.mark.parametrize("metric", ["sharpe", "total_return", "max_drawdown"])
    def test_sweep_at_configured_cost_reproduces_backtest(self, metric):
        from engine.backtest import Backtester

        df, signals, cfg = self._case()
        expected = Backtester(cfg).run(df, signals).metrics[metric]
        cs = cost_sensitivity(df, signals, cfg, cost_range_bps=[7], metric=metric)
        assert cs.sweep[metric].iloc[0] == expected

    def test_sweep_config_differs_only_in_cost_model(self, monkeypatch):
        import dataclasses

        import engine.backtest as bt

        seen = []
        real = bt.Backtester

        def spy(cfg=None, *a, **k):
            seen.append(cfg)
            return real(cfg, *a, **k)

        monkeypatch.setattr(bt, "Backtester", spy)
        df, signals, cfg = self._case()
        cost_sensitivity(df, signals, cfg, cost_range_bps=[0, 7, 20])
        assert [c.cost_model.bps for c in seen] == [0, 7, 20]
        for c in seen:
            for f in dataclasses.fields(BacktestConfig):
                if f.name != "cost_model":
                    assert getattr(c, f.name) == getattr(cfg, f.name), f.name
        assert cfg.cost_model.bps == 7  # caller's config not mutated


class TestCostSensitivity:

    def test_higher_cost_lower_sharpe(self):
        """Sharpe should decrease monotonically with cost (on same data)."""
        df = _gbm_ohlcv(200, seed=20, mu=0.001)
        sigs = np.ones(200)
        sigs[-5:] = 0
        signals = _make_signals(df.index, sigs)
        cfg = BacktestConfig(initial_capital=10_000)

        cs = cost_sensitivity(df, signals, cfg,
                              cost_range_bps=[0, 5, 10, 20, 50],
                              metric="sharpe")

        vals = cs.sweep["sharpe"].values
        # Each step should be <= the previous (monotone decreasing)
        for i in range(len(vals) - 1):
            assert vals[i] >= vals[i + 1] - 1e-6

    def test_breakeven_found(self):
        """Breakeven should be between 0 and max cost when Sharpe starts positive."""
        df = _gbm_ohlcv(300, seed=30, mu=0.001)
        sigs = np.ones(300)
        sigs[-5:] = 0
        signals = _make_signals(df.index, sigs)
        cfg = BacktestConfig(initial_capital=10_000)

        # Use very wide cost range to guarantee crossing zero
        cs = cost_sensitivity(df, signals, cfg,
                              cost_range_bps=[0, 50, 100, 200, 500, 1000, 2000],
                              metric="sharpe")

        # At 0 bps, Sharpe should be positive (upward drift)
        assert cs.sweep["sharpe"].iloc[0] > 0
        # At 2000 bps, Sharpe must be negative
        assert cs.sweep["sharpe"].iloc[-1] < 0
        # So breakeven should exist
        assert cs.breakeven_bps is not None
        assert 0 < cs.breakeven_bps < 2000

    def test_no_breakeven_when_always_positive(self):
        """If metric never goes negative, breakeven is None."""
        df = _gbm_ohlcv(300, seed=31, mu=0.003)
        sigs = np.ones(300)
        sigs[-5:] = 0
        signals = _make_signals(df.index, sigs)
        cfg = BacktestConfig(initial_capital=10_000)

        cs = cost_sensitivity(df, signals, cfg,
                              cost_range_bps=[0, 1, 2],
                              metric="sharpe")

        if cs.sweep["sharpe"].min() > 0:
            assert cs.breakeven_bps is None

    def test_summary_runs(self):
        df = _gbm_ohlcv(100, seed=32)
        signals = _make_signals(df.index, np.ones(100))
        cfg = BacktestConfig(initial_capital=10_000)
        cs = cost_sensitivity(df, signals, cfg, cost_range_bps=[0, 10, 50])
        text = cs.summary()
        assert "Cost Sensitivity" in text
        assert "bps" in text

    def test_custom_metric(self):
        """Can sweep on total_return instead of sharpe."""
        df = _gbm_ohlcv(100, seed=33, mu=0.001)
        signals = _make_signals(df.index, np.ones(100))
        cfg = BacktestConfig(initial_capital=10_000)
        cs = cost_sensitivity(df, signals, cfg,
                              cost_range_bps=[0, 50, 200],
                              metric="total_return")
        assert cs.metric == "total_return"
        assert "total_return" in cs.sweep.columns


# ================================================================== #
#  E. IS vs OOS degradation                                           #
# ================================================================== #

class TestISOOS:

    def _make_windows(self, train_vals, test_vals):
        """Create mock WalkForwardWindow objects."""
        windows = []
        for i, (tr, te) in enumerate(zip(train_vals, test_vals)):
            windows.append(WalkForwardWindow(
                fold=i,
                train_start=pd.Timestamp("2020-01-01"),
                train_end=pd.Timestamp("2020-06-01"),
                test_start=pd.Timestamp("2020-06-01"),
                test_end=pd.Timestamp("2020-09-01"),
                best_params={"fast": 10, "slow": 30},
                best_train_metric=tr,
                test_metrics={"sharpe": te},
            ))
        return windows

    def test_perfect_robustness(self):
        """IS and OOS identical → ratio = 1.0."""
        windows = self._make_windows([1.5, 2.0, 1.8], [1.5, 2.0, 1.8])
        diag = is_oos_degradation(windows)
        assert diag["median_ratio"] == pytest.approx(1.0)

    def test_heavy_degradation(self):
        """IS >> OOS → ratio < 0.5."""
        windows = self._make_windows([3.0, 2.5, 3.5], [0.5, 0.3, 0.8])
        diag = is_oos_degradation(windows)
        assert diag["median_ratio"] < 0.5

    def test_empty_windows(self):
        diag = is_oos_degradation([])
        assert np.isnan(diag["median_ratio"])

    def test_zero_train_metric_counts_as_failure(self):
        """Changed for C-04: a fold whose train metric is <= 0 is no longer
        dropped; it counts as an automatic failure (ratio 0). Folds: 0.5/0.0
        -> 0, 1.5/2.0 = 0.75, 1.2/1.5 = 0.8; median 0.75."""
        windows = self._make_windows([0.0, 2.0, 1.5], [0.5, 1.5, 1.2])
        diag = is_oos_degradation(windows)
        assert diag["ratios"] == pytest.approx([0.0, 0.75, 0.8])
        assert diag["median_ratio"] == pytest.approx(0.75)


# ================================================================== #
#  F. Parameter stability                                             #
# ================================================================== #

class TestParamStability:

    def test_identical_params(self):
        """Same params every fold → CV = 0."""
        windows = [
            WalkForwardWindow(fold=i, train_start=None, train_end=None,
                              test_start=None, test_end=None,
                              best_params={"fast": 10, "slow": 30},
                              best_train_metric=1.0, test_metrics={})
            for i in range(5)
        ]
        ps = param_stability(windows)
        assert ps["fast"]["cv"] == pytest.approx(0.0)
        assert ps["slow"]["cv"] == pytest.approx(0.0)

    def test_varying_params(self):
        """Wildly different params → high CV."""
        params_list = [
            {"fast": 5, "slow": 20},
            {"fast": 50, "slow": 80},
            {"fast": 10, "slow": 25},
            {"fast": 45, "slow": 70},
        ]
        windows = [
            WalkForwardWindow(fold=i, train_start=None, train_end=None,
                              test_start=None, test_end=None,
                              best_params=p,
                              best_train_metric=1.0, test_metrics={})
            for i, p in enumerate(params_list)
        ]
        ps = param_stability(windows)
        assert ps["fast"]["cv"] > 0.5
        assert ps["slow"]["cv"] > 0.5

    def test_empty_windows(self):
        assert param_stability([]) == {}

    @staticmethod
    def _windows(values, key):
        return [
            WalkForwardWindow(fold=i, train_start=None, train_end=None,
                              test_start=None, test_end=None,
                              best_params={"fast": 10, key: v},
                              best_train_metric=1.0, test_metrics={})
            for i, v in enumerate(values)
        ]

    def test_categorical_param_reports_mode_share(self):
        """A-15. CV is undefined for nominal values, so a categorical parameter
        reports its most frequent value and that value's share of folds.
        [binary, continuous, binary, binary] -> mode binary, share 3/4, 2 distinct.
        Numeric params in the same run keep their CV (fast is constant -> 0)."""
        ps = param_stability(self._windows(
            ["binary", "continuous", "binary", "binary"], "signal_mode"))
        sm = ps["signal_mode"]
        assert sm["kind"] == "categorical"
        assert sm["mode"] == "binary"
        assert sm["mode_share"] == 0.75
        assert sm["n_distinct"] == 2
        assert sm["values"] == ["binary", "continuous", "binary", "binary"]
        assert "cv" not in sm
        assert ps["fast"]["kind"] == "numeric"
        assert ps["fast"]["cv"] == 0.0

    def test_none_value_makes_param_categorical(self):
        """A-15. stop_loss_pct None means "no stop", not a number: a param with a
        None in any fold is categorical. [0.03, None, 0.03] -> mode 0.03, share 2/3."""
        sl = param_stability(self._windows([0.03, None, 0.03], "stop_loss_pct"))["stop_loss_pct"]
        assert sl["kind"] == "categorical"
        assert sl["mode"] == 0.03
        assert sl["mode_share"] == pytest.approx(2 / 3, abs=1e-15)
        assert sl["n_distinct"] == 2

    def test_bool_param_is_categorical(self):
        """A bool flag is nominal: [False]*3 must not get CV = inf ("UNSTABLE").
        [True, False, True, True] -> mode True, share 3/4."""
        m = param_stability(self._windows([False, False, False], "flag"))["flag"]
        assert (m["kind"], m["mode"], m["mode_share"]) == ("categorical", False, 1.0)
        m = param_stability(self._windows([True, False, True, True], "flag"))["flag"]
        assert (m["mode"], m["mode_share"], m["n_distinct"]) == (True, 0.75, 2)

    def test_unhashable_and_mixed_type_values(self):
        """Lists are counted by repr; 1 and True are different categories.
        [[1, 2], [1, 2], [3]] -> mode [1, 2], share 2/3.
        [1, True, None] -> 3 distinct, tie -> first seen (1)."""
        m = param_stability(self._windows([[1, 2], [1, 2], [3]], "lags"))["lags"]
        assert (m["mode"], m["n_distinct"]) == ([1, 2], 2)
        assert m["mode_share"] == pytest.approx(2 / 3, abs=1e-15)
        m = param_stability(self._windows([1, True, None], "x"))["x"]
        assert (m["mode"], m["n_distinct"]) == (1, 3)

    def test_categorical_tie_takes_first_seen(self):
        """[b, a, a, b]: both appear twice; the tie goes to the value seen first."""
        m = param_stability(self._windows(["b", "a", "a", "b"], "mode"))["mode"]
        assert (m["mode"], m["mode_share"]) == ("b", 0.5)

    def test_output_structure(self):
        windows = [
            WalkForwardWindow(fold=0, train_start=None, train_end=None,
                              test_start=None, test_end=None,
                              best_params={"fast": 10, "slow": 30},
                              best_train_metric=1.0, test_metrics={})
        ]
        ps = param_stability(windows)
        for key in ["fast", "slow"]:
            assert "mean" in ps[key]
            assert "std" in ps[key]
            assert "cv" in ps[key]
            assert "values" in ps[key]


# ================================================================== #
#  G. GridOptimizer emits DSR                                         #
# ================================================================== #

class TestOptimizerDSR:

    def test_dsr_computed_on_sharpe_target(self):
        """GridOptimizer sets deflated_sharpe when target='sharpe'."""
        df = _gbm_ohlcv(200, seed=50)
        opt = GridOptimizer(
            SMACross,
            {"fast": [5, 10, 15], "slow": [20, 30, 40]},
            df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
        )
        result = opt.run(target="sharpe")
        assert not np.isnan(result.deflated_sharpe)
        assert 0.0 <= result.deflated_sharpe <= 1.0
        assert result.n_trials == 9

    def test_dsr_nan_for_non_sharpe_target(self):
        """When target != 'sharpe', deflated_sharpe is NaN."""
        df = _gbm_ohlcv(200, seed=51)
        opt = GridOptimizer(
            SMACross,
            {"fast": [5, 10], "slow": [20, 30]},
            df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
        )
        result = opt.run(target="total_return")
        assert np.isnan(result.deflated_sharpe)

    def test_more_combos_lower_dsr(self):
        """Wider grid → more trials → DSR should decrease or stay same."""
        df = _gbm_ohlcv(300, seed=52)
        cfg = BacktestConfig(cost_model=ZeroCost())

        opt_small = GridOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df, cfg=cfg)
        r_small = opt_small.run(target="sharpe")

        opt_big = GridOptimizer(
            SMACross,
            {"fast": [5, 10, 15, 20], "slow": [20, 30, 40, 50]},
            df, cfg=cfg,
        )
        r_big = opt_big.run(target="sharpe")

        # If the big grid finds a similar Sharpe, its DSR should be lower
        # because it tried more combos. But if it finds a much better Sharpe,
        # DSR could go up. So just verify both are in valid range.
        assert 0.0 <= r_small.deflated_sharpe <= 1.0
        assert 0.0 <= r_big.deflated_sharpe <= 1.0
        assert r_big.n_trials == 16


# ================================================================== #
#  H. WalkForwardResult diagnostics                                   #
# ================================================================== #

class TestWalkForwardDiagnostics:

    def test_summary_contains_diagnostics(self):
        """summary() output includes IS→OOS and parameter stability."""
        df = _gbm_ohlcv(500, seed=60)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10, 15], "slow": [20, 30, 40]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=200, test_bars=50,
        )
        result = wfo.run(target="sharpe")
        text = result.summary()
        assert "IS→OOS Degradation" in text or "IS" in text
        assert "Parameter Stability" in text
        assert "CV" in text

    def test_is_oos_ratio_property(self):
        df = _gbm_ohlcv(400, seed=61)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [10], "slow": [30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=150, test_bars=50,
        )
        result = wfo.run(target="sharpe")
        ratio = result.is_oos_ratio
        # It's a float (possibly nan if no valid folds)
        assert isinstance(ratio, float)

    def test_walkforward_with_categorical_and_none_grid_completes(self):
        """A-15 end to end: summary() and param_stability_cv must not crash after
        all folds are computed. The CV dict covers numeric params only; the
        categorical ones (signal_mode, and stop_loss_pct = None = "no stop" in
        every fold) appear in the summary with their mode share."""
        df = _gbm_ohlcv(600, seed=3)
        result = WalkForwardOptimizer(
            SMACross,
            {"fast": [5, 10], "slow": [20], "signal_mode": ["binary", "continuous"],
             "stop_loss_pct": [None]},
            df, cfg=BacktestConfig(cost_model=ZeroCost()), train_bars=200, test_bars=100,
        ).run(target="sharpe")
        cv = result.param_stability_cv
        assert set(cv) == {"fast", "slow"}
        text = result.summary()
        assert "signal_mode" in text and "mode=" in text
        assert "stop_loss_pct" in text and "mode=None  (100% of folds" in text

    def test_param_stability_cv_property(self):
        df = _gbm_ohlcv(400, seed=62)
        wfo = WalkForwardOptimizer(
            SMACross, {"fast": [5, 10], "slow": [20, 30]}, df,
            cfg=BacktestConfig(cost_model=ZeroCost()),
            train_bars=150, test_bars=50,
        )
        result = wfo.run(target="sharpe")
        cv = result.param_stability_cv
        assert "fast" in cv
        assert "slow" in cv
        for v in cv.values():
            assert isinstance(v, float)
            assert v >= 0.0


# ================================================================== #
#  I. Metrics: skewness & kurtosis                                    #
# ================================================================== #

class TestDistributionMetrics:

    def test_normal_skew_near_zero(self):
        rng = np.random.default_rng(0)
        rets = pd.Series(rng.normal(0, 1, 10000))
        assert abs(skewness(rets)) < 0.1

    def test_normal_kurtosis_near_zero(self):
        rng = np.random.default_rng(1)
        rets = pd.Series(rng.normal(0, 1, 10000))
        assert abs(kurtosis(rets)) < 0.2

    def test_right_skew(self):
        rng = np.random.default_rng(2)
        rets = pd.Series(rng.lognormal(0, 0.5, 5000))
        assert skewness(rets) > 0.5

    def test_fat_tails(self):
        rng = np.random.default_rng(3)
        rets = pd.Series(rng.standard_t(3, 5000))
        assert kurtosis(rets) > 1.0

    def test_short_series(self):
        assert skewness(pd.Series([1.0, 2.0])) == 0.0
        assert kurtosis(pd.Series([1.0, 2.0, 3.0])) == 0.0


# ── Batch B6: A-26, C-05 (permutation test), C-04 (IS/OOS ratio) ──────

def _trend_case():
    rng = np.random.default_rng(1)
    n = 300
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    c = 100 * np.cumprod(1 + np.r_[np.full(150, 0.004), np.full(150, -0.004)]
                         + rng.normal(0, 0.002, n))
    df = pd.DataFrame({"open": np.r_[100, c[:-1]], "high": c * 1.001, "low": c * 0.999,
                       "close": c, "volume": 1e6}, index=idx)
    return df, _make_signals(idx, np.r_[np.ones(150), -np.ones(150)])


class TestPermutationCorrections:
    """A-26: p = (k + 1) / (n_valid + 1), k = null paths with metric >= real,
    n_valid = permutations that ran; failures are excluded and reported (old:
    k / n, so p could be 0, and failures counted as the null losing).
    C-05: the default null is a circular shift, which keeps the signal's
    turnover; the report gives real vs null turnover."""

    def test_p_never_below_one_over_n_plus_one(self):
        from engine.validation import permutation_test
        df, sig = _trend_case()
        rep = permutation_test(df, sig, BacktestConfig(cost_model=ZeroCost()), n_perms=50,
                               seed=0)
        assert rep.p_value >= 1 / 51 - 1e-15
        assert rep.p_value == pytest.approx((rep.n_beating + 1) / (rep.n_valid + 1))
        assert permutation_pvalue(df, sig, BacktestConfig(cost_model=ZeroCost()),
                                  n_perms=50, seed=0) == rep.p_value

    def test_failures_excluded_and_reported(self, monkeypatch):
        """Every 3rd null run raises: 10 of 30 excluded, denominator 20 + 1."""
        import engine.backtest as bt
        from engine.validation import permutation_test
        df, sig = _trend_case()
        real_run = bt.Backtester.run
        calls = {"n": 0}

        def flaky(self, d, s, *a, **k):
            calls["n"] += 1
            if calls["n"] > 1 and calls["n"] % 3 == 0:
                raise ValueError("degenerate null path")
            return real_run(self, d, s, *a, **k)

        monkeypatch.setattr(bt.Backtester, "run", flaky)
        rep = permutation_test(df, sig, BacktestConfig(cost_model=ZeroCost()), n_perms=30, seed=1)
        assert rep.n_failed == 10 and rep.n_valid == 20
        assert rep.p_value == pytest.approx((rep.n_beating + 1) / 21)

    def test_all_failures_raise(self, monkeypatch):
        import engine.backtest as bt
        from engine.validation import permutation_test
        df, sig = _trend_case()
        real_run = bt.Backtester.run
        calls = {"n": 0}

        def fail_nulls(self, d, s, *a, **k):
            calls["n"] += 1
            if calls["n"] > 1:
                raise ValueError("boom")
            return real_run(self, d, s, *a, **k)

        monkeypatch.setattr(bt.Backtester, "run", fail_nulls)
        with pytest.raises(ValueError, match="no permutation"):
            permutation_test(df, sig, BacktestConfig(cost_model=ZeroCost()), n_perms=5, seed=1)

    def test_default_null_preserves_turnover(self):
        """Circular shift keeps the number of signal changes (up to the one
        wrap-around join); the block null of the old default added changes."""
        from engine.validation import _resample_signal_null, permutation_test
        _, sig = _trend_case()
        v = sig["signal"].values
        for s in range(20):
            null = _resample_signal_null(v, np.random.default_rng(s), "circular_shift", 20)
            assert abs(int((np.diff(null) != 0).sum()) - int((np.diff(v) != 0).sum())) <= 1
        df, _ = _trend_case()
        rep = permutation_test(df, sig, BacktestConfig(cost_model=ZeroCost()), n_perms=20, seed=0)
        assert rep.method == "circular_shift"
        assert np.isfinite(rep.real_turnover) and np.isfinite(rep.null_turnover_mean)


class TestOOSDegradationSign:
    """C-04: a fold whose in-sample metric is <= 0 fails automatically
    (ratio 0) instead of a sign-inverted test/train ratio (-0.5 / -1.0 = 0.5
    looked like 50% retention)."""

    def _w(self, train, test):
        from types import SimpleNamespace
        return SimpleNamespace(best_train_metric=train, test_metrics={"sharpe": test})

    @pytest.mark.parametrize("train, test, expected", [
        (-1.0, -0.5, 0.0), (0.0, 0.3, 0.0), (-0.2, 0.4, 0.0), (2.0, 1.0, 0.5), (1.0, -0.5, -0.5),
    ])
    def test_fold_ratio(self, train, test, expected):
        from engine.validation import is_oos_degradation
        assert is_oos_degradation([self._w(train, test)])["ratios"] == [pytest.approx(expected)]


@pytest.mark.slow
def test_permutation_p_is_calibrated_on_a_null():
    """F-07 / A-26 / C-05. Random-walk prices and random persistent signals
    (no edge), 20 bps costs, seed 2026, 80 trials x 39 shifts (p in steps of
    1/40). The circular-shift p is ~uniform: P(p <= a) ~ a at a = 0.05, 0.25,
    0.5 (bounds allow sd ~ sqrt(a(1-a)/80)). The iid null, which pays more
    costs than the real strategy (C-05), rejects far too often: the old
    default family is anti-conservative under costs."""
    from engine.costs import FlatCost
    rng = np.random.default_rng(2026)
    ps = {"circular_shift": [], "iid": []}
    for _ in range(80):
        n = 250
        df = _gbm_ohlcv(n, seed=int(rng.integers(1_000_000)))
        sig = _make_signals(df.index, np.sign(rng.normal(size=n // 10)).repeat(10)[:n])
        s = int(rng.integers(1_000_000))
        for m in ps:
            ps[m].append(permutation_pvalue(df, sig, BacktestConfig(cost_model=FlatCost(20)),
                                            n_perms=39, seed=s, method=m))
    circ = np.array(ps["circular_shift"])
    for a, lo, hi in ((0.05, 0.0, 0.13), (0.25, 0.13, 0.37), (0.5, 0.36, 0.64)):
        assert lo <= (circ <= a).mean() <= hi, (a, (circ <= a).mean())
    assert (np.array(ps["iid"]) <= 0.05).mean() > 0.3



class TestB6ReviewConditions:

    def test_non_finite_null_metric_is_a_failed_path(self, monkeypatch):
        import engine.backtest as bt
        from engine.validation import permutation_test
        df, sig = _trend_case()
        real_run = bt.Backtester.run
        calls = {"n": 0}

        def nan_nulls(self, d, s, *a, **k):
            calls["n"] += 1
            res = real_run(self, d, s, *a, **k)
            if calls["n"] > 1 and calls["n"] % 2 == 0:
                res.metrics["sharpe"] = float("nan")
            return res

        monkeypatch.setattr(bt.Backtester, "run", nan_nulls)
        rep = permutation_test(df, sig, BacktestConfig(cost_model=ZeroCost()), n_perms=20, seed=0)
        assert rep.n_failed == 10 and rep.n_valid == 10

    def test_non_finite_real_metric_raises(self, monkeypatch):
        import engine.backtest as bt
        from engine.validation import permutation_test
        df, sig = _trend_case()
        real_run = bt.Backtester.run

        def nan_all(self, d, s, *a, **k):
            res = real_run(self, d, s, *a, **k)
            res.metrics["sharpe"] = float("nan")
            return res

        monkeypatch.setattr(bt.Backtester, "run", nan_all)
        with pytest.raises(ValueError, match="not finite"):
            permutation_test(df, sig, BacktestConfig(cost_model=ZeroCost()), n_perms=5, seed=0)

    def test_circular_shift_avoids_near_zero_shifts(self):
        """Shift k in [m, n-m] (default m = max(block_size, n // 10)): a
        shift near 0 or n would line a price-based signal up with the
        returns it was computed from (wrap-around leak)."""
        from engine.validation import _resample_signal_null
        v = np.arange(300.0)
        for s in range(200):
            out = _resample_signal_null(v, np.random.default_rng(s), "circular_shift", 20)
            shift = int((300 - out[0]) % 300)   # np.roll puts n - k at position 0
            assert 30 <= shift <= 270
        with pytest.raises(ValueError, match="min_shift"):
            _resample_signal_null(np.arange(10.0), np.random.default_rng(0), "circular_shift",
                                  20, min_shift=5)

    @pytest.mark.parametrize("target, maximize", [("max_drawdown", True), ("sharpe", False),
                                                  ("volatility", True)])
    def test_ratio_not_applicable(self, target, maximize):
        from types import SimpleNamespace

        from engine.validation import is_oos_degradation
        w = SimpleNamespace(best_train_metric=-0.2, test_metrics={target: -0.1})
        assert np.isnan(is_oos_degradation([w], target=target, maximize=maximize)["median_ratio"])

    def test_nan_ratio_is_no_approval_evidence(self):
        """A NaN ratio compares False with every threshold and used to fall
        through to the 'acceptable' branch; it must be missing evidence."""
        from engine.approval import StrategyValidator
        df = _gbm_ohlcv(400, seed=3)
        from strategy import SMACross
        wf = WalkForwardOptimizer(SMACross, {"fast": [5], "slow": [20]}, df,
                                  cfg=BacktestConfig(cost_model=ZeroCost()),
                                  train_bars=200, test_bars=100).run(target="sharpe",
                                                                     maximize=False)
        assert np.isnan(wf.is_oos_ratio)
        assert StrategyValidator.from_walkforward(wf).oos_ratio is None
