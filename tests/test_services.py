"""Tests for the services layer — class-based services with request objects."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json

import numpy as np
import pandas as pd
import pytest

from services import (
    STRATEGIES,
    BacktestRequest,
    BacktestResponse,
    BacktestService,
    MonteCarloRequest,
    MonteCarloResponse,
    MonteCarloService,
    OptimizationRequest,
    OptimizationResponse,
    OptimizationService,
    ResearchConfig,
    list_strategies,
)
from strategy.base import BaseStrategy

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv")


# ---- request dataclasses ----

class TestRequestDataclasses:
    def test_backtest_request_defaults(self):
        req = BacktestRequest(strategy_name="sma_cross", data_path=SAMPLE)
        assert req.capital == 10_000
        assert req.commission == 0.05
        assert req.slippage == 0.02
        assert req.params == {}
        assert req.validate is False

    def test_montecarlo_request_defaults(self):
        req = MonteCarloRequest(strategy_name="sma_cross", data_path=SAMPLE)
        assert req.n_paths == 1000
        assert req.method == "block"
        assert req.block_size == 20
        assert req.ruin_threshold == 0.5
        assert req.seed is None

    def test_optimization_request_defaults(self):
        req = OptimizationRequest(strategy_name="sma_cross", data_path=SAMPLE)
        assert req.target == "sharpe"
        assert req.minimize is False
        assert req.n_jobs == 1
        assert req.top == 5

    def test_research_config_defaults(self):
        cfg = ResearchConfig(data_path=SAMPLE)
        assert cfg.trials == 100
        assert cfg.top_k == 5
        assert cfg.holdout == 30.0
        assert cfg.min_indicators == 1
        assert cfg.max_indicators == 5


# ---- list_strategies ----

class TestListStrategies:
    def test_structure(self):
        out = list_strategies()
        assert "strategies" in out
        assert "sma_cross" in out["strategies"]
        assert "rsi" in out["strategies"]

    def test_json_serializable(self):
        out = list_strategies()
        text = json.dumps(out)
        assert '"sma_cross"' in text


# ---- BacktestService ----

class TestBacktestService:
    def setup_method(self):
        self.svc = BacktestService(STRATEGIES)

    def test_run_returns_typed_response(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.svc.run(req)
        assert isinstance(out, BacktestResponse)
        # backward-compat dict access still works
        assert "summary" in out
        assert "metrics" in out
        assert "strategy" in out
        assert "data_path" in out
        assert "_internals" in out

    def test_metrics_keys(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.svc.run(req)
        assert "sharpe" in out["metrics"]
        assert "total_return" in out["metrics"]

    def test_summary_text(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.svc.run(req)
        assert "Total Return" in out["summary"]
        assert "Sharpe" in out["summary"]

    def test_with_validation(self):
        req = BacktestRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            validate=True,
        )
        out = self.svc.run(req)
        assert "validation" in out
        assert "decision" in out["validation"]
        assert "confidence" in out["validation"]
        assert "reasons" in out["validation"]
        assert "validation_summary" in out

    def test_without_validation(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.svc.run(req)
        assert out.validation is None

    def test_unknown_strategy_raises(self):
        req = BacktestRequest("nonexistent", SAMPLE)
        with pytest.raises(ValueError, match="Unknown strategy"):
            self.svc.run(req)

    def test_custom_capital(self):
        req = BacktestRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            capital=50_000,
        )
        out = self.svc.run(req)
        assert isinstance(out["metrics"], dict)

    def test_rsi_strategy(self):
        req = BacktestRequest(
            "rsi", SAMPLE,
            params={"period": 3, "oversold": 30, "overbought": 70},
        )
        out = self.svc.run(req)
        assert "Total Return" in out["summary"]

    def test_internals_contain_engine_objects(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.svc.run(req)
        internals = out["_internals"]
        assert internals["result"] is not None
        assert internals["signals"] is not None
        assert internals["prices"] is not None

    def test_json_serializable_without_internals(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.svc.run(req)
        text = json.dumps(out.to_dict(), default=str)
        assert '"sharpe"' in text


# ---- MonteCarloService ----

class TestMonteCarloService:
    def setup_method(self):
        self.svc = MonteCarloService(STRATEGIES)

    def test_run_returns_typed_response(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            n_paths=30, seed=42,
        )
        out = self.svc.run(req)
        assert isinstance(out, MonteCarloResponse)
        # backward-compat dict access
        assert "backtest_summary" in out
        assert "montecarlo_summary" in out
        assert "stats" in out
        assert "_internals" in out

    def test_stats_keys(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            n_paths=30, seed=42,
        )
        out = self.svc.run(req)
        stats = out["stats"]
        assert "prob_ruin" in stats
        assert "median_final_return" in stats
        assert "mean_final_return" in stats
        assert "p5_final_return" in stats
        assert "p95_final_return" in stats
        assert "worst_max_drawdown" in stats

    def test_summary_text(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            n_paths=30, seed=42,
        )
        out = self.svc.run(req)
        assert "Monte Carlo" in out["montecarlo_summary"]
        assert "Prob of Ruin" in out["montecarlo_summary"]

    def test_bootstrap_method(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            n_paths=30, method="bootstrap", seed=1,
        )
        out = self.svc.run(req)
        assert "Monte Carlo" in out["montecarlo_summary"]
        assert out["method"] == "bootstrap"

    def test_json_serializable_stats(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5},
            n_paths=30, seed=42,
        )
        out = self.svc.run(req)
        text = json.dumps(dict(out["stats"]))
        assert '"prob_ruin"' in text


def _price_csv(path, close) -> str:
    c = np.asarray(close, float)
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=len(c), freq="h"),
        "Open": c, "High": c, "Low": c, "Close": c, "Volume": 1000.0,
    }).to_csv(path, index=False)
    return str(path)


class _FlatStrategy(BaseStrategy):
    def generate_signals(self, df):
        return pd.DataFrame({"signal": 0.0}, index=df.index)


class _LongStrategy(BaseStrategy):
    def generate_signals(self, df):
        return pd.DataFrame({"signal": 1.0}, index=df.index)


class TestMonteCarloRuinConvention:
    """A-01: requests, API, CLI and UI give ruin_threshold as a positive loss
    fraction (0.5 = a -50% drawdown); the engine takes a negative drawdown level.
    The service must convert, so prob_ruin = share of paths whose max drawdown
    reaches -ruin_threshold. Before the fix every path counted as ruined."""

    def setup_method(self):
        self.svc = MonteCarloService(STRATEGIES)

    def _run(self, path, cls, **kw):
        req = MonteCarloRequest("t", path, n_paths=200, seed=1,
                                commission=0.0, slippage=0.0, **kw)
        return self.svc.run(req, overrides={"t": cls})

    def test_zero_drawdown_gives_zero_ruin(self, tmp_path):
        """Never in the market -> flat equity -> every path's drawdown is 0."""
        path = _price_csv(tmp_path / "rising.csv", 100 * 1.01 ** np.arange(200))
        out = self._run(path, _FlatStrategy)
        assert out.stats.worst_max_drawdown == 0.0
        assert out.stats.prob_ruin == 0.0

    def test_steady_decline_gives_full_ruin(self, tmp_path):
        """Long on a -1%/bar series: every path reaches -50% (see the engine
        test_steady_decline_is_always_ruined derivation)."""
        path = _price_csv(tmp_path / "falling.csv", 100 * 0.99 ** np.arange(200))
        out = self._run(path, _LongStrategy)
        assert out.stats.prob_ruin == 1.0

    def test_prob_ruin_equals_share_of_paths_at_or_below_minus_threshold(self, tmp_path):
        rng = np.random.default_rng(3)
        close = 100 * np.cumprod(1 + rng.normal(0.0, 0.03, 300))
        path = _price_csv(tmp_path / "noisy.csv", close)
        for x in (0.1, 0.3, 0.5):
            out = self._run(path, _LongStrategy, ruin_threshold=x)
            dds = out["_internals"]["mc"].max_drawdowns
            assert out.stats.prob_ruin == pytest.approx(float(np.mean(dds <= -x)), abs=1e-6)

    @pytest.mark.parametrize("bad", [0.0, -0.5, 1.5])
    def test_rejects_threshold_outside_unit_interval(self, tmp_path, bad):
        path = _price_csv(tmp_path / "rising.csv", 100 * 1.01 ** np.arange(50))
        with pytest.raises(ValueError, match="ruin_threshold"):
            self._run(path, _FlatStrategy, ruin_threshold=bad)


def _fixed_mc(paths):
    """MonteCarloResult built from explicit equity paths (capital 100) with the
    engine's own definitions, so the service's stat mapping can be checked by hand."""
    from engine.montecarlo import MonteCarloResult, _max_drawdown_array

    p = np.asarray(paths, float)
    return MonteCarloResult(
        paths=p,
        final_returns=p[:, -1] / 100.0 - 1.0,
        max_drawdowns=_max_drawdown_array(p),
        prob_ruin=0.0,
        percentiles={q: pd.Series(np.percentile(p, q, axis=0)) for q in (5, 25, 50, 75, 95)},
        initial_capital=100.0,
    )


class TestMonteCarloMedianStats:
    """A-07: median_final_return and median_max_drawdown must be the sample
    medians over paths (np.median: middle order statistic, or the mean of the
    two middle ones for an even count). Before the fix the service took element
    n // 2 of the unsorted per-path arrays, i.e. one arbitrary path.

    Hand-built paths (capital 100), final return / max drawdown:
      p0 [100,  80, 130]  +0.30  -0.20       (80-100)/100
      p1 [100, 110,  90]  -0.10  -0.181818   (90-110)/110
      p2 [100, 120, 120]  +0.20   0.0
      p3 [100,  50,  60]  -0.40  -0.50
      p4 [100,  90, 100]   0.00  -0.10
    Element n // 2 = p2 gives +0.20 / 0.0 in both cases below."""

    PATHS = [[100, 80, 130], [100, 110, 90], [100, 120, 120],
             [100, 50, 60], [100, 90, 100]]

    def setup_method(self):
        self.svc = MonteCarloService(STRATEGIES)

    def _stats(self, tmp_path, monkeypatch, paths):
        import services.montecarlo_service as mod

        monkeypatch.setattr(mod, "run_montecarlo", lambda *a, **k: _fixed_mc(paths))
        path = _price_csv(tmp_path / "rising.csv", 100 * 1.01 ** np.arange(50))
        req = MonteCarloRequest("t", path, n_paths=len(paths), seed=1)
        return self.svc.run(req, overrides={"t": _FlatStrategy}).stats

    def test_odd_count_medians_hand_derived(self, tmp_path, monkeypatch):
        """Sorted returns -0.4, -0.1, 0.0, 0.2, 0.3 -> median 0.0.
        Sorted drawdowns -0.5, -0.2, -0.181818, -0.1, 0.0 -> median -0.181818.
        p5 / p95 (linear interpolation, positions 0.2 and 3.8 of 0..4):
        -0.4 + 0.2*0.3 = -0.34 and 0.2 + 0.8*0.1 = 0.28. Mean 0.0, worst -0.5."""
        s = self._stats(tmp_path, monkeypatch, self.PATHS)
        assert s.median_final_return == pytest.approx(0.0, abs=1e-12)
        assert s.median_max_drawdown == pytest.approx(-0.181818, abs=1e-12)
        assert s.mean_final_return == pytest.approx(0.0, abs=1e-12)
        assert s.p5_final_return == pytest.approx(-0.34, abs=1e-12)
        assert s.p95_final_return == pytest.approx(0.28, abs=1e-12)
        assert s.worst_max_drawdown == pytest.approx(-0.5, abs=1e-12)

    def test_even_count_medians_average_middle_pair(self, tmp_path, monkeypatch):
        """Drop p4. Sorted returns -0.4, -0.1, 0.2, 0.3 -> (-0.1 + 0.2) / 2 = 0.05.
        Sorted drawdowns -0.5, -0.2, -0.181818, 0.0 -> (-0.2 - 0.181818) / 2
        = -0.190909 (rounded to 6 dp)."""
        s = self._stats(tmp_path, monkeypatch, self.PATHS[:4])
        assert s.median_final_return == pytest.approx(0.05, abs=1e-12)
        assert s.median_max_drawdown == pytest.approx(-0.190909, abs=1e-12)

    def test_seeded_run_medians_match_np_median(self, tmp_path):
        """Invariant on a real resampled run: the reported medians equal np.median
        over the paths the engine produced (rounded to 6 dp as the service does)."""
        rng = np.random.default_rng(3)
        close = 100 * np.cumprod(1 + rng.normal(0.0, 0.03, 300))
        path = _price_csv(tmp_path / "noisy.csv", close)
        req = MonteCarloRequest("t", path, n_paths=400, seed=7,
                                commission=0.0, slippage=0.0)
        out = self.svc.run(req, overrides={"t": _LongStrategy})
        mc = out["_internals"]["mc"]
        assert out.stats.median_final_return == round(float(np.median(mc.final_returns)), 6)
        assert out.stats.median_max_drawdown == round(float(np.median(mc.max_drawdowns)), 6)


# ---- OptimizationService ----

class TestOptimizationService:
    def setup_method(self):
        self.svc = OptimizationService(STRATEGIES)

    def test_run_returns_typed_response(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
        )
        out = self.svc.run(req)
        assert isinstance(out, OptimizationResponse)
        # backward-compat dict access
        assert "best_params" in out
        assert "best_metric" in out
        assert "target" in out
        assert "total_combinations" in out
        assert "best_result_summary" in out
        assert "_internals" in out

    def test_total_combinations(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3, 4], "slow": [4, 5, 6]},
        )
        out = self.svc.run(req)
        assert out["total_combinations"] == 9

    def test_target_metric(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
            target="sharpe",
        )
        out = self.svc.run(req)
        assert out["target"] == "sharpe"
        assert isinstance(out["best_metric"], float)

    def test_top_runs_as_records(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
            top=2,
        )
        out = self.svc.run(req)
        assert "top_runs" in out
        assert isinstance(out["top_runs"], list)
        assert len(out["top_runs"]) <= 2
        assert "top_runs_text" in out

    def test_unknown_strategy_raises(self):
        req = OptimizationRequest(
            "nonexistent", SAMPLE,
            param_grid={"fast": [2, 3]},
        )
        with pytest.raises(ValueError):
            self.svc.run(req)

    def test_json_serializable_without_internals(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
        )
        out = self.svc.run(req)
        text = json.dumps(out.to_dict(), default=str)
        assert '"best_params"' in text


# ---- Typed Response Architecture ----

from services.responses import (
    MonteCarloStats as MCStats,
)
from services.responses import (
    SelectedStrategyDetail,
)


class TestDictAccessCompat:
    """Verify _DictAccessMixin backward compatibility on all response types."""

    def setup_method(self):
        self.bt_svc = BacktestService(STRATEGIES)
        self.mc_svc = MonteCarloService(STRATEGIES)
        self.opt_svc = OptimizationService(STRATEGIES)

    def _backtest_out(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        return self.bt_svc.run(req)

    def _mc_out(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5}, n_paths=30, seed=42,
        )
        return self.mc_svc.run(req)

    def _opt_out(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
        )
        return self.opt_svc.run(req)

    def test_backtest_getitem(self):
        out = self._backtest_out()
        assert out["strategy"] == "sma_cross"
        assert isinstance(out["metrics"], dict)
        assert isinstance(out["summary"], str)

    def test_backtest_get_with_default(self):
        out = self._backtest_out()
        assert out.get("nonexistent", "fallback") == "fallback"
        assert out.get("strategy") == "sma_cross"

    def test_backtest_contains(self):
        out = self._backtest_out()
        assert "strategy" in out
        assert "metrics" in out
        assert "_internals" in out
        assert "nonexistent" not in out

    def test_backtest_items_iteration(self):
        out = self._backtest_out()
        keys = [k for k, v in out.items()]
        assert "strategy" in keys
        assert "metrics" in keys
        assert "_internals" in keys
        assert "internals" not in keys  # exposed as _internals

    def test_backtest_internals_proxy(self):
        out = self._backtest_out()
        internals = out["_internals"]
        assert internals["result"] is not None
        assert internals["signals"] is not None
        assert internals["prices"] is not None
        assert internals.get("nonexistent", "fb") == "fb"
        assert "result" in internals

    def test_mc_dict_access(self):
        out = self._mc_out()
        assert out["strategy"] == "sma_cross"
        assert out["n_paths"] == 30
        stats = out["stats"]
        assert "prob_ruin" in stats
        assert stats["prob_ruin"] == stats.prob_ruin

    def test_opt_dict_access(self):
        out = self._opt_out()
        assert out["target"] == "sharpe"
        assert out["total_combinations"] == 4
        assert isinstance(out["best_params"], dict)


class TestToDict:
    """Verify to_dict() produces JSON-serializable output."""

    def setup_method(self):
        self.bt_svc = BacktestService(STRATEGIES)
        self.mc_svc = MonteCarloService(STRATEGIES)
        self.opt_svc = OptimizationService(STRATEGIES)

    def test_backtest_to_dict_excludes_internals(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.bt_svc.run(req)
        d = out.to_dict()
        assert isinstance(d, dict)
        assert "internals" not in d
        assert "_internals" not in d
        assert "strategy" in d
        assert "metrics" in d

    def test_backtest_to_dict_json_serializable(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.bt_svc.run(req)
        text = json.dumps(out.to_dict(), default=str)
        parsed = json.loads(text)
        assert parsed["strategy"] == "sma_cross"

    def test_mc_to_dict_stats_serialized(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5}, n_paths=30, seed=42,
        )
        out = self.mc_svc.run(req)
        d = out.to_dict()
        assert isinstance(d["stats"], dict)
        text = json.dumps(d, default=str)
        assert '"prob_ruin"' in text

    def test_opt_to_dict_json_serializable(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
        )
        out = self.opt_svc.run(req)
        d = out.to_dict()
        assert "internals" not in d
        text = json.dumps(d, default=str)
        assert '"best_params"' in text


class TestTypedFieldAccess:
    """Verify typed attribute access on response objects."""

    def setup_method(self):
        self.bt_svc = BacktestService(STRATEGIES)
        self.mc_svc = MonteCarloService(STRATEGIES)
        self.opt_svc = OptimizationService(STRATEGIES)

    def test_backtest_typed_fields(self):
        req = BacktestRequest("sma_cross", SAMPLE, params={"fast": 3, "slow": 5})
        out = self.bt_svc.run(req)
        assert out.strategy == "sma_cross"
        assert out.data_path == SAMPLE
        assert out.params == {"fast": 3, "slow": 5}
        assert isinstance(out.summary, str)
        assert isinstance(out.metrics, dict)
        assert out.internals.result is not None

    def test_mc_typed_fields(self):
        req = MonteCarloRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5}, n_paths=30, seed=42,
        )
        out = self.mc_svc.run(req)
        assert out.strategy == "sma_cross"
        assert out.n_paths == 30
        assert out.method == "block"
        assert isinstance(out.stats.prob_ruin, float)
        assert isinstance(out.stats.median_final_return, float)
        assert out.internals.result is not None
        assert out.internals.mc is not None

    def test_opt_typed_fields(self):
        req = OptimizationRequest(
            "sma_cross", SAMPLE,
            param_grid={"fast": [2, 3], "slow": [4, 5]},
        )
        out = self.opt_svc.run(req)
        assert out.strategy == "sma_cross"
        assert out.target == "sharpe"
        assert out.minimize is False
        assert out.total_combinations == 4
        assert isinstance(out.best_params, dict)
        assert isinstance(out.best_metric, float)
        assert out.internals.opt_result is not None

    def test_backtest_with_validation_typed(self):
        req = BacktestRequest(
            "sma_cross", SAMPLE,
            params={"fast": 3, "slow": 5}, validate=True,
        )
        out = self.bt_svc.run(req)
        assert out.validation is not None
        assert "decision" in out.validation
        assert out.validation_summary is not None
        assert out.internals.decision is not None


class TestMonteCarloStatsCompat:
    """MonteCarloStats dict-like protocol for json.dumps(dict(stats))."""

    def test_keys_and_iter(self):
        s = MCStats(0.1, 0.2, -0.05, 0.3, -0.15, -0.25, 0.02)
        keys = s.keys()
        assert "prob_ruin" in keys
        assert "median_final_return" in keys
        assert list(s) == keys

    def test_items_and_values(self):
        s = MCStats(0.1, 0.2, -0.05, 0.3, -0.15, -0.25, 0.02)
        d = dict(s.items())
        assert d["prob_ruin"] == 0.02
        assert d["median_final_return"] == 0.1

    def test_dict_conversion(self):
        s = MCStats(0.1, 0.2, -0.05, 0.3, -0.15, -0.25, 0.02)
        d = dict(s)
        text = json.dumps(d)
        assert '"prob_ruin"' in text

    def test_getitem_and_contains(self):
        s = MCStats(0.1, 0.2, -0.05, 0.3, -0.15, -0.25, 0.02)
        assert s["prob_ruin"] == 0.02
        assert "prob_ruin" in s
        with pytest.raises(KeyError):
            s["nonexistent"]


class TestSelectedStrategyDetailCompat:
    """SelectedStrategyDetail dict-like protocol."""

    def _make(self):
        return SelectedStrategyDetail(
            trial_id=1,
            indicator_names=["sma", "rsi"],
            best_params={"fast": 3},
            sharpe=1.5,
            deflated_sharpe=1.2,
            robustness=80.0,
            decision="APPROVED",
            is_holdout=False,
        )

    def test_dict_access(self):
        s = self._make()
        assert s["trial_id"] == 1
        assert s["indicator_names"] == ["sma", "rsi"]
        assert s["decision"] == "APPROVED"

    def test_dict_conversion(self):
        s = self._make()
        d = dict(s)
        text = json.dumps(d)
        assert '"trial_id"' in text
        assert '"APPROVED"' in text

    def test_keys_iter(self):
        s = self._make()
        assert "trial_id" in s.keys()
        assert "sharpe" in list(s)


class TestRegimeBreakdownPeriods:
    """B-06: the service's regime Sharpe must use the requested
    periods_per_year (before the fix it always inferred P from the index)."""

    def test_regime_sharpe_uses_requested_periods(self, tmp_path):
        from engine.regime import per_regime_metrics

        rng = np.random.default_rng(4)
        close = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 300))
        path = _price_csv(tmp_path / "p.csv", close)  # hourly index -> inferred 8766
        req = BacktestRequest("t", path, commission=0.0, slippage=0.0, periods_per_year=100)
        out = BacktestService(STRATEGIES).run(req, overrides={"t": _LongStrategy})
        res = out["_internals"]["result"]
        expected = per_regime_metrics(res.equity_curve, res.regimes, periods=100)
        assert out.regime_breakdown
        for name, rb in out.regime_breakdown.items():
            assert rb["sharpe"] == round(expected[name].sharpe, 4)
