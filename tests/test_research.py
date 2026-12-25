"""Tests for the research pipeline (generator + pipeline + selection)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import BacktestConfig
from engine.approval import ApprovalDecision, ValidationEvidence
from indicators import ATR, RSI, RateOfChange, SMACrossover
from research.generator import CandidateStrategy, StrategyGenerator
from research.pipeline import (
    PipelineAbortError,
    ResearchPipeline,
    ResearchResult,
    TrialFailure,
    TrialResult,
)

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ohlcv(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    close = 100.0 + np.cumsum(rng.randn(n) * 0.5)
    high = close + rng.uniform(0.1, 1.0, n)
    low = close - rng.uniform(0.1, 1.0, n)
    opn = close + rng.randn(n) * 0.3
    volume = rng.randint(100, 10000, n).astype(float)
    idx = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {"open": opn, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def _small_generator(**overrides):
    """Generator with small pool and tiny grid for fast tests."""
    defaults = dict(
        pool=[SMACrossover(), RSI()],
        min_k=2, max_k=2, max_grid_size=10, seed=0,
    )
    defaults.update(overrides)
    return StrategyGenerator(**defaults)


def _fake_trial(trial_id, equity, robustness=70.0, dsr=0.95):
    """Build a TrialResult with a fake APPROVED decision for selection tests."""
    evidence = ValidationEvidence(n_bars=len(equity))
    decision = ApprovalDecision(
        decision="APPROVED", confidence=0.8, reasons=["+ok"],
        evidence=evidence, n_checks_run=5, n_checks_possible=10,
    )
    return TrialResult(
        trial_id=trial_id,
        indicator_names=["fake"],
        best_params={},
        sharpe=1.0,
        deflated_sharpe=dsr,
        robustness=robustness,
        approval=decision,
        equity_curve=equity,
        metrics={},
        pipeline_deflated_sharpe=dsr,   # ranking uses the pipeline DSR (C-02)
    )


# ===========================================================================
#  LAYER 1 — Generator
# ===========================================================================

class TestCandidateStrategy(unittest.TestCase):

    def test_indicator_names(self):
        c = CandidateStrategy(
            indicators=[SMACrossover(), RSI()],
            weights={"sma_crossover": 0.5, "rsi": 0.5},
            param_grid={},
        )
        self.assertEqual(c.indicator_names, ["sma_crossover", "rsi"])

    def test_build_strategy_cls(self):
        from strategy.indicator_combo import IndicatorComboStrategy
        c = CandidateStrategy(
            indicators=[SMACrossover()],
            weights={"sma_crossover": 1.0},
            param_grid={"w__sma_crossover": [1.0]},
        )
        cls = c.build_strategy_cls()
        self.assertTrue(issubclass(cls, IndicatorComboStrategy))


class TestStrategyGenerator(unittest.TestCase):

    def setUp(self):
        self.df = _ohlcv()

    def test_returns_candidate(self):
        gen = StrategyGenerator(seed=0)
        cand = gen.generate(self.df)
        self.assertIsInstance(cand, CandidateStrategy)

    def test_indicator_count_range(self):
        gen = StrategyGenerator(min_k=2, max_k=4, seed=0)
        for _ in range(10):
            cand = gen.generate(self.df)
            self.assertGreaterEqual(len(cand.indicators), 2)
            self.assertLessEqual(len(cand.indicators), 4)

    def test_weights_sum_to_one(self):
        gen = StrategyGenerator(seed=0)
        cand = gen.generate(self.df)
        total = sum(abs(w) for w in cand.weights.values())
        self.assertAlmostEqual(total, 1.0, places=3)

    def test_grid_has_weight_and_param_keys(self):
        gen = StrategyGenerator(seed=0)
        cand = gen.generate(self.df)
        w_keys = [k for k in cand.param_grid if k.startswith("w__")]
        p_keys = [k for k in cand.param_grid if not k.startswith("w__")]
        self.assertTrue(len(w_keys) > 0)
        self.assertTrue(len(p_keys) > 0)

    def test_deterministic_with_seed(self):
        c1 = StrategyGenerator(seed=42).generate(self.df)
        c2 = StrategyGenerator(seed=42).generate(self.df)
        self.assertEqual(c1.indicator_names, c2.indicator_names)
        self.assertEqual(c1.weights, c2.weights)

    def test_correlation_fallback(self):
        """Very low threshold still produces a candidate (fallback)."""
        gen = StrategyGenerator(corr_threshold=0.01, seed=0)
        cand = gen.generate(self.df)
        self.assertIsInstance(cand, CandidateStrategy)

    def test_bayesian_param_space_format(self):
        gen = StrategyGenerator(seed=0)
        cand = gen.generate(self.df)
        for key, space in cand.param_grid.items():
            if key.startswith("w__"):
                # Weight params are single-value categorical lists
                self.assertIsInstance(space, list)
                self.assertEqual(len(space), 1)
            else:
                # Indicator params: tuple (range) or list (categorical)
                self.assertIsInstance(space, (list, tuple))

    def test_custom_pool(self):
        pool = [SMACrossover(), RSI()]
        gen = StrategyGenerator(pool=pool, min_k=2, max_k=2, seed=0)
        cand = gen.generate(self.df)
        self.assertEqual(len(cand.indicators), 2)

    def test_each_indicator_has_weight(self):
        gen = StrategyGenerator(seed=0)
        cand = gen.generate(self.df)
        for ind in cand.indicators:
            self.assertIn(ind.name, cand.weights)

    def test_grid_values_are_lists_or_tuples(self):
        gen = StrategyGenerator(seed=0)
        cand = gen.generate(self.df)
        for k, v in cand.param_grid.items():
            self.assertIsInstance(v, (list, tuple), f"grid[{k}] not list or tuple")


# ===========================================================================
#  LAYER 2 — Pipeline
# ===========================================================================

class TestPipelineBasic(unittest.TestCase):

    def setUp(self):
        self.df = _ohlcv(n=200)
        self.gen = _small_generator()

    def test_returns_research_result(self):
        pipeline = ResearchPipeline(self.df, generator=self.gen, seed=0)
        result = pipeline.run(n_trials=2, top_k=2)
        self.assertIsInstance(result, ResearchResult)
        self.assertEqual(len(result.all_trials), 2)

    def test_trial_fields(self):
        pipeline = ResearchPipeline(self.df, generator=self.gen, seed=0)
        result = pipeline.run(n_trials=1, top_k=1)
        t = result.all_trials[0]
        self.assertIsInstance(t.trial_id, int)
        self.assertIsInstance(t.indicator_names, list)
        self.assertIsInstance(t.best_params, dict)
        self.assertIsInstance(t.sharpe, float)
        self.assertIsInstance(t.deflated_sharpe, float)
        self.assertIsInstance(t.robustness, float)
        self.assertIn(t.decision, ("APPROVED", "REJECTED", "REVIEW"))

    def test_approved_subset_of_all(self):
        pipeline = ResearchPipeline(self.df, generator=self.gen, seed=0)
        result = pipeline.run(n_trials=3, top_k=3)
        for t in result.approved:
            self.assertEqual(t.decision, "APPROVED")
            self.assertIn(t, result.all_trials)

    def test_selected_subset_of_approved(self):
        pipeline = ResearchPipeline(self.df, generator=self.gen, seed=0)
        result = pipeline.run(n_trials=3, top_k=3)
        for t in result.selected:
            self.assertIn(t, result.approved)

    def test_top_k_limit(self):
        pipeline = ResearchPipeline(self.df, generator=self.gen, seed=0)
        result = pipeline.run(n_trials=5, top_k=2)
        self.assertLessEqual(len(result.selected), 2)


# ---------------------------------------------------------------------------
#  Holdout
# ---------------------------------------------------------------------------

class TestHoldout(unittest.TestCase):

    def setUp(self):
        self.df = _ohlcv(n=200)
        self.gen = _small_generator()

    def test_holdout_flagged(self):
        """C-02 (user decision 2026-12-20): the holdout is locked; a trial's
        evidence is the in-sample optimisation, never the holdout. Was:
        is_holdout True (every candidate evaluated on the holdout)."""
        pipeline = ResearchPipeline(
            self.df, generator=self.gen, holdout=0.3, seed=0,
        )
        result = pipeline.run(n_trials=1, top_k=1)
        t = result.all_trials[0]
        self.assertFalse(t.is_holdout)

    def test_holdout_equity_length(self):
        """C-02: the trial's equity is the training (in-sample) curve, 70% of
        the bars. Was: the holdout length (30%)."""
        pipeline = ResearchPipeline(
            self.df, generator=self.gen, holdout=0.3, seed=0,
        )
        result = pipeline.run(n_trials=1, top_k=1)
        self.assertEqual(len(result.all_trials[0].equity_curve), int(len(self.df) * 0.7))

    def test_no_holdout(self):
        pipeline = ResearchPipeline(
            self.df, generator=self.gen, holdout=0.0, seed=0,
        )
        result = pipeline.run(n_trials=1, top_k=1)
        t = result.all_trials[0]
        self.assertFalse(t.is_holdout)
        self.assertEqual(len(t.equity_curve), len(self.df))


# ---------------------------------------------------------------------------
#  Selection logic
# ---------------------------------------------------------------------------

class TestCorrelationFilter(unittest.TestCase):

    def test_identical_curves_filtered(self):
        idx = pd.date_range("2020-01-01", periods=100)
        eq = pd.Series(np.linspace(100, 120, 100), index=idx)
        t1 = _fake_trial(0, eq, robustness=90)
        t2 = _fake_trial(1, eq, robustness=80)

        pipeline = ResearchPipeline(
            _ohlcv(100), return_corr_threshold=0.8,
        )
        selected = pipeline._select([t1, t2], top_k=5)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].trial_id, 0)

    def test_uncorrelated_curves_kept(self):
        rng = np.random.RandomState(42)
        idx = pd.date_range("2020-01-01", periods=100)
        eq1 = pd.Series(100 + np.cumsum(rng.randn(100)), index=idx)
        eq2 = pd.Series(100 + np.cumsum(rng.randn(100)), index=idx)
        t1 = _fake_trial(0, eq1)
        t2 = _fake_trial(1, eq2)

        pipeline = ResearchPipeline(
            _ohlcv(100), return_corr_threshold=0.8,
        )
        selected = pipeline._select([t1, t2], top_k=5)
        self.assertEqual(len(selected), 2)


class TestRanking(unittest.TestCase):

    def test_higher_robustness_first(self):
        rng = np.random.RandomState(99)
        idx = pd.date_range("2020-01-01", periods=50)
        t1 = _fake_trial(
            0, pd.Series(100 + np.cumsum(rng.randn(50)), index=idx),
            robustness=90.0,
        )
        t2 = _fake_trial(
            1, pd.Series(100 + np.cumsum(rng.randn(50)), index=idx),
            robustness=60.0,
        )
        pipeline = ResearchPipeline(
            _ohlcv(50), return_corr_threshold=0.99,
        )
        # Pass in reverse order — pipeline should re-rank
        selected = pipeline._select([t2, t1], top_k=5)
        self.assertEqual(selected[0].trial_id, 0)

    def test_dsr_breaks_tie(self):
        rng = np.random.RandomState(77)
        idx = pd.date_range("2020-01-01", periods=50)
        t1 = _fake_trial(
            0, pd.Series(100 + np.cumsum(rng.randn(50)), index=idx),
            robustness=80.0, dsr=1.2,
        )
        t2 = _fake_trial(
            1, pd.Series(100 + np.cumsum(rng.randn(50)), index=idx),
            robustness=80.0, dsr=0.5,
        )
        pipeline = ResearchPipeline(
            _ohlcv(50), return_corr_threshold=0.99,
        )
        selected = pipeline._select([t2, t1], top_k=5)
        self.assertEqual(selected[0].trial_id, 0)


# ---------------------------------------------------------------------------
#  Output formats
# ---------------------------------------------------------------------------

class TestSummary(unittest.TestCase):

    def test_summary_content(self):
        pipeline = ResearchPipeline(
            _ohlcv(200), generator=_small_generator(), seed=0,
        )
        result = pipeline.run(n_trials=2, top_k=2)
        s = result.summary()
        self.assertIn("Research complete", s)
        self.assertIn("Approved", s)
        self.assertIn("Selected", s)

    def test_empty_summary(self):
        result = ResearchResult([], [], [])
        s = result.summary()
        self.assertIn("0 trials", s)


class TestJSON(unittest.TestCase):

    def test_valid_json(self):
        pipeline = ResearchPipeline(
            _ohlcv(200), generator=_small_generator(), seed=0,
        )
        result = pipeline.run(n_trials=2, top_k=2)
        text = result.to_json()
        parsed = json.loads(text)
        self.assertIn("summary", parsed)
        self.assertIn("all_trials", parsed)
        self.assertIn("selected", parsed)
        self.assertIn("approved", parsed)

    def test_json_file_output(self):
        pipeline = ResearchPipeline(
            _ohlcv(200), generator=_small_generator(), seed=0,
        )
        result = pipeline.run(n_trials=1, top_k=1)
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            result.to_json(path)
            with open(path) as f:
                parsed = json.loads(f.read())
            self.assertIn("all_trials", parsed)
        finally:
            os.unlink(path)

    def test_trial_to_dict_complete(self):
        pipeline = ResearchPipeline(
            _ohlcv(200), generator=_small_generator(), seed=0,
        )
        result = pipeline.run(n_trials=1, top_k=1)
        d = result.all_trials[0].to_dict()
        for key in ("trial_id", "indicators", "best_params", "sharpe",
                     "deflated_sharpe", "robustness", "decision",
                     "confidence", "reasons", "metrics"):
            self.assertIn(key, d)


# ---------------------------------------------------------------------------
#  Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases(unittest.TestCase):

    def test_no_approved_gives_empty_selected(self):
        result = ResearchResult([], [], [])
        self.assertEqual(result.selected, [])

    def test_pipeline_with_many_indicators(self):
        pool = [SMACrossover(), RSI(), RateOfChange(), ATR()]
        gen = StrategyGenerator(pool=pool, min_k=2, max_k=3,
                                max_grid_size=10, seed=0)
        pipeline = ResearchPipeline(
            _ohlcv(200), generator=gen, seed=0,
        )
        result = pipeline.run(n_trials=2, top_k=2)
        self.assertEqual(len(result.all_trials), 2)

    def test_custom_rank_weights(self):
        """Switching rank weights should change ordering."""
        rng = np.random.RandomState(55)
        idx = pd.date_range("2020-01-01", periods=50)
        # t0: high robustness, low DSR
        t0 = _fake_trial(
            0, pd.Series(100 + np.cumsum(rng.randn(50)), index=idx),
            robustness=95.0, dsr=0.1,
        )
        # t1: low robustness, high DSR
        t1 = _fake_trial(
            1, pd.Series(100 + np.cumsum(rng.randn(50)), index=idx),
            robustness=50.0, dsr=1.9,
        )
        # Robustness-heavy ranking
        p1 = ResearchPipeline(
            _ohlcv(50), rank_weights=(0.9, 0.1),
            return_corr_threshold=0.99,
        )
        sel1 = p1._select([t0, t1], top_k=5)
        self.assertEqual(sel1[0].trial_id, 0)

        # DSR-heavy ranking
        p2 = ResearchPipeline(
            _ohlcv(50), rank_weights=(0.1, 0.9),
            return_corr_threshold=0.99,
        )
        sel2 = p2._select([t0, t1], top_k=5)
        self.assertEqual(sel2[0].trial_id, 1)

    def test_custom_config(self):
        cfg = BacktestConfig(initial_capital=50_000, commission_bps=10)
        pipeline = ResearchPipeline(
            _ohlcv(200), generator=_small_generator(), cfg=cfg, seed=0,
        )
        result = pipeline.run(n_trials=1, top_k=1)
        self.assertEqual(len(result.all_trials), 1)


# ===========================================================================
#  FAILURE HANDLING
# ===========================================================================

class _FailingGenerator:
    """A generator that raises on demand for testing failure paths."""

    def __init__(self, fail_on=None, error_cls=ValueError, real_gen=None):
        """
        fail_on: set of trial indices to fail on, or 'all'
        """
        self.fail_on = fail_on or set()
        self.error_cls = error_cls
        self._real_gen = real_gen or _small_generator()
        self._call_count = 0

    def generate(self, df):
        idx = self._call_count
        self._call_count += 1
        if self.fail_on == "all" or idx in self.fail_on:
            raise self.error_cls(f"Injected failure at trial {idx}")
        return self._real_gen.generate(df)


class TestTrialFailureDataclass(unittest.TestCase):

    def test_to_dict_keys(self):
        f = TrialFailure(
            trial_id=7, error_type="ValueError",
            message="boom", traceback="Traceback ...\n",
        )
        d = f.to_dict()
        self.assertEqual(d["trial_id"], 7)
        self.assertEqual(d["error_type"], "ValueError")
        self.assertEqual(d["message"], "boom")
        self.assertIn("Traceback", d["traceback"])


class TestPartialFailures(unittest.TestCase):
    """Some trials fail, pipeline continues, failures are recorded."""

    def setUp(self):
        self.df = _ohlcv(n=200)

    def test_some_failures_recorded(self):
        # Fail trials 0 and 2, succeed trials 1 and 3
        gen = _FailingGenerator(fail_on={0, 2})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,  # disable abort
        )
        result = pipeline.run(n_trials=4, top_k=5)
        self.assertEqual(len(result.failures), 2)
        self.assertEqual(len(result.all_trials), 2)
        # Failure trial IDs are correct
        fail_ids = {f.trial_id for f in result.failures}
        self.assertEqual(fail_ids, {0, 2})

    def test_failure_contains_traceback(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=2, top_k=1)
        self.assertEqual(len(result.failures), 1)
        f = result.failures[0]
        self.assertEqual(f.error_type, "ValueError")
        self.assertIn("Injected failure", f.message)
        self.assertIn("Traceback", f.traceback)
        self.assertIn("ValueError", f.traceback)

    def test_failure_error_type_preserved(self):
        gen = _FailingGenerator(fail_on={0}, error_cls=TypeError)
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=2, top_k=1)
        self.assertEqual(result.failures[0].error_type, "TypeError")

    def test_successful_results_still_valid(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=2, top_k=1)
        self.assertEqual(len(result.all_trials), 1)
        t = result.all_trials[0]
        self.assertIn(t.decision, ("APPROVED", "REJECTED", "REVIEW"))

    def test_n_requested_set(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=5, top_k=1)
        self.assertEqual(result.n_requested, 5)


class TestAbortThreshold(unittest.TestCase):
    """Pipeline aborts when failure rate exceeds threshold."""

    def setUp(self):
        self.df = _ohlcv(n=200)

    def test_abort_on_high_failure_rate(self):
        # All trials fail -> exceeds any threshold
        gen = _FailingGenerator(fail_on="all")
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=0.5,
        )
        with self.assertRaises(PipelineAbortError) as ctx:
            pipeline.run(n_trials=10, top_k=5)
        self.assertIn("failure rate", str(ctx.exception))

    def test_abort_carries_partial_result(self):
        # Trial 0 succeeds, trials 1-9 fail
        gen = _FailingGenerator(fail_on={1, 2, 3, 4, 5, 6, 7, 8, 9})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=0.5,
        )
        with self.assertRaises(PipelineAbortError) as ctx:
            pipeline.run(n_trials=10, top_k=5)
        partial = ctx.exception.partial_result
        self.assertIsInstance(partial, ResearchResult)
        # Trial 0 should have succeeded
        self.assertGreaterEqual(len(partial.all_trials), 1)
        self.assertTrue(len(partial.failures) > 0)

    def test_no_abort_below_threshold(self):
        # 1 failure out of 4 = 25% < 50% threshold
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=0.5,
        )
        result = pipeline.run(n_trials=4, top_k=5)
        self.assertEqual(len(result.failures), 1)
        self.assertEqual(len(result.all_trials), 3)

    def test_abort_disabled_with_rate_one(self):
        # max_failure_rate=1.0 should never abort
        gen = _FailingGenerator(fail_on="all")
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=5, top_k=5)
        self.assertEqual(len(result.failures), 5)
        self.assertEqual(len(result.all_trials), 0)

    def test_abort_respects_burnin(self):
        # First trial fails (100% rate) but burn-in is 3 trials,
        # so it should not abort immediately
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=0.2,  # very strict, but trial 1 alone won't trigger
        )
        # After trial 0 fails (1/1=100%), burn-in hasn't been reached
        # After trial 1 succeeds (1/2=50%), still in burn-in
        # After trial 2 succeeds (1/3=33%), now past burn-in but 33%>20%
        # should abort at trial 2
        with self.assertRaises(PipelineAbortError):
            pipeline.run(n_trials=10, top_k=5)


class TestFailureReporting(unittest.TestCase):
    """Summary and JSON include failure information."""

    def setUp(self):
        self.df = _ohlcv(n=200)

    def test_summary_includes_failure_count(self):
        gen = _FailingGenerator(fail_on={0, 2})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=4, top_k=5)
        summary = result.summary()
        self.assertIn("Failed", summary)
        self.assertIn("2/4", summary)

    def test_summary_no_failure_line_when_clean(self):
        gen = _small_generator()
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
        )
        result = pipeline.run(n_trials=2, top_k=2)
        summary = result.summary()
        self.assertNotIn("Failed", summary)

    def test_failure_summary_breakdown(self):
        gen = _FailingGenerator(fail_on={0, 1})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=4, top_k=5)
        fs = result.failure_summary()
        self.assertIn("ValueError", fs)
        self.assertIn("2 total", fs)

    def test_failure_summary_empty(self):
        result = ResearchResult([], [], [])
        self.assertEqual(result.failure_summary(), "No failures.")

    def test_json_includes_failures(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=2, top_k=1)
        parsed = json.loads(result.to_json())
        self.assertIn("failures", parsed)
        self.assertEqual(len(parsed["failures"]), 1)
        self.assertIn("failed", parsed["summary"])
        self.assertEqual(parsed["summary"]["failed"], 1)
        self.assertEqual(parsed["summary"]["attempted"], 2)

    def test_json_failure_has_traceback(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=2, top_k=1)
        parsed = json.loads(result.to_json())
        f = parsed["failures"][0]
        self.assertIn("traceback", f)
        self.assertIn("ValueError", f["traceback"])


class TestLogging(unittest.TestCase):
    """Verify logger is called with exc_info on failures."""

    def setUp(self):
        self.df = _ohlcv(n=200)

    def test_warning_logged_with_exc_info(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        with self.assertLogs("research.pipeline", level="WARNING") as cm:
            pipeline.run(n_trials=2, top_k=1)
        # Check that the warning was logged with the error type
        log_output = "\n".join(cm.output)
        self.assertIn("Trial 0 failed", log_output)
        self.assertIn("ValueError", log_output)

    def test_completion_warning_on_failures(self):
        gen = _FailingGenerator(fail_on={0})
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        with self.assertLogs("research.pipeline", level="WARNING") as cm:
            pipeline.run(n_trials=4, top_k=1)
        log_output = "\n".join(cm.output)
        self.assertIn("trial failures", log_output)


class TestRepeatedFailures(unittest.TestCase):
    """All trials fail — verify graceful behavior."""

    def setUp(self):
        self.df = _ohlcv(n=200)

    def test_all_fail_with_abort_disabled(self):
        gen = _FailingGenerator(fail_on="all")
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=1.0,
        )
        result = pipeline.run(n_trials=5, top_k=3)
        self.assertEqual(len(result.all_trials), 0)
        self.assertEqual(len(result.approved), 0)
        self.assertEqual(len(result.selected), 0)
        self.assertEqual(len(result.failures), 5)

    def test_all_fail_with_abort_enabled(self):
        gen = _FailingGenerator(fail_on="all")
        pipeline = ResearchPipeline(
            self.df, generator=gen, seed=0,
            max_failure_rate=0.5,
        )
        with self.assertRaises(PipelineAbortError):
            pipeline.run(n_trials=20, top_k=5)


class TestBackwardCompatibility(unittest.TestCase):
    """Ensure old code that doesn't know about failures still works."""

    def test_result_without_failures_field(self):
        # Old-style construction: positional args only
        result = ResearchResult([], [], [])
        self.assertEqual(result.failures, [])
        self.assertEqual(result.n_requested, 0)

    def test_summary_no_failures_unchanged_format(self):
        result = ResearchResult([], [], [])
        s = result.summary()
        self.assertIn("0 trials", s)
        self.assertNotIn("Failed", s)

    def test_default_max_failure_rate(self):
        pipeline = ResearchPipeline(_ohlcv(100))
        self.assertEqual(pipeline.max_failure_rate, 0.5)


if __name__ == "__main__":
    unittest.main()


# ===========================================================================
#  RH-1 / C-01 / WF-P — legacy holdout evaluation (batch B2)
# ===========================================================================

import pytest  # noqa: E402

from engine.metrics import effective_periods  # noqa: E402
from engine.optimizer import OptimizationResult  # noqa: E402


@pytest.fixture
def holdout_spy(monkeypatch):
    """BayesianOptimizer returns scripted best params (strategy defaults plus
    any config params put in ``chosen``) and records the strategy class; the
    holdout Backtester run's config, frame and signals are recorded."""
    import research.pipeline as rp
    from engine.backtest import Backtester as RealBT
    chosen, picked, seen = {}, [], []

    class Bayes:
        def __init__(self, strategy_cls, space, df, cfg=None, **k):
            self.cls, self.df, self.cfg = strategy_cls, df, cfg

        def run(self, **k):
            params = dict(chosen)
            picked.append((self.cls, params))
            res = RealBT(self.cfg).run(self.df, self.cls(params)(self.df))
            return OptimizationResult(best_params=params, best_metric=0.0, best_result=res,
                                      all_runs=pd.DataFrame([{**params, "sharpe": 0.0}]),
                                      n_trials=1)

    class Spy(RealBT):
        def run(self, df, signals, param_schedule=None):
            seen.append((self.cfg, df, signals))
            return super().run(df, signals, param_schedule)

    monkeypatch.setattr(rp, "BayesianOptimizer", Bayes)
    monkeypatch.setattr(rp, "Backtester", Spy)
    _approve_all(monkeypatch)   # C-02: the holdout runs only for selected strategies
    return chosen, picked, seen


def _approve_all(monkeypatch):
    """Make every trial APPROVED so that it can be selected (tests of the
    locked holdout, which runs for selected strategies only)."""
    import research.pipeline as rp

    def approve(self, evidence):
        return ApprovalDecision(decision="APPROVED", confidence=1.0, reasons=["+forced"],
                                evidence=evidence, n_checks_run=1, n_checks_possible=1)

    monkeypatch.setattr(rp.StrategyValidator, "validate", approve)


def test_holdout_applies_selected_config_params(holdout_spy):
    """RH-1. The holdout must run the strategy that was selected, including
    its config params; the old path ran Backtester(self.cfg) and dropped them."""
    chosen, _, seen = holdout_spy
    chosen.update({"stop_loss_pct": 0.03, "position_mode": "one_position_only"})
    df = _ohlcv(n=300)
    pipe = ResearchPipeline(df, generator=_small_generator(), holdout=0.3, seed=0)
    pipe.run(n_trials=1, top_k=1)
    assert seen, "holdout backtest did not run"
    cfg = seen[-1][0]
    assert cfg.stop_loss_pct == 0.03
    assert cfg.position_mode.value == "one_position_only"


def test_holdout_signals_are_warm_and_single_p(holdout_spy):
    """C-01 for the holdout: the signals on holdout bars equal the selected
    strategy's signals computed on the full series (no warm-up restart at the
    split). WF-P: one P, from the full index, for the whole pipeline."""
    _, picked, seen = holdout_spy
    df = _ohlcv(n=300)
    pipe = ResearchPipeline(df, generator=_small_generator(), holdout=0.3, seed=0)
    pipe.run(n_trials=1, top_k=1)
    cfg, test_df, signals = seen[-1]
    cls, params = picked[-1]
    assert test_df.index.equals(df.index[210:])
    full = cls(params)(df)["signal"]
    np.testing.assert_array_equal(signals["signal"].values, full.iloc[210:].values)
    assert cfg.periods_per_year == effective_periods(0, df.index)


def test_overlapping_validation_config_rejected_up_front():
    """A-25: a research config whose walk-forward steps overlap fails when
    the pipeline is built, not inside every trial."""
    with pytest.raises(ValueError, match="overlapping"):
        ResearchPipeline(_ohlcv(n=300), generator=_small_generator(), research_mode=True,
                         validation_config={"train_bars": 100, "test_bars": 50, "step_bars": 25})


def test_rank_score_dsr_is_a_probability():
    """A-27: DSR is a probability in [0, 1]; with weights 0.6/0.4 a trial
    with robustness 100 and DSR 1 scores 0.6 + 0.4 = 1.0 (old: DSR / 2 ->
    0.8); DSR 0.5 -> 0.6*0.5 + 0.4*0.5 = 0.5 for robustness 50."""
    from types import SimpleNamespace
    pipe = ResearchPipeline(_ohlcv(n=120), generator=_small_generator(), seed=0)
    def t(rob, d):   # ranking uses the pipeline DSR (C-02)
        return SimpleNamespace(robustness=rob, pipeline_deflated_sharpe=d)
    assert pipe._rank_score(t(100.0, 1.0)) == pytest.approx(1.0)
    assert pipe._rank_score(t(50.0, 0.5)) == pytest.approx(0.5)
    assert pipe._rank_score(t(0.0, -0.2)) == 0.0


# ── Batch B7: A-06 / E-05 / N-04 ─────────────────────────────────────

class TestCandidateSpaces:
    """A-06: the candidate carries a discrete grid (the indicators' declared
    values, for grid / walk-forward search) separate from the Bayesian space
    (ranges). E-05: a grid larger than max_grid_size is a seeded subsample
    of max_grid_size combinations."""

    def test_grid_uses_declared_values_not_ranges(self):
        from indicators import BollingerBands, SMACrossover
        gen = StrategyGenerator(pool=[SMACrossover(), BollingerBands()], min_k=2, max_k=2,
                                seed=0, max_grid_size=10**6)
        cand = gen.generate(_ohlcv(n=200))
        grid = cand.grid
        assert grid["sma_crossover__fast"] == [10, 20, 30]
        assert grid["bollinger_bands__num_std"] == [1.5, 2.0, 2.5]
        assert all(isinstance(v, list) for v in grid.values())
        assert cand.param_grid["sma_crossover__fast"] == (10, 30)   # Bayesian space unchanged

    def test_grid_subsampled_to_max_grid_size(self):
        from indicators import BollingerBands, SMACrossover
        kw = dict(pool=[SMACrossover(), BollingerBands()], min_k=2, max_k=2, max_grid_size=25)
        a = StrategyGenerator(seed=3, **kw).generate(_ohlcv(n=200)).grid
        b = StrategyGenerator(seed=3, **kw).generate(_ohlcv(n=200)).grid
        assert isinstance(a, list) and len(a) == 25 and a == b
        assert len({tuple(sorted(c.items(), key=str)) for c in a}) == 25   # no duplicates
        full = StrategyGenerator(seed=3, **{**kw, "max_grid_size": 10**9}).generate(
            _ohlcv(n=200)).grid
        for c in a:                                       # every combo is in the product
            assert all(c[k] in full[k] for k in full)

    def test_max_grid_size_does_not_change_indicator_sampling(self):
        """The subsample uses its own random stream: the same seed gives the
        same indicator combinations whatever max_grid_size is."""
        from indicators import build_pool
        names = []
        for mg in (10**9, 20):
            g = StrategyGenerator(pool=build_pool(), seed=5, max_grid_size=mg)
            names.append([g.generate(_ohlcv(n=200)).indicator_names for _ in range(4)])
        assert names[0] == names[1]

    def test_research_mode_walk_forward_gets_the_grid(self, monkeypatch):
        import research.pipeline as rp
        seen = []
        real = rp.WalkForwardOptimizer

        class Spy(real):
            def __init__(self, cls, grid, *a, **k):
                seen.append(grid)
                super().__init__(cls, grid, *a, **k)

        monkeypatch.setattr(rp, "WalkForwardOptimizer", Spy)
        gen = _small_generator(max_grid_size=8)
        pipe = ResearchPipeline(_ohlcv(n=400), generator=gen, research_mode=True, seed=0,
                                validation_config={"train_bars": 150, "test_bars": 50,
                                                   "min_folds": 1})
        res = pipe.run(n_trials=1, top_k=1)
        assert seen and isinstance(seen[0], list) and len(seen[0]) == 8
        assert all(not isinstance(v, (tuple, str)) or k == "position_mode"
                   for c in seen[0] for k, v in c.items() if v is not None)
        t = res.all_trials[0]
        assert t.trial_accounting.parameter_combinations_tested == 8

    def test_bayesian_path_counts_attempted_trials(self, monkeypatch):
        """N-04 (non-walk-forward part): the research Bayesian path's trial
        accounting is 1 combination + the Bayesian trials attempted (100),
        not a size estimate of the Bayesian ranges."""
        pipe = ResearchPipeline(_ohlcv(n=300), generator=_small_generator(), seed=0)
        t = pipe.run(n_trials=1, top_k=1).all_trials[0]
        acc = t.trial_accounting
        assert acc.bayesian_trials == 100 and acc.parameter_combinations_tested == 0
        assert acc.indicator_combinations_attempted == 1


# ── Batch B8: C-02 / C-08 rule / N-01 ────────────────────────────────

@pytest.fixture
def scripted_bayes(monkeypatch):
    """Each candidate's Bayesian search is scripted: 10 attempted trials with
    trial Sharpes [s0 .. s3] (completed) and the best = SMA defaults run on
    the training frame. Records the holdout runs and the DSR calls."""
    import research.pipeline as rp
    from engine.backtest import Backtester as RealBT
    from models.institutional import TrialAccounting
    sharpes = iter([[0.1, 0.5, 0.9, 1.3], [0.2, 0.4, 0.6, 0.8], [1.0, 1.1, 1.2, 1.5]] * 10)
    holdout_runs, dsr_calls = [], []

    class Bayes:
        def __init__(self, strategy_cls, space, df, cfg=None, **k):
            self.cls, self.df, self.cfg = strategy_cls, df, cfg

        def run(self, **k):
            res = RealBT(self.cfg).run(self.df, self.cls({})(self.df))
            s = next(sharpes)
            # best_metric is the best result's own Sharpe (as in the real optimizer)
            return OptimizationResult(
                best_params={}, best_metric=float(res.metrics["sharpe"]), best_result=res,
                all_runs=pd.DataFrame({"sharpe": s}), n_trials=10,
                trial_accounting=TrialAccounting(bayesian_trials=10))

    class Spy(RealBT):
        def run(self, df, signals, param_schedule=None):
            holdout_runs.append(df.index[0])
            return super().run(df, signals, param_schedule)

    real_dsr = rp.deflated_sharpe

    def dsr_spy(**k):
        dsr_calls.append(k)
        return real_dsr(**k)

    monkeypatch.setattr(rp, "BayesianOptimizer", Bayes)
    monkeypatch.setattr(rp, "Backtester", Spy)
    monkeypatch.setattr(rp, "deflated_sharpe", dsr_spy)
    return holdout_runs, dsr_calls


def test_pipeline_dsr_deflates_over_all_candidates(scripted_bayes):
    """C-02: N = sum over candidates of (1 combination + 10 Bayesian trials)
    + 2 manual reruns = 3 * 11 + 2 = 35; dispersion = std (ddof 1) of all 12
    pooled trial Sharpes. Candidate-level DSR: N = 1 + 10 = 11 (C-08 rule,
    +1 on every path; old Bayesian path: 10)."""
    _, calls = scripted_bayes
    pipe = ResearchPipeline(_ohlcv(n=300), generator=_small_generator(), seed=0,
                            manual_reruns=2)
    res = pipe.run(n_trials=3, top_k=3)
    pooled = np.array([0.1, 0.5, 0.9, 1.3, 0.2, 0.4, 0.6, 0.8, 1.0, 1.1, 1.2, 1.5])
    cand = [c for c in calls if c["n_trials"] == 11]
    pipe_calls = [c for c in calls if c["n_trials"] == 35]
    assert len(cand) == 3 and len(pipe_calls) == 3
    for c in pipe_calls:
        assert c["sharpe_std"] == pytest.approx(np.std(pooled, ddof=1), rel=1e-12)
    assert res.trial_accounting.total_effective_trials == 35
    assert res.validation_report["selection_deflation"]["n_trials"] == 35
    for t in res.all_trials:   # (a higher N does not always lower the DSR: the
        assert t.pipeline_deflated_sharpe is not None   # pooled dispersion differs)


def test_locked_holdout_runs_once_for_selected_only(scripted_bayes, monkeypatch):
    """C-02: 3 candidates, top_k = 1: the holdout backtest runs exactly once,
    for the selected strategy; the others have no holdout metrics; the trial
    evidence is in-sample (train length)."""
    holdout_runs, _ = scripted_bayes
    _approve_all(monkeypatch)
    df = _ohlcv(n=300)
    pipe = ResearchPipeline(df, generator=_small_generator(), holdout=0.3, seed=0)
    res = pipe.run(n_trials=3, top_k=1)
    split = df.index[210]
    assert holdout_runs.count(split) == 1
    assert len(res.selected) == 1 and res.selected[0].holdout_metrics is not None
    others = [t for t in res.all_trials if t.trial_id != res.selected[0].trial_id]
    assert all(t.holdout_metrics is None for t in others)
    assert all(len(t.equity_curve) == 210 and not t.is_holdout for t in res.all_trials)


def test_holdout_data_cannot_change_the_selection(scripted_bayes, monkeypatch):
    """C-02: selection and approval use train evidence only, so replacing
    the holdout bars by different prices leaves the selection, approvals
    and rank inputs unchanged (old: every candidate was ranked on the
    holdout)."""
    _approve_all(monkeypatch)
    df = _ohlcv(n=300, seed=1)
    alt = df.copy()
    alt.iloc[210:, :4] = alt.iloc[210:, :4].values[::-1]   # different holdout path
    out = []
    for frame in (df, alt):
        pipe = ResearchPipeline(frame, generator=_small_generator(), holdout=0.3, seed=0)
        r = pipe.run(n_trials=3, top_k=2)
        out.append(([t.trial_id for t in r.selected],
                    [(t.sharpe, t.robustness, t.pipeline_deflated_sharpe) for t in r.all_trials]))
    assert out[0] == out[1]


def test_locked_final_holdout_config(scripted_bayes):
    df = _ohlcv(n=300)
    p = ResearchPipeline(df, generator=_small_generator(), seed=0,
                         validation_config={"locked_final_holdout": 0.2})
    assert p.holdout == 0.2 and len(p._test) == 60
    with pytest.raises(ValueError, match="disagree"):
        ResearchPipeline(df, generator=_small_generator(), holdout=0.3,
                         validation_config={"locked_final_holdout": 0.2})


def test_uncomputable_dsr_is_none_not_zero(scripted_bayes, monkeypatch):
    """N-01: a NaN DSR is reported as None (to_dict null), not 0.0, and
    earns no rank credit explicitly."""
    import research.pipeline as rp
    monkeypatch.setattr(rp, "deflated_sharpe", lambda **k: float("nan"))
    pipe = ResearchPipeline(_ohlcv(n=300), generator=_small_generator(), seed=0)
    t = pipe.run(n_trials=1, top_k=1).all_trials[0]
    assert t.deflated_sharpe is None and t.pipeline_deflated_sharpe is None
    d = t.to_dict()
    assert d["deflated_sharpe"] is None and d["pipeline_deflated_sharpe"] is None
    assert pipe._rank_score(t) == pytest.approx(
        pipe.rank_weights[0] * (t.robustness or 0.0) / 100.0)


def test_research_service_passes_none_through():
    from services.research_service import _round
    assert _round(None, 4) is None and _round(0.123456, 4) == 0.1235


# ── B8 review conditions ─────────────────────────────────────────────

def _fingerprint(r):
    return ([t.trial_id for t in r.selected], [t.trial_id for t in r.approved],
            [(t.sharpe, t.robustness, t.deflated_sharpe, t.pipeline_deflated_sharpe,
              t.decision, tuple(t.approval.reasons)) for t in r.all_trials],
            r.trial_accounting.total_effective_trials)


@pytest.mark.parametrize("research_mode", [False, True], ids=["bayesian", "walk_forward"])
def test_nan_poisoned_holdout_does_not_change_anything(research_mode, scripted_bayes):
    """C-02: with real approval, a holdout whose prices are all NaN gives the
    same selection, approvals, reasons, DSRs and N as a clean holdout: the
    holdout is never read before selection."""
    df = _ohlcv(n=400, seed=3)
    bad = df.copy()
    bad.iloc[280:, :4] = np.nan
    vc = {"train_bars": 120, "test_bars": 40, "min_folds": 1}
    out = []
    for frame in (df, bad):
        pipe = ResearchPipeline(frame, generator=_small_generator(max_grid_size=4), holdout=0.3,
                                seed=0, research_mode=research_mode, validation_config=vc,
                                max_failure_rate=1.0)
        try:
            out.append(_fingerprint(pipe.run(n_trials=3, top_k=2)))
        except ValueError:   # only the holdout evaluation of a selected strategy may fail
            out.append("holdout-evaluated")
    assert out[0] == out[1] or out[1] == "holdout-evaluated" and not out[0][0]


def test_failed_candidates_count_in_n(scripted_bayes, monkeypatch):
    """C-08 raw-attempted rule: a candidate whose search fails was still
    tried: 2 ok (11 each) + 1 failed (1) + 0 reruns = 23."""
    import research.pipeline as rp
    real = rp.ResearchPipeline._run_trial

    def flaky(self, i):
        if i == 1:
            return None, rp.TrialFailure(i, "ValueError", "boom", "")
        return real(self, i)

    monkeypatch.setattr(rp.ResearchPipeline, "_run_trial", flaky)
    res = ResearchPipeline(_ohlcv(n=300), generator=_small_generator(), seed=0,
                           max_failure_rate=1.0).run(n_trials=3, top_k=1)
    assert res.trial_accounting.total_effective_trials == 23


def test_aborted_run_does_not_touch_the_holdout(scripted_bayes, monkeypatch):
    import research.pipeline as rp
    holdout_runs, _ = scripted_bayes
    _approve_all(monkeypatch)
    real = rp.ResearchPipeline._run_trial
    monkeypatch.setattr(rp.ResearchPipeline, "_run_trial",
                        lambda self, i: real(self, i) if i == 0
                        else (None, rp.TrialFailure(i, "ValueError", "x", "")))
    df = _ohlcv(n=300)
    pipe = ResearchPipeline(df, generator=_small_generator(), holdout=0.3, seed=0,
                            max_failure_rate=0.3)
    with pytest.raises(rp.PipelineAbortError) as ei:
        pipe.run(n_trials=5, top_k=1)
    assert ei.value.partial_result.selected               # something was selected ...
    assert df.index[210] not in holdout_runs              # ... but the holdout stayed locked
    assert all(t.holdout_metrics is None for t in ei.value.partial_result.selected)


def test_seeded_pipeline_is_reproducible():
    """The pipeline seed reaches the Bayesian search (seed + trial id)."""
    runs = [_fingerprint(ResearchPipeline(_ohlcv(n=250), generator=_small_generator(), seed=7)
                         .run(n_trials=1, top_k=1)) for _ in range(2)]
    assert runs[0] == runs[1]


@pytest.mark.parametrize("kw", [{"holdout": 1.0}, {"holdout": -0.1},
                                {"validation_config": {"locked_final_holdout": 1.5}}])
def test_holdout_fraction_must_be_in_unit_interval(kw):
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        ResearchPipeline(_ohlcv(n=100), generator=_small_generator(), **kw)


def test_cli_prints_none_values(monkeypatch, capsys):
    """N-01: the CLI prints n/a for an uncomputable DSR / untested robustness
    (old: TypeError on format), and the pipeline DSR and holdout Sharpe."""
    import argparse

    import main
    out = {"summary": "s", "selected": [{
        "trial_id": 0, "indicator_names": ["a"], "best_params": {}, "sharpe": 1.0,
        "deflated_sharpe": None, "pipeline_deflated_sharpe": None, "robustness": None,
        "decision": "REVIEW", "is_holdout": False, "holdout_sharpe": 0.5}]}

    class Svc:
        def run(self, cfg):
            return out

    monkeypatch.setattr(main, "ResearchService", Svc)
    args = argparse.Namespace(data="x.csv", capital=1e4, commission=0.0, slippage=0.0,
                              trials=1, top_k=1, holdout=0.0, min_indicators=1,
                              max_indicators=2, indicator_corr=0.7, strategy_corr=0.8,
                              max_grid=10, seed=0, json=False, save_json=None)
    main.cmd_research(args)
    text = capsys.readouterr().out
    assert "n/a (pipeline)" in text and "Robustness : n/a" in text and "+0.5000" in text
