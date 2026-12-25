"""Cross-boundary contract tests for cost-unit semantics.

The platform convention: ``commission`` and ``slippage`` on requests, the
CLI, and the UI are **percent** (0.05 = 0.05%). ``build_config`` converts
percent -> bps for the cost models (0.05% == 5 bps).

These tests pin that convention across every boundary so a unit mismatch
(like the CLI once documenting bps) cannot silently reappear.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import main as backtest_cli
from engine.costs import FlatCost
from services.config_builder import build_config
from services.requests import (
    BacktestRequest,
    BayesianOptimizationRequest,
    MonteCarloRequest,
    OptimizationRequest,
    ResearchConfig,
    WalkForwardRequest,
)


class TestBuildConfigUnits:
    def test_percent_to_bps_conversion(self):
        """0.05% commission + 0.02% slippage -> 7 bps flat cost."""
        cfg = build_config(10_000, 0.05, 0.02)
        assert isinstance(cfg.cost_model, FlatCost)
        assert cfg.cost_model.bps == 7.0

    def test_zero_costs(self):
        cfg = build_config(10_000, 0.0, 0.0)
        assert isinstance(cfg.cost_model, FlatCost)
        assert cfg.cost_model.bps == 0.0

    def test_one_percent_is_100_bps(self):
        cfg = build_config(10_000, 1.0, 0.0)
        assert cfg.cost_model.bps == 100.0


class TestCliDefaultsMatchServiceConvention:
    """The CLI passes args.commission straight into requests, so its
    defaults must be expressed in percent, matching the request defaults."""

    def _parse(self, argv: list[str]):
        return backtest_cli.build_parser().parse_args(argv)

    def test_run_defaults_are_percent(self):
        args = self._parse(["run", "sma_cross", "data/sample.csv"])
        assert args.commission == BacktestRequest.commission
        assert args.slippage == BacktestRequest.slippage

    def test_research_defaults_are_percent(self):
        args = self._parse(["research", "data/sample.csv"])
        assert args.commission == ResearchConfig.commission
        assert args.slippage == ResearchConfig.slippage

    def test_cli_default_produces_single_digit_bps(self):
        """End-to-end: default CLI args must yield realistic (<50 bps) costs,
        not the 700 bps a percent/bps mixup produces."""
        args = self._parse(["run", "sma_cross", "data/sample.csv"])
        cfg = build_config(args.capital, args.commission, args.slippage)
        assert isinstance(cfg.cost_model, FlatCost)
        assert cfg.cost_model.bps < 50.0


class TestExecutionModelGuard:
    """Unsupported execution models must be rejected loudly, not ignored."""

    def test_none_is_allowed(self):
        from services.config_builder import ensure_supported_execution_model
        ensure_supported_execution_model(None)  # no raise

    def test_default_next_open_is_allowed(self):
        from models.institutional import ExecutionModel
        from services.config_builder import ensure_supported_execution_model
        ensure_supported_execution_model(ExecutionModel())
        ensure_supported_execution_model({"name": "next_open"})

    def test_other_models_raise(self):
        import pytest

        from services.config_builder import ensure_supported_execution_model
        with pytest.raises(ValueError, match="not supported"):
            ensure_supported_execution_model({"name": "impact", "params": {"sigma": 0.1}})
        with pytest.raises(ValueError, match="not supported"):
            ensure_supported_execution_model(
                {"name": "next_open", "params": {"spread_bps": 2.0}}
            )

    def test_service_rejects_before_running(self):
        import pytest

        from services import STRATEGIES, BacktestRequest, BacktestService
        req = BacktestRequest(
            strategy_name="sma_cross",
            data_path="data/sample.csv",
            execution_model={"name": "impact"},
        )
        with pytest.raises(ValueError, match="not supported"):
            BacktestService(STRATEGIES).run(req)


class TestRequestDefaultParity:
    """All request types must agree on the default cost convention."""

    def test_all_requests_share_percent_defaults(self):
        for req_cls in (
            BacktestRequest,
            MonteCarloRequest,
            OptimizationRequest,
            BayesianOptimizationRequest,
            WalkForwardRequest,
            ResearchConfig,
        ):
            assert req_cls.commission == 0.05, req_cls.__name__
            assert req_cls.slippage == 0.02, req_cls.__name__
