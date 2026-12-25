"""Shared preparation logic for strategy-based services.

Every strategy service performs the same choreography before touching the
engine: validate the execution model, resolve the strategy class, build a
BacktestConfig from request fields, and load the dataset bundle. This
base class centralises it so the request -> engine translation cannot
drift between services.
"""
from __future__ import annotations

from config import BacktestConfig
from engine.backtest import config_data_requirements
from models.data_requirements import check_requirements
from models.institutional import DatasetBundle
from services.config_builder import build_config, ensure_supported_execution_model
from services.data_service import load_bundle
from strategy import BaseStrategy


class EngineService:
    """Base for services that resolve a strategy and run the engine."""

    def __init__(self, registry) -> None:
        self._registry = registry

    def _prepare(
        self,
        req,
        overrides: dict[str, type[BaseStrategy]] | None = None,
    ) -> tuple[type[BaseStrategy], BacktestConfig, DatasetBundle]:
        """Validate the request and return (strategy_cls, cfg, bundle)."""
        ensure_supported_execution_model(req.execution_model)
        strategy_cls = self._registry.resolve(
            req.strategy_name, overrides=overrides,
        )
        cfg = build_config(
            req.capital, req.commission, req.slippage,
            position_mode=req.position_mode,
            stop_loss_pct=req.stop_loss_pct,
            take_profit_pct=req.take_profit_pct,
            cost_model_type=req.cost_model_type,
            cost_model_params=req.cost_model_params,
            risk_manager_params=req.risk_manager_params,
            risk_free_rate=req.risk_free_rate,
            close_on_end=req.close_on_end,
            compute_regimes=req.compute_regimes,
            volume_limit=req.volume_limit,
            periods_per_year=req.periods_per_year,
        )
        bundle = load_bundle(
            req.data_path,
            dataset_ref=req.dataset_ref,
            research_mode=req.research_mode,
        )
        # A-new-1: refuse components that need data this dataset lacks.
        check_requirements(
            {**strategy_cls.data_requirement_sources(), **config_data_requirements(cfg)},
            bundle.capabilities,
        )
        return strategy_cls, cfg, bundle
