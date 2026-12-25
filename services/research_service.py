"""ResearchService — automated strategy research pipeline."""
from __future__ import annotations

from engine.backtest import config_data_requirements
from indicators.pool import eligible_pool
from models.data_requirements import check_requirements
from models.institutional import ValidationConfig
from research.generator import StrategyGenerator
from research.pipeline import ResearchPipeline
from services.config_builder import build_config, ensure_supported_execution_model
from services.data_service import load_bundle
from storage.integration import auto_persist
from storage.manifest import capture_data_identity

from .requests import ResearchConfig
from .responses import (
    ResearchInternals,
    ResearchResponse,
    SelectedStrategyDetail,
)


class ResearchService:
    """Runs the full generate -> optimise -> validate -> select pipeline.

    CLI -> ResearchService -> ResearchPipeline -> Engine.
    """

    def run(self, cfg: ResearchConfig) -> ResearchResponse:
        """Execute the research pipeline and return a typed response."""
        ensure_supported_execution_model(cfg.execution_model)
        bt_cfg = build_config(
            cfg.capital, cfg.commission, cfg.slippage,
            position_mode=cfg.position_mode,
            stop_loss_pct=cfg.stop_loss_pct,
            take_profit_pct=cfg.take_profit_pct,
            cost_model_type=cfg.cost_model_type,
            cost_model_params=cfg.cost_model_params,
            risk_manager_params=cfg.risk_manager_params,
            risk_free_rate=cfg.risk_free_rate,
            close_on_end=cfg.close_on_end,
            compute_regimes=cfg.compute_regimes,
            volume_limit=cfg.volume_limit,
            periods_per_year=cfg.periods_per_year,
        )
        # Hash a plain-file source before it is loaded (N2).
        data_identity_pre = capture_data_identity(cfg)
        bundle = load_bundle(
            cfg.data_path,
            dataset_ref=cfg.dataset_ref,
            research_mode=cfg.research_mode,
        )
        df = bundle.data
        validation_config = ValidationConfig.from_dict(cfg.validation_config)

        # A-new-1: engine features and the indicator pool must fit the data.
        check_requirements(config_data_requirements(bt_cfg), bundle.capabilities)
        pool = eligible_pool(bundle.capabilities)
        dataset_lineage = {**(bundle.dataset_lineage or {}),
                           "indicator_pool": [ind.name for ind in pool]}

        gen = StrategyGenerator(
            pool=pool,
            min_k=cfg.min_indicators,
            max_k=cfg.max_indicators,
            corr_threshold=cfg.indicator_corr,
            max_grid_size=cfg.max_grid,
            seed=cfg.seed,
        )

        pipeline = ResearchPipeline(
            df,
            generator=gen,
            cfg=bt_cfg,
            holdout=cfg.holdout / 100.0,
            return_corr_threshold=cfg.strategy_corr,
            seed=cfg.seed,
            validation_config=validation_config,
            dataset_lineage_present=bundle.approval_eligible,
            research_mode=cfg.research_mode,
            manual_reruns=cfg.manual_reruns,
        )

        result = pipeline.run(
            n_trials=cfg.trials, top_k=cfg.top_k, progress=True,
        )

        selected_details = [
            SelectedStrategyDetail(
                trial_id=t.trial_id,
                indicator_names=list(t.indicator_names),
                best_params=t.best_params,
                sharpe=round(t.sharpe, 4),
                deflated_sharpe=_round(t.deflated_sharpe, 4),
                robustness=_round(t.robustness, 2),
                decision=t.decision,
                is_holdout=t.is_holdout,
                pipeline_deflated_sharpe=_round(t.pipeline_deflated_sharpe, 4),
                holdout_sharpe=_round((t.holdout_metrics or {}).get("sharpe"), 4),
            )
            for t in result.selected
        ]

        response = ResearchResponse(
            data_path=cfg.data_path,
            trials=cfg.trials,
            top_k=cfg.top_k,
            holdout_pct=cfg.holdout,
            summary=result.summary(),
            total_trials=len(result.all_trials),
            approved_count=len(result.approved),
            selected_count=len(result.selected),
            failed_count=len(result.failures),
            selected=selected_details,
            dataset_lineage=dataset_lineage,
            validation_report=result.validation_report,
            trial_accounting=result.trial_accounting.to_dict(),
            lineage_status=bundle.lineage_status,
            approval_eligible=bundle.approval_eligible and cfg.research_mode,
            internals=ResearchInternals(research_result=result),
        )
        response.experiment_id = auto_persist(
            response, request=cfg, config=bt_cfg, data_identity_pre=data_identity_pre,
        )
        return response


def _round(x, nd: int):
    """Round, keeping None (not computed / not tested) as None (N-01)."""
    return None if x is None else round(float(x), nd)
