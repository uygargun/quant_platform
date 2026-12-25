"""OptimizationService — grid-search parameter optimization."""
from __future__ import annotations

import math

from engine import GridOptimizer
from services._base import EngineService
from storage.integration import auto_persist
from storage.manifest import capture_data_identity
from strategy import BaseStrategy

from .requests import OptimizationRequest
from .responses import OptimizationInternals, OptimizationResponse


class OptimizationService(EngineService):
    """Runs a grid optimization over strategy parameters.

    CLI -> OptimizationService -> GridOptimizer -> Engine.
    """

    def run(
        self,
        req: OptimizationRequest,
        *,
        overrides: dict[str, type[BaseStrategy]] | None = None,
    ) -> OptimizationResponse:
        """Execute grid search and return a typed response."""
        # Hash a plain-file source before it is loaded (N2).
        data_identity_pre = capture_data_identity(req)
        strategy_cls, cfg, bundle = self._prepare(req, overrides)
        df = bundle.data

        total_combos = 1
        for v in req.param_grid.values():
            total_combos *= len(v)

        opt = GridOptimizer(
            strategy_cls, req.param_grid, df, cfg=cfg, n_jobs=req.n_jobs,
            manual_reruns=req.manual_reruns,
        )
        result = opt.run(target=req.target, maximize=not req.minimize)

        deflated_sharpe = None
        if not math.isnan(result.deflated_sharpe):
            deflated_sharpe = round(result.deflated_sharpe, 6)

        top_runs = None
        top_runs_text = None
        if req.top > 0:
            top_df = result.all_runs.head(req.top)
            top_runs = top_df.to_dict(orient="records")
            top_runs_text = top_df.to_string(index=False)

        response = OptimizationResponse(
            strategy=req.strategy_name,
            data_path=req.data_path,
            target=req.target,
            minimize=req.minimize,
            total_combinations=total_combos,
            best_params=result.best_params,
            best_metric=round(result.best_metric, 6),
            best_result_summary=result.best_result.summary(),
            deflated_sharpe=deflated_sharpe,
            top_runs=top_runs,
            top_runs_text=top_runs_text,
            dataset_lineage=bundle.dataset_lineage,
            trial_accounting=result.trial_accounting.to_dict(),
            lineage_status=bundle.lineage_status,
            approval_eligible=bundle.approval_eligible,
            internals=OptimizationInternals(opt_result=result),
        )
        response.experiment_id = auto_persist(
            response, request=req, config=cfg, overrides_used=bool(overrides),
            data_identity_pre=data_identity_pre,
        )
        return response
