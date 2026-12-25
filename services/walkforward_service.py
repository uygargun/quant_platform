"""WalkForwardService — rolling out-of-sample validation."""
from __future__ import annotations

from engine.walkforward import WalkForwardOptimizer
from services._base import EngineService
from storage.integration import auto_persist
from storage.manifest import capture_data_identity
from strategy import BaseStrategy

from .requests import WalkForwardRequest
from .responses import WalkForwardInternals, WalkForwardResponse


class WalkForwardService(EngineService):
    """Runs walk-forward optimization over strategy parameters.

    CLI -> WalkForwardService -> WalkForwardOptimizer -> Engine.
    """

    def run(
        self,
        req: WalkForwardRequest,
        *,
        overrides: dict[str, type[BaseStrategy]] | None = None,
    ) -> WalkForwardResponse:
        """Execute walk-forward optimization and return a typed response."""
        # Hash a plain-file source before it is loaded (N2).
        data_identity_pre = capture_data_identity(req)
        strategy_cls, cfg, bundle = self._prepare(req, overrides)
        df = bundle.data

        wfo = WalkForwardOptimizer(
            strategy_cls=strategy_cls,
            param_grid=req.param_grid,
            df=df,
            cfg=cfg,
            train_bars=req.train_bars,
            test_bars=req.test_bars,
            embargo_bars=req.embargo_bars,
            n_jobs=req.n_jobs,
        )
        wf_result = wfo.run(
            target=req.target,
            maximize=not req.minimize,
        )

        response = WalkForwardResponse(
            strategy=req.strategy_name,
            data_path=req.data_path,
            target=req.target,
            minimize=req.minimize,
            n_folds=len(wf_result.windows),
            train_bars=req.train_bars,
            test_bars=req.test_bars,
            embargo_bars=req.embargo_bars,
            metrics=wf_result.metrics,
            is_oos_ratio=wf_result.is_oos_ratio,
            param_stability_cv=wf_result.param_stability_cv,
            summary=wf_result.summary(),
            dataset_lineage=bundle.dataset_lineage,
            lineage_status=bundle.lineage_status,
            approval_eligible=bundle.approval_eligible,
            internals=WalkForwardInternals(wf_result=wf_result),
        )
        response.experiment_id = auto_persist(
            response, request=req, config=cfg, overrides_used=bool(overrides),
            data_identity_pre=data_identity_pre,
        )
        return response
