"""MonteCarloService — runs backtest + Monte Carlo simulation."""
from __future__ import annotations

import numpy as np

from engine import Backtester
from engine.montecarlo import run_montecarlo
from models.institutional import TrialAccounting
from services._base import EngineService
from storage.integration import auto_persist
from storage.manifest import capture_data_identity
from strategy import BaseStrategy

from .requests import MonteCarloRequest
from .responses import (
    MonteCarloInternals,
    MonteCarloResponse,
    MonteCarloStats,
)


class MonteCarloService(EngineService):
    """Runs a backtest then resamples the equity curve.

    CLI -> MonteCarloService -> Engine + montecarlo module.
    """

    def run(
        self,
        req: MonteCarloRequest,
        *,
        overrides: dict[str, type[BaseStrategy]] | None = None,
    ) -> MonteCarloResponse:
        """Execute backtest + Monte Carlo and return a typed response."""
        # Requests (and API, CLI, UI) give ruin as a positive loss fraction
        # (0.5 = -50% drawdown); the engine takes the negative drawdown level.
        if not 0.0 < req.ruin_threshold <= 1.0:
            raise ValueError(
                f"ruin_threshold must be a loss fraction in (0, 1] "
                f"(e.g. 0.5 = -50% drawdown), got {req.ruin_threshold}"
            )
        # Hash a plain-file source before it is loaded (N2).
        data_identity_pre = capture_data_identity(req)
        strategy_cls, cfg, bundle = self._prepare(req, overrides)
        df = bundle.data
        signals = strategy_cls(req.params)(df)
        result = Backtester(cfg).run(df, signals)

        mc = run_montecarlo(
            result.equity_curve,
            n_paths=req.n_paths,
            method=req.method,
            block_size=req.block_size,
            ruin_threshold=-req.ruin_threshold,
            seed=req.seed,
        )

        # Medians over paths (A-07): the per-path arrays are unsorted, so
        # indexing element n // 2 would report one arbitrary path.
        stats = MonteCarloStats(
            median_final_return=round(float(np.median(mc.final_returns)), 6),
            mean_final_return=round(float(mc.final_returns.mean()), 6),
            p5_final_return=round(
                float(mc.percentiles[5].iloc[-1] / mc.initial_capital - 1), 6,
            ),
            p95_final_return=round(
                float(mc.percentiles[95].iloc[-1] / mc.initial_capital - 1), 6,
            ),
            median_max_drawdown=round(float(np.median(mc.max_drawdowns)), 6),
            worst_max_drawdown=round(float(mc.max_drawdowns.min()), 6),
            prob_ruin=round(mc.prob_ruin, 6),
        )

        response = MonteCarloResponse(
            strategy=req.strategy_name,
            data_path=req.data_path,
            params=req.params,
            n_paths=req.n_paths,
            method=req.method,
            backtest_summary=result.summary(),
            montecarlo_summary=mc.summary(),
            stats=stats,
            dataset_lineage=bundle.dataset_lineage,
            trial_accounting=TrialAccounting().to_dict(),
            lineage_status=bundle.lineage_status,
            approval_eligible=bundle.approval_eligible,
            internals=MonteCarloInternals(
                result=result,
                mc=mc,
            ),
        )
        response.experiment_id = auto_persist(
            response, request=req, config=cfg, overrides_used=bool(overrides),
            data_identity_pre=data_identity_pre,
        )
        return response
