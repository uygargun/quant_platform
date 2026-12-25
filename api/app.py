"""FastAPI application — thin HTTP layer over the service classes.

Run:
  uvicorn api.app:app --reload

Architecture:
  HTTP request → Pydantic validation → Service dataclass → Service.run() → Pydantic response
"""
from __future__ import annotations

import asyncio
import logging
import os
from functools import partial

from fastapi import FastAPI, HTTPException

from api.schemas import (
    BacktestIn,
    BacktestOut,
    BayesianOptimizationIn,
    BayesianOptimizationOut,
    MonteCarloIn,
    MonteCarloOut,
    OptimizationIn,
    OptimizationOut,
    ResearchIn,
    ResearchOut,
    RunRecordOut,
    StrategyInfo,
)
from engine.notices import BACKTEST_NOTICE_IDS, RESEARCH_NOTICE_IDS, research_notices
from services import (
    STRATEGIES,
    BacktestService,
    BayesianOptimizationService,
    MonteCarloService,
    OptimizationService,
    ResearchService,
)
from services import (
    list_strategies as _list_strategies,
)
from services.requests import (
    BacktestRequest,
    BayesianOptimizationRequest,
    MonteCarloRequest,
    OptimizationRequest,
    ResearchConfig,
)
from storage.integration import get_store

# ─── Service singletons (use shared immutable registry) ──────────────

_backtest_svc = BacktestService(STRATEGIES)
_montecarlo_svc = MonteCarloService(STRATEGIES)
_optimization_svc = OptimizationService(STRATEGIES)
_bayesian_svc = BayesianOptimizationService(STRATEGIES)
_research_svc = ResearchService()

# ─── App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Backtesting Engine API",
    version="1.0.0",
    description=(
        "Quantitative backtesting, optimization, Monte Carlo simulation, "
        "and automated research."
    ),
)


_DATA_SUFFIXES = frozenset({".csv", ".parquet"})


@app.on_event("startup")
async def _log_data_roots() -> None:
    """A-30: the effective data roots depend on the working directory at
    import; log them so a server started elsewhere is visible."""
    from config.platform import platform_settings
    logging.getLogger(__name__).info(
        "API data roots: %s", [str(p) for p in platform_settings.api_data_roots])


def _data_root_path(real: str) -> str | None:
    """*real* (a realpath) if it is inside an allowed data root, the root's
    own realpath if it is the root, else None.

    Normalise + startswith is the pattern CodeQL recognises as a
    path-injection sanitiser; storage/store.py (_contained_path) uses the
    same realpath + prefix form. The prefix ends with a separator, so a
    sibling such as ``data_evil`` is outside ``data``;
    ``os.path.join(r, "")`` adds exactly one, also for a filesystem root.
    On POSIX realpath output this equals the former
    ``commonpath([real, r]) == r`` test. Windows was not run; with ntpath
    emulated on macOS, both compare letter case exactly (ntpath.commonpath
    matches case-insensitively but returns real's spelling, which ``== r``
    then compared exactly). _check_data_path passes realpath output, so a
    path written with forward slashes arrives with backslashes and both
    versions treat it alike. The one difference found: for a root given as
    the bare string ``\\\\srv\\share``, commonpath raised and files under it
    were refused, while this helper accepts them. A configured Path root is
    spelled ``\\\\srv\\share\\`` there, and then both accept.
    """
    from config.platform import platform_settings

    for root in platform_settings.api_data_roots:
        r = os.path.realpath(root)
        if real == r:
            return r
        if real.startswith(os.path.join(r, "")):
            return real
    return None


def _check_data_path(data_path: str | None, dataset_ref) -> None:
    """A-30: validate a request's data source before anything is opened.

    - No data_path and no dataset_ref -> 422 (``Path("")`` is the cwd, which
      used to fail as a 500 IsADirectoryError).
    - ``lake://`` URIs are resolved inside the lake by the data service.
    - Any other path must resolve (symlinks followed) inside one of
      ``platform_settings.api_data_roots`` -> otherwise 403, so the API is
      not an arbitrary file-read surface; it must be a .csv / .parquet file
      (422 otherwise, also for directories and NUL bytes). Missing files are
      left to the data service (404). Roots, like every platform path, are
      anchored to the working directory at import: start the API from the
      repo, or set QD_API_DATA_ROOTS (a JSON list) explicitly.

    The file is checked here and opened later by the data service, so a
    link swapped in between is not caught (check-then-use; not addressed).
    """
    if not data_path:
        if dataset_ref is None:
            raise HTTPException(status_code=422, detail="data_path or dataset_ref is required")
        return
    if data_path.startswith("lake://"):
        return
    if "\x00" in data_path:
        raise HTTPException(status_code=422, detail="data_path contains a NUL byte")
    real = _data_root_path(os.path.realpath(data_path))
    if real is None:
        raise HTTPException(status_code=403,
                            detail="data_path is outside the allowed data roots")
    if os.path.splitext(real)[1].lower() not in _DATA_SUFFIXES:
        raise HTTPException(status_code=422,
                            detail=f"data_path must be one of {sorted(_DATA_SUFFIXES)} files")
    if os.path.exists(real) and not os.path.isfile(real):
        raise HTTPException(status_code=422, detail="data_path is not a file")


async def _run_in_thread(fn, *args, **kwargs):
    """Run a blocking service call in a thread so the event loop stays free."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, partial(fn, *args, **kwargs))


def _to_api_dict(response) -> dict:
    """Convert a typed service response to a JSON-serializable dict.

    Calls ``.to_dict()`` which excludes the non-serializable internals field.
    """
    return response.to_dict()


def _with_notices(out: dict, ids) -> dict:
    """R1: attach informational limitation notices (engine.notices) as
    ``validation_report["research_notices"]``.

    Purely additive: a new validation_report dict is built (the service's own
    dict is never mutated) and no other key is touched. A missing report is
    replaced by a dict holding only the notices. The key is nested inside
    ``validation_report`` (declared ``dict[str, Any] | None``), so the public
    response schemas and the OpenAPI document are unchanged.
    """
    vr = out.get("validation_report")
    out["validation_report"] = {**(vr or {}), "research_notices": research_notices(*ids)}
    return out


# ─── Endpoints ─────────────────────────────────────────────────────────

@app.get(
    "/strategies",
    response_model=StrategyInfo,
    summary="List available strategies",
)
async def get_strategies():
    return _list_strategies()


@app.post(
    "/backtest",
    response_model=BacktestOut,
    summary="Run a single backtest",
)
async def run_backtest(body: BacktestIn):
    _check_data_path(body.data_path, body.dataset_ref)
    req = BacktestRequest(
        strategy_name=body.strategy_name,
        data_path=body.data_path,
        params=body.params,
        capital=body.capital,
        commission=body.commission,
        slippage=body.slippage,
        validate=body.run_validation,
        dataset_ref=body.dataset_ref.model_dump() if body.dataset_ref else None,
        execution_model=body.execution_model.model_dump() if body.execution_model else None,
        research_mode=body.research_mode,
    )
    try:
        result = await _run_in_thread(_backtest_svc.run, req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    out = _to_api_dict(result)
    if out.get("validation") is not None:      # validation ran -> a decision exists
        out = _with_notices(out, BACKTEST_NOTICE_IDS)
    return out


@app.post(
    "/montecarlo",
    response_model=MonteCarloOut,
    summary="Run backtest + Monte Carlo simulation",
)
async def run_montecarlo(body: MonteCarloIn):
    _check_data_path(body.data_path, body.dataset_ref)
    req = MonteCarloRequest(
        strategy_name=body.strategy_name,
        data_path=body.data_path,
        params=body.params,
        capital=body.capital,
        commission=body.commission,
        slippage=body.slippage,
        n_paths=body.n_paths,
        method=body.method,
        block_size=body.block_size,
        ruin_threshold=body.ruin_threshold,
        seed=body.seed,
        dataset_ref=body.dataset_ref.model_dump() if body.dataset_ref else None,
        execution_model=body.execution_model.model_dump() if body.execution_model else None,
        research_mode=body.research_mode,
    )
    try:
        result = await _run_in_thread(_montecarlo_svc.run, req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return _to_api_dict(result)


@app.post(
    "/optimize",
    response_model=OptimizationOut,
    summary="Grid-search parameter optimization",
)
async def run_optimization(body: OptimizationIn):
    _check_data_path(body.data_path, body.dataset_ref)
    req = OptimizationRequest(
        strategy_name=body.strategy_name,
        data_path=body.data_path,
        param_grid=body.param_grid,
        capital=body.capital,
        commission=body.commission,
        slippage=body.slippage,
        target=body.target,
        minimize=body.minimize,
        n_jobs=body.n_jobs,
        top=body.top,
        dataset_ref=body.dataset_ref.model_dump() if body.dataset_ref else None,
        execution_model=body.execution_model.model_dump() if body.execution_model else None,
        research_mode=body.research_mode,
        manual_reruns=body.manual_reruns,
    )
    try:
        result = await _run_in_thread(_optimization_svc.run, req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    out = _to_api_dict(result)
    # drop the text representation — API consumers get structured top_runs
    out.pop("top_runs_text", None)
    return out


@app.post(
    "/optimize/bayesian",
    response_model=BayesianOptimizationOut,
    summary="Bayesian (Optuna) parameter optimization",
)
async def run_bayesian_optimization(body: BayesianOptimizationIn):
    _check_data_path(body.data_path, body.dataset_ref)
    req = BayesianOptimizationRequest(
        strategy_name=body.strategy_name,
        data_path=body.data_path,
        param_space=body.param_space,
        capital=body.capital,
        commission=body.commission,
        slippage=body.slippage,
        target=body.target,
        minimize=body.minimize,
        n_trials=body.n_trials,
        timeout=body.timeout,
        pruning=body.pruning,
        early_stopping_rounds=body.early_stopping_rounds,
        n_jobs=body.n_jobs,
        top=body.top,
        seed=body.seed,
        dataset_ref=body.dataset_ref.model_dump() if body.dataset_ref else None,
        execution_model=body.execution_model.model_dump() if body.execution_model else None,
        research_mode=body.research_mode,
        manual_reruns=body.manual_reruns,
    )
    try:
        result = await _run_in_thread(_bayesian_svc.run, req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ImportError as e:
        raise HTTPException(status_code=501, detail=str(e)) from e
    out = _to_api_dict(result)
    out.pop("top_runs_text", None)
    return out


@app.post(
    "/research",
    response_model=ResearchOut,
    summary="Automated strategy research pipeline",
)
async def run_research(body: ResearchIn):
    _check_data_path(body.data_path, body.dataset_ref)
    cfg = ResearchConfig(
        data_path=body.data_path,
        capital=body.capital,
        commission=body.commission,
        slippage=body.slippage,
        trials=body.trials,
        top_k=body.top_k,
        holdout=body.holdout,
        min_indicators=body.min_indicators,
        max_indicators=body.max_indicators,
        indicator_corr=body.indicator_corr,
        strategy_corr=body.strategy_corr,
        max_grid=body.max_grid,
        seed=body.seed,
        dataset_ref=body.dataset_ref.model_dump() if body.dataset_ref else None,
        validation_config=(
            body.validation_config.model_dump() if body.validation_config else None
        ),
        execution_model=body.execution_model.model_dump() if body.execution_model else None,
        research_mode=body.research_mode,
        manual_reruns=body.manual_reruns,
    )
    try:
        result = await _run_in_thread(_research_svc.run, cfg)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return _with_notices(_to_api_dict(result), RESEARCH_NOTICE_IDS)


# ─── History endpoints ────────────────────────────────────────────────

def _record_to_dict(r) -> dict:
    """Convert a RunRecord to API-safe dict."""
    return {
        "run_id": r.run_id,
        "run_type": r.run_type,
        "created_at": r.created_at,
        "strategy": r.strategy,
        "data_path": r.data_path,
        "config": r.config,
        "config_hash": r.config_hash,
        "params": r.params,
        "metrics": r.metrics,
        "summary": r.summary,
        "extra": r.extra,
        "has_equity": r.has_equity,
        "has_trades": r.has_trades,
        "tags": r.tags,
        "status": getattr(r, "status", "completed"),
        "manifest": getattr(r, "manifest", None),
    }


@app.get(
    "/history",
    response_model=list[RunRecordOut],
    summary="List persisted runs",
)
async def list_runs(
    run_type: str = None,
    strategy: str = None,
    limit: int = 50,
):
    store = get_store()
    if store is None:
        return []
    kwargs = {"limit": limit, "order": "desc"}
    if run_type:
        kwargs["run_type"] = run_type
    if strategy:
        kwargs["strategy"] = strategy
    records = store.query(**kwargs)
    return [_record_to_dict(r) for r in records]


@app.get(
    "/history/{run_id}",
    response_model=RunRecordOut,
    summary="Get a single persisted run",
)
async def get_run(run_id: str):
    store = get_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Persistence disabled")
    record = store.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return _record_to_dict(record)


@app.delete(
    "/history/{run_id}",
    summary="Delete a persisted run and its artifacts",
)
async def delete_run(run_id: str):
    store = get_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Persistence disabled")
    if not store.delete(run_id):
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return {"deleted": run_id}
