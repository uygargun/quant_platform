"""R1 smoke / characterisation tests: the basic research workflow runs end to end.

Each test drives one workflow (service, CLI, run store, UI) on the small repo
sample ``data/sample_2k.csv`` (2000 hourly OHLCV bars) and asserts only
structural facts and finite numbers. No network, no data lake, no ``lake://``
URIs. Human-readable text (summaries, notices, CLI prose, widget labels) is
deliberately never asserted, because those strings are allowed to change.

Isolation: tests/conftest.py points the default RunStore, catalog and lake at a
per-session temp directory; the persistence test additionally uses its own
RunStore under ``tmp_path``. The UI test stubs preference load/save so the
user's ``.streamlit_prefs.json`` is neither read nor written.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = str(ROOT / "data" / "sample_2k.csv")
MAIN = str(ROOT / "main.py")
N_BARS = 2000

SMA_PARAMS = {"fast": 10, "slow": 30}
SMA_GRID = {"fast": [5, 10], "slow": [30, 50]}  # 4 combinations
SEED = 7


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


@pytest.fixture(scope="module")
def services():
    from services import (
        STRATEGIES,
        BacktestService,
        MonteCarloService,
        OptimizationService,
        ResearchService,
        WalkForwardService,
    )
    return {
        "bt": BacktestService(STRATEGIES),
        "mc": MonteCarloService(STRATEGIES),
        "opt": OptimizationService(STRATEGIES),
        "wf": WalkForwardService(STRATEGIES),
        "res": ResearchService(),
    }


def test_sample_data_shape():
    """Guards the fixture assumption: the sample has OHLCV columns and 2000 rows."""
    from services.data_service import load_file

    df = load_file(SAMPLE)
    assert len(df) == N_BARS
    for col in ("open", "high", "low", "close", "volume"):
        assert col in {c.lower() for c in df.columns}


# ------------------------------------------------------------------ #
#  Services                                                           #
# ------------------------------------------------------------------ #

def test_backtest_service_with_validation(services):
    """Guards BacktestService + StrategyValidator: a validated backtest yields
    finite core metrics, a full-length equity curve and a decision string."""
    from services import BacktestRequest

    out = services["bt"].run(BacktestRequest(
        "sma_cross", SAMPLE, params=SMA_PARAMS, validate=True,
    ))
    for key in ("sharpe", "max_drawdown", "total_return"):
        assert _finite(out.metrics[key]), (key, out.metrics[key])
    assert out.metrics["max_drawdown"] <= 0.0
    eq = out.internals.result.equity_curve
    assert len(eq) == N_BARS
    assert eq.notna().all()
    assert out.validation is not None
    assert isinstance(out.validation["decision"], str) and out.validation["decision"]
    assert 0.0 <= out.validation["confidence"] <= 1.0
    assert out.internals.decision is not None


def test_montecarlo_service(services):
    """Guards MonteCarloService: a small seeded block-bootstrap run returns
    finite summary stats, a probability of ruin in [0, 1], and is reproducible."""
    from services import MonteCarloRequest

    req = MonteCarloRequest("sma_cross", SAMPLE, params=SMA_PARAMS,
                            n_paths=50, seed=SEED)
    out = services["mc"].run(req)
    assert out.n_paths == 50
    for name, val in out.stats.items():
        assert _finite(val), (name, val)
    assert 0.0 <= out.stats.prob_ruin <= 1.0
    assert out.stats.p5_final_return <= out.stats.median_final_return <= out.stats.p95_final_return
    assert out.stats.worst_max_drawdown <= out.stats.median_max_drawdown <= 0.0
    again = services["mc"].run(req)
    assert again.stats.values() == out.stats.values()


def test_grid_optimization_service(services):
    """Guards OptimizationService: a 4-combination grid evaluates every combination
    and returns finite best metric with best_params drawn from the grid."""
    from services import OptimizationRequest

    out = services["opt"].run(OptimizationRequest(
        "sma_cross", SAMPLE, param_grid=SMA_GRID, target="sharpe",
    ))
    assert out.total_combinations == 4
    assert _finite(out.best_metric)
    assert set(out.best_params) == set(SMA_GRID)
    for k, v in out.best_params.items():
        assert v in SMA_GRID[k]
    assert out.internals.opt_result is not None


def test_walkforward_service(services):
    """Guards WalkForwardService: train/test windows sized for 2000 bars produce
    at least one fold and finite out-of-sample metrics."""
    from services import WalkForwardRequest

    out = services["wf"].run(WalkForwardRequest(
        "sma_cross", SAMPLE, param_grid=SMA_GRID,
        train_bars=500, test_bars=250,
    ))
    assert out.n_folds >= 1
    # (2000 - 500) / 250 rolling folds on the current windowing.
    assert out.n_folds <= (N_BARS - 500) // 250
    for key in ("sharpe", "max_drawdown", "total_return"):
        assert _finite(out.metrics[key]), (key, out.metrics[key])
    assert _finite(out.is_oos_ratio)


def test_research_service_minimal(services):
    """Guards ResearchService (generate -> optimise -> validate -> select) on the
    tiniest configuration: every trial completes and the counts are consistent."""
    from services import ResearchConfig

    out = services["res"].run(ResearchConfig(
        data_path=SAMPLE, trials=2, top_k=1, max_grid=4,
        min_indicators=1, max_indicators=2, seed=1,
    ))
    assert out.total_trials == 2
    assert out.failed_count == 0
    assert 0 <= out.selected_count <= 1
    assert 0 <= out.approved_count <= out.total_trials
    for sel in out.selected:
        assert _finite(sel.sharpe)
        assert isinstance(sel.decision, str)
    assert out.internals.research_result is not None


# ------------------------------------------------------------------ #
#  CLI                                                                #
# ------------------------------------------------------------------ #

def _run_cli(*args) -> subprocess.CompletedProcess:
    # Inherits os.environ, which tests/conftest.py has pointed at the sandbox.
    return subprocess.run(
        [sys.executable, MAIN, *args],
        capture_output=True, text=True, timeout=90, cwd=str(ROOT),
        env={**os.environ, "MPLBACKEND": "Agg"},
    )


def _last_json(stdout: str) -> dict:
    """The --json payload is pretty-printed last; parse from its opening brace."""
    start = stdout.rfind("\n{\n")
    assert start != -1, "no JSON object in CLI output"
    return json.loads(stdout[start:])


def test_cli_run_json():
    """Guards `main.py run ... --validate --json`: exit 0 and finite JSON metrics."""
    r = _run_cli("run", "sma_cross", SAMPLE, "--param", "fast=10",
                 "--param", "slow=30", "--validate", "--json")
    assert r.returncode == 0, r.stderr[-2000:]
    data = _last_json(r.stdout)
    for key in ("sharpe", "max_drawdown", "total_return"):
        assert _finite(data[key]), (key, data.get(key))


def test_cli_montecarlo_json():
    """Guards `main.py montecarlo ... --json`: exit 0 and finite JSON stats."""
    r = _run_cli("montecarlo", "sma_cross", SAMPLE, "--param", "fast=10",
                 "--param", "slow=30", "--paths", "50", "--seed", str(SEED), "--json")
    assert r.returncode == 0, r.stderr[-2000:]
    data = _last_json(r.stdout)
    assert data
    for name, val in data.items():
        assert _finite(val), (name, val)


def test_cli_optimize_json():
    """Guards `main.py optimize ... --json`: exit 0, finite best metric, params from grid."""
    r = _run_cli("optimize", "sma_cross", SAMPLE, "--grid", "fast=5,10",
                 "--grid", "slow=30,50", "--json")
    assert r.returncode == 0, r.stderr[-2000:]
    data = _last_json(r.stdout)
    assert _finite(data["best_metric"])
    assert set(data["best_params"]) == {"fast", "slow"}


# ------------------------------------------------------------------ #
#  Persistence                                                        #
# ------------------------------------------------------------------ #

def test_backtest_run_is_persisted(services, tmp_path, monkeypatch):
    """Guards auto_persist: a BacktestService run lands in the RunStore and can be
    listed and loaded back with the same metrics, params and equity curve."""
    import storage.integration as integration
    from services import BacktestRequest
    from storage.store import RunStore

    store = RunStore(db_path=str(tmp_path / "runs.db"),
                     artifact_dir=str(tmp_path / "artifacts"))
    monkeypatch.setattr(integration, "_store", store)
    monkeypatch.setattr(integration, "_disabled", False)
    monkeypatch.delenv("BACKTEST_NO_PERSIST", raising=False)
    try:
        out = services["bt"].run(BacktestRequest("sma_cross", SAMPLE, params=SMA_PARAMS))
        assert out.experiment_id

        assert [r.run_id for r in store.list_recent(10)] == [out.experiment_id]
        rec = store.get(out.experiment_id)
        assert rec is not None
        assert rec.run_type == "backtest"
        assert rec.strategy == "sma_cross"
        assert rec.params == SMA_PARAMS
        for key in ("sharpe", "max_drawdown", "total_return"):
            assert rec.metrics[key] == pytest.approx(out.metrics[key], rel=1e-12, abs=1e-12)
        eq = store.load_equity(out.experiment_id)
        assert eq is not None and len(eq) == N_BARS
        assert float(eq.iloc[-1]) == pytest.approx(
            float(out.internals.result.equity_curve.iloc[-1]), rel=1e-9)
    finally:
        store.close()


# ------------------------------------------------------------------ #
#  UI                                                                 #
# ------------------------------------------------------------------ #

def _full_app():
    from ui.app import main
    main()


def test_streamlit_app_renders_all_tabs(monkeypatch):
    """Guards ui/app.py: the full app (sidebar + all 10 tabs) renders on first
    load without an exception. Preferences are stubbed, so no file is touched."""
    from streamlit.testing.v1 import AppTest

    import ui.preferences as prefs
    monkeypatch.setattr(prefs, "load_preferences", lambda: {})
    monkeypatch.setattr(prefs, "save_preferences", lambda ctx: None)
    # Streamlit's ScriptRunner replaces sys.modules["__main__"] and never
    # restores it; later multiprocessing "spawn" children would re-run its
    # temp script. Restore the original object at teardown.
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])

    at = AppTest.from_function(_full_app, default_timeout=90)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    # Pages may nest their own tabs; the app-level tabs are those not nested
    # inside another tab.
    nested = {id(t) for tab in at.tabs for t in tab.tabs if t is not tab}
    top = [t for t in at.tabs if id(t) not in nested]
    assert len(top) == 10
    for tab in top:
        assert not tab.exception, [e.value for e in tab.exception]
        assert len(tab.children) > 0  # each page rendered something
    at.run()  # a rerun (cached services, restored session state) is also clean
    assert not at.exception, [e.value for e in at.exception]
