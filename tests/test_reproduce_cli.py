"""R3-lite: `qp reproduce <run_id>` re-runs a saved run and compares it exactly.

Exit codes: 0 IDENTICAL, 1 DIFFERENT, 2 usage / persistence disabled / not
found, 3 REFUSED, 4 INCOMPLETE, 5 re-run failed.

Isolation: in-process tests use their own RunStore under ``tmp_path``
(``storage.integration.reset_store``, restored at teardown) with git capture
stubbed. The subprocess test uses the session store that tests/conftest.py
(or safe_pytest) redirects and only touches the run it created itself.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN = str(ROOT / "main.py")
N_BARS = 400
SMA_PARAMS = {"fast": 5, "slow": 20}
SMA_GRID = {"fast": [5, 10], "slow": [20, 40]}
CODE_NOTE = ("code-state comparison not performed (N3 deferred); reproduced on the "
             "current working tree")
JSON_KEYS = {"run_id", "new_run_id", "verdict", "exit_code", "status", "refusal_reasons",
             "compared", "differences", "notes", "failed_step", "error"}


def _write_csv(path: Path, n: int = N_BARS, seed: int = 123) -> Path:
    """Deterministic, OHLC-consistent hourly bars (low <= open, close <= high)."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    hi = np.maximum(open_, close) * (1 + rng.uniform(0.0, 0.004, n))
    lo = np.minimum(open_, close) * (1 - rng.uniform(0.0, 0.004, n))
    vol = rng.uniform(1_000.0, 5_000.0, n)
    pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=n, freq="h"),
        "Open": open_.round(6), "High": hi.round(6), "Low": lo.round(6),
        "Close": close.round(6), "Volume": vol.round(2),
    }).to_csv(path, index=False)
    return path


@pytest.fixture
def csv_path(tmp_path) -> str:
    return str(_write_csv(tmp_path / "bars.csv"))


_STUB_CODE_STATE = {
    "git_available": False, "head": None, "dirty": None, "tracked_dirty": None,
    "tracked_diff_sha256": None, "untracked": None, "worktree_fingerprint": None,
    "errors": ["git stubbed in tests"],
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    import storage.integration as integration
    import storage.manifest as manifest
    from storage.store import RunStore

    monkeypatch.setattr(manifest, "capture_code_state", lambda root: dict(_STUB_CODE_STATE))
    prev_store, prev_disabled = integration._store, integration._disabled
    monkeypatch.delenv("BACKTEST_NO_PERSIST", raising=False)
    s = RunStore(db_path=str(tmp_path / "runs.db"),
                 artifact_dir=str(tmp_path / "artifacts"))
    integration.reset_store(s)
    try:
        yield s
    finally:
        s.close()
        integration._store, integration._disabled = prev_store, prev_disabled


@pytest.fixture(scope="module")
def svc():
    from services import STRATEGIES, BacktestService, MonteCarloService, WalkForwardService
    return {"bt": BacktestService(STRATEGIES), "mc": MonteCarloService(STRATEGIES),
            "wf": WalkForwardService(STRATEGIES)}


def _rich_backtest_request(csv: str, **kw):
    from services import BacktestRequest
    base = dict(
        params=dict(SMA_PARAMS), capital=25_000.0, commission=0.04, slippage=0.01,
        stop_loss_pct=0.02, take_profit_pct=0.05,
        cost_model_type="spread", cost_model_params={"spread_bps": 3.0},
        volume_limit=0.5, periods_per_year=8760, close_on_end=True,
    )
    base.update(kw)
    return BacktestRequest("sma_cross", csv, **base)


def _sample_response():
    from engine.backtest import Result
    from services.responses import BacktestInternals, BacktestResponse

    idx = pd.date_range("2024-01-01", periods=10, freq="D")
    eq = pd.Series(np.linspace(10_000, 11_000, 10), index=idx)
    metrics = {"sharpe": 1.0, "total_return": 0.1}
    return BacktestResponse(
        strategy="sma_cross", data_path="data/sample.csv", params={"fast": 10},
        summary="s", metrics=metrics,
        internals=BacktestInternals(result=Result(equity_curve=eq, trades=pd.DataFrame(),
                                                  metrics=metrics)),
    )


def _reproduce(capsys, run_id, *flags):
    import main
    args = main.build_parser().parse_args(["reproduce", run_id, *flags])
    code = 0
    try:
        args.func(args)
    except SystemExit as e:
        code = e.code
    out, err = capsys.readouterr()
    return code, out, err


def _reproduce_json(capsys, run_id):
    code, out, err = _reproduce(capsys, run_id, "--json")
    data = json.loads(out)
    assert set(data) == JSON_KEYS, sorted(data)
    assert data["exit_code"] == code
    assert data["run_id"] == run_id
    return code, data, err


def _snapshot(store, run_id):
    rec = store.get(run_id)
    snap = dataclasses.asdict(rec)
    eq = store.load_equity(run_id) if rec.has_equity else None
    tr = store.load_trades(run_id) if rec.has_trades else None
    return snap, eq, tr


# ------------------------------------------------------------------ #
#  IDENTICAL                                                          #
# ------------------------------------------------------------------ #

def test_backtest_identical_and_original_unchanged(store, svc, csv_path, capsys):
    out = svc["bt"].run(_rich_backtest_request(csv_path))
    old_id = out.experiment_id
    before = _snapshot(store, old_id)
    assert before[0]["has_equity"] and before[0]["has_trades"]
    n_before = len(store.query(limit=100))

    code, data, err = _reproduce_json(capsys, old_id)
    assert code == 0, data
    assert data["verdict"] == "IDENTICAL"
    assert data["status"] == "reproducible"
    assert data["refusal_reasons"] == []
    assert data["compared"] == {"config": "equal", "data": "equal", "metrics": "equal",
                                "results": "equal", "equity": "equal", "trades": "equal"}
    assert data["differences"] == []
    assert CODE_NOTE in data["notes"]
    new_id = data["new_run_id"]
    assert new_id and new_id != old_id
    assert store.get(new_id) is not None
    assert len(store.query(limit=100)) == n_before + 1

    after = _snapshot(store, old_id)
    assert after[0] == before[0]
    pd.testing.assert_series_equal(after[1], before[1], check_exact=True)
    pd.testing.assert_frame_equal(after[2], before[2], check_exact=True)

    code, text, _ = _reproduce(capsys, old_id)
    assert code == 0
    assert "IDENTICAL" in text and CODE_NOTE in text
    new_id2 = next(rid for rid in (r.run_id for r in store.query(limit=100))
                   if rid not in (old_id, new_id))
    assert new_id2 in text


def test_walkforward_identical(store, svc, csv_path, capsys):
    from services import WalkForwardRequest

    out = svc["wf"].run(WalkForwardRequest("sma_cross", csv_path, param_grid=SMA_GRID,
                                           train_bars=150, test_bars=80, n_jobs=1))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 0, data
    assert data["verdict"] == "IDENTICAL"
    assert data["compared"]["results"] == "equal" and data["compared"]["equity"] == "equal"


def test_seeded_montecarlo_identical(store, svc, csv_path, capsys):
    from services import MonteCarloRequest

    out = svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                          n_paths=30, seed=7))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 0, data
    assert data["verdict"] == "IDENTICAL"
    assert data["compared"]["results"] == "equal"


# ------------------------------------------------------------------ #
#  REFUSED                                                            #
# ------------------------------------------------------------------ #

def test_legacy_refused(store, capsys):
    run_id = store.save(_sample_response())
    n_before = len(store.query(limit=100))
    code, data, _ = _reproduce_json(capsys, run_id)
    assert code == 3
    assert data["verdict"] == "REFUSED"
    assert data["status"] == "legacy"
    assert data["refusal_reasons"] == ["saved without a complete request/config"]
    assert data["new_run_id"] is None
    assert len(store.query(limit=100)) == n_before

    code, text, _ = _reproduce(capsys, run_id)
    assert code == 3
    assert "REFUSED" in text and "Legacy (incomplete manifest)" in text


def test_rebuildable_false_refused(store, svc, csv_path, capsys):
    from services import BacktestRequest
    from services.config_builder import build_config

    req = BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS)
    out = svc["bt"].run(req)
    nr_id = store.save(out, request=req,
                       config=build_config(req.capital, req.commission, req.slippage))
    code, data, _ = _reproduce_json(capsys, nr_id)
    assert code == 3
    assert data["status"] == "not_reproducible"
    assert any("save_time_only" in r for r in data["refusal_reasons"])


def test_unseeded_montecarlo_refused(store, svc, csv_path, capsys):
    from services import MonteCarloRequest

    out = svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                          n_paths=20, seed=None))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 3
    assert data["verdict"] == "REFUSED"
    assert any("seed" in r for r in data["refusal_reasons"])


def test_changed_source_csv_refused(store, svc, csv_path, capsys):
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    _write_csv(Path(csv_path), seed=999)
    n_before = len(store.query(limit=100))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 3
    assert data["status"] == "reproducible"       # the manifest allows it; the data does not
    assert any("changed" in r for r in data["refusal_reasons"]), data
    assert len(store.query(limit=100)) == n_before


def test_deleted_source_csv_refused(store, svc, csv_path, capsys):
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    os.remove(csv_path)
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 3
    assert any("missing" in r for r in data["refusal_reasons"]), data


# ------------------------------------------------------------------ #
#  DIFFERENT / INCOMPLETE / failures                                  #
# ------------------------------------------------------------------ #

def test_injected_metric_difference_is_different(store, svc, csv_path, capsys, monkeypatch):
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    old_id = out.experiment_id
    real = store.get(old_id)
    tampered = dataclasses.replace(
        real, metrics={**real.metrics, "sharpe": real.metrics["sharpe"] + 1.0})
    real_get = store.get
    monkeypatch.setattr(store, "get", lambda rid: tampered if rid == old_id else real_get(rid))

    code, data, _ = _reproduce_json(capsys, old_id)
    assert code == 1
    assert data["verdict"] == "DIFFERENT"
    assert data["compared"]["metrics"] == "different"
    assert data["compared"]["config"] == "equal"
    assert any("sharpe" in d for d in data["differences"]), data["differences"]
    assert not any("total_return" in d for d in data["differences"])
    monkeypatch.undo()
    assert dataclasses.asdict(store.get(old_id)) == dataclasses.asdict(real)


def test_compare_reproduction_direct(store, svc, csv_path):
    from services import BacktestRequest
    from services.reproduce import compare_reproduction, run_reproduction

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    old = store.get(out.experiment_id)
    new_id = run_reproduction(old)
    new = store.get(new_id)
    res = compare_reproduction(old, new, store)
    assert res["verdict"] == "IDENTICAL", res
    assert set(res) >= {"verdict", "compared", "differences", "notes"}
    assert CODE_NOTE in res["notes"]

    # results (extra) differ
    bad = dataclasses.replace(old, extra={**old.extra, "validation_summary": "x"})
    res = compare_reproduction(bad, new, store)
    assert res["verdict"] == "DIFFERENT"
    assert res["compared"]["results"] == "different"
    assert any("validation_summary" in d for d in res["differences"])

    # config hash differs
    m = {**old.manifest, "config_sha256": "0" * 64}
    res = compare_reproduction(dataclasses.replace(old, manifest=m), new, store)
    assert res["verdict"] == "DIFFERENT" and res["compared"]["config"] == "different"

    # no new record: every item not_compared, never IDENTICAL
    res = compare_reproduction(old, None, store)
    assert res["verdict"] == "INCOMPLETE"
    assert res["compared"] and set(res["compared"].values()) == {"not_compared"}

    # an unreadable artifact: that item is not_compared -> INCOMPLETE
    old_eq = dataclasses.replace(old, has_equity=True)

    class _Broken:
        def __getattr__(self, name):
            return getattr(store, name)

        def load_equity(self, run_id):
            raise OSError("unreadable")

    res = compare_reproduction(old_eq, new, _Broken())
    assert res["compared"]["equity"] == "not_compared"
    assert res["verdict"] == "INCOMPLETE"


def test_new_run_not_saved_is_incomplete(store, svc, csv_path, capsys, monkeypatch):
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))

    def failing_save(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", failing_save)
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 4
    assert data["verdict"] == "INCOMPLETE"
    assert data["new_run_id"] is None
    assert set(data["compared"].values()) == {"not_compared"}


def test_service_raising_exits_5(store, svc, csv_path, capsys, monkeypatch):
    from services import BacktestRequest, BacktestService

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))

    def boom(self, req):
        raise RuntimeError("engine exploded")

    monkeypatch.setattr(BacktestService, "run", boom)
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 5
    assert data["verdict"] == "FAILED"
    assert data["failed_step"] == "execution"
    assert data["error"] == "RuntimeError: engine exploded"
    assert data["new_run_id"] is None
    code, text, err = _reproduce(capsys, out.experiment_id)
    assert code == 5
    assert "engine exploded" in text + err


def test_rebuild_unexpected_error_exits_5(store, svc, csv_path, capsys, monkeypatch):
    import services.reproduce as rp
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))

    def boom(record):
        raise RuntimeError("decode broke")

    monkeypatch.setattr(rp, "request_from_record", boom)
    n_before = len(store.query(limit=100))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 5
    assert data["verdict"] == "FAILED"
    assert data["failed_step"] == "rebuild"
    assert data["error"] == "RuntimeError: decode broke"
    assert data["refusal_reasons"] == []
    assert len(store.query(limit=100)) == n_before
    code, text, _ = _reproduce(capsys, out.experiment_id)
    assert code == 5
    assert "rebuild" in text and "RuntimeError: decode broke" in text


def test_comparison_error_exits_5(store, svc, csv_path, capsys, monkeypatch):
    import services.reproduce as rp
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))

    def boom(old, new, st):
        raise KeyError("compared")

    monkeypatch.setattr(rp, "compare_reproduction", boom)
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 5
    assert data["verdict"] == "FAILED"
    assert data["failed_step"] == "comparison"
    assert data["error"] == "KeyError: 'compared'"
    assert data["new_run_id"]                  # the re-run itself was saved
    code, text, _ = _reproduce(capsys, out.experiment_id)
    assert code == 5
    assert "comparison" in text and "KeyError: 'compared'" in text
    assert "DIFFERENT" not in text


def test_new_record_get_raising_exits_5(store, svc, csv_path, capsys, monkeypatch):
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    old_id = out.experiment_id
    real_get = store.get

    def get(rid):
        if rid != old_id:
            raise OSError("db gone")
        return real_get(rid)

    monkeypatch.setattr(store, "get", get)
    code, data, _ = _reproduce_json(capsys, old_id)
    assert code == 5
    assert data["failed_step"] == "comparison"
    assert data["error"] == "OSError: db gone"
    assert data["verdict"] == "FAILED"


def test_missing_equity_artifact_is_incomplete(store, svc, csv_path, capsys):
    out = svc["bt"].run(_rich_backtest_request(csv_path))
    old_id = out.experiment_id
    path = store._find_artifact(old_id, "equity")
    assert path is not None
    os.remove(path)
    code, data, _ = _reproduce_json(capsys, old_id)
    assert code == 4
    assert data["verdict"] == "INCOMPLETE"
    assert data["compared"]["equity"] == "not_compared"
    assert data["compared"]["trades"] == "equal"
    assert data["failed_step"] is None and data["error"] is None
    assert any(n.startswith(f"equity artifact for run {old_id} could not be read: ")
               and "file missing" in n for n in data["notes"]), data["notes"]


def test_grid_optimization_identical(store, csv_path, capsys):
    from services import STRATEGIES, OptimizationRequest, OptimizationService

    out = OptimizationService(STRATEGIES).run(
        OptimizationRequest("sma_cross", csv_path, param_grid=SMA_GRID, n_jobs=1))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 0, data
    assert data["verdict"] == "IDENTICAL"


def test_seeded_bayesian_identical(store, csv_path, capsys):
    from services import STRATEGIES, BayesianOptimizationRequest, BayesianOptimizationService

    out = BayesianOptimizationService(STRATEGIES).run(BayesianOptimizationRequest(
        "sma_cross", csv_path, param_space={"fast": (5, 10), "slow": (20, 40)},
        n_trials=3, seed=7, pruning=False))
    code, data, _ = _reproduce_json(capsys, out.experiment_id)
    assert code == 0, data
    assert data["verdict"] == "IDENTICAL"


def test_research_json_stdout_is_pure_json(store, csv_path, capfd):
    """fd-level check: research progress goes to stderr, stdout is one JSON object."""
    import main
    from services import ResearchConfig, ResearchService

    big = str(_write_csv(Path(csv_path).with_name("research_bars.csv"), n=800))
    out = ResearchService().run(ResearchConfig(
        data_path=big, trials=3, top_k=1, max_grid=4, max_indicators=2, seed=7,
        research_mode=False))
    capfd.readouterr()
    args = main.build_parser().parse_args(["reproduce", out.experiment_id, "--json"])
    code = 0
    try:
        args.func(args)
    except SystemExit as e:
        code = e.code
    stdout, stderr = capfd.readouterr()
    data = json.loads(stdout)
    assert set(data) == JSON_KEYS
    assert code == 0 and data["exit_code"] == 0, data
    assert data["verdict"] == "IDENTICAL"
    assert "trial 1/3" in stderr and "trial 3/3" in stderr
    assert "trial" not in stdout


def test_unknown_id_exits_2(store, capsys):
    code, out, err = _reproduce(capsys, "doesnotexist0000")
    assert code == 2
    assert "doesnotexist0000" in out + err


def test_persistence_disabled_exits_2(capsys, monkeypatch):
    import storage.integration as integration
    monkeypatch.setattr(integration, "_store", None)
    monkeypatch.setattr(integration, "_disabled", True)
    code, out, err = _reproduce(capsys, "x" * 16)
    assert code == 2


def test_validated_backtest_prints_c07(store, svc, csv_path, capsys):
    from engine.notices import C07, NOTICE_TEXTS
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                        validate=True))
    code, text, _ = _reproduce(capsys, out.experiment_id)
    assert code == 0, text
    assert "IDENTICAL" in text
    assert f"NOTE: {NOTICE_TEXTS[C07]}" in text

    # --json keeps stdout pure JSON; the notice goes to stderr
    code, data, err = _reproduce_json(capsys, out.experiment_id)
    assert code == 0 and data["verdict"] == "IDENTICAL"
    assert NOTICE_TEXTS[C07] in err


def test_plain_backtest_prints_no_c07(store, svc, csv_path, capsys):
    from engine.notices import C07, NOTICE_TEXTS
    from services import BacktestRequest

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    code, text, _ = _reproduce(capsys, out.experiment_id)
    assert code == 0
    assert NOTICE_TEXTS[C07] not in text


# ------------------------------------------------------------------ #
#  Subprocess                                                         #
# ------------------------------------------------------------------ #

def _run_cli(*args):
    return subprocess.run([sys.executable, MAIN, *args], capture_output=True, text=True,
                          timeout=180, cwd=str(ROOT))


def test_reproduce_subprocess(tmp_path):
    """`python main.py reproduce <id> --json` on a run made by `main.py run`."""
    csv = str(_write_csv(tmp_path / "sub_bars.csv"))
    r = _run_cli("run", "sma_cross", csv, "--param", "fast=5", "--param", "slow=20")
    assert r.returncode == 0, r.stderr[-2000:]
    r = _run_cli("history", "--json", "--limit", "5000")
    assert r.returncode == 0, r.stderr[-2000:]
    ids = [row["run_id"] for row in json.loads(r.stdout) if row.get("data_path") == csv]
    assert len(ids) == 1
    r = _run_cli("reproduce", ids[0], "--json")
    assert r.returncode == 0, (r.stdout[-2000:], r.stderr[-2000:])
    data = json.loads(r.stdout)
    assert set(data) == JSON_KEYS
    assert data["verdict"] == "IDENTICAL" and data["exit_code"] == 0
    r = _run_cli("reproduce", "doesnotexist0000")
    assert r.returncode == 2
