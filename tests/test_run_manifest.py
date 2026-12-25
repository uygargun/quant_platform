"""R2 / A-22: minimal reproducible run manifest and walk-forward persistence.

A saved run must record the exact request and the effective BacktestConfig,
hash them canonically (so two runs that differ only in stop_loss_pct get
different hashes), record the identity of the source data and the code state,
say whether the run can be rebuilt and is deterministic, and refuse to rebuild
a run whose source data changed.

Isolation: every test uses its own RunStore under ``tmp_path`` (installed via
``storage.integration.reset_store`` and restored at teardown) and a synthetic
OHLCV CSV written to ``tmp_path``. ``storage.manifest._git`` is replaced by a
recording stub for the service tests; only ``test_real_git_capture_is_consistent``
runs the real read-only git capture.

The new modules (``storage.manifest``, ``services.reproduce``) are imported
inside the tests that need them, so the behaviour tests can run (and fail on an
assertion) against code that predates them.
"""
from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
N_BARS = 800
SMA_PARAMS = {"fast": 5, "slow": 20}
SMA_GRID = {"fast": [5, 10], "slow": [20, 40]}

GIT_COMMANDS = {
    ("git", "rev-parse", "--show-toplevel"),
    ("git", "rev-parse", "--verify", "HEAD"),
    ("git", "status", "--porcelain=v1", "-z", "--untracked-files=all"),
    ("git", "diff", "HEAD", "--binary", "--no-ext-diff", "--no-textconv", "--no-color"),
}
FAKE_HEAD = "a" * 40


# ------------------------------------------------------------------ #
#  Fixtures                                                           #
# ------------------------------------------------------------------ #

def _write_csv(path: Path, n: int = N_BARS, seed: int = 123) -> Path:
    """Deterministic, OHLC-consistent hourly bars (low <= open, close <= high)."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    open_ = np.concatenate([[100.0], close[:-1]])
    hi = np.maximum(open_, close) * (1 + rng.uniform(0.0, 0.004, n))
    lo = np.minimum(open_, close) * (1 - rng.uniform(0.0, 0.004, n))
    vol = rng.uniform(1_000.0, 5_000.0, n)
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=n, freq="h"),
        "Open": open_.round(6), "High": hi.round(6), "Low": lo.round(6),
        "Close": close.round(6), "Volume": vol.round(2),
    })
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def csv_path(tmp_path) -> str:
    return str(_write_csv(tmp_path / "bars.csv"))


class _GitStub:
    """Recording stand-in for ``storage.manifest._git`` (a clean worktree)."""

    def __init__(self, toplevel: str, *, status: bytes = b"", diff: bytes = b"",
                 fail: dict | None = None):
        self.toplevel = toplevel
        self.status = status
        self.diff = diff
        self.fail = fail or {}   # subcommand -> exception instance or int exit code
        self.calls: list[tuple] = []

    def __call__(self, args, cwd):
        args = tuple(args)
        self.calls.append(args)
        key = args[1] if args[1] != "rev-parse" else args[2]
        if key in self.fail:
            f = self.fail[key]
            if isinstance(f, BaseException):
                raise f
            return subprocess.CompletedProcess(args, f, b"", b"fatal")
        out = {
            "--show-toplevel": (self.toplevel + "\n").encode(),
            "--verify": (FAKE_HEAD + "\n").encode(),
            "status": self.status,
            "diff": self.diff,
        }[key]
        return subprocess.CompletedProcess(args, 0, out, b"")


@pytest.fixture
def git_stub(monkeypatch):
    """Stub git for service runs (fast, and asserts the four allowed commands)."""
    stub = _GitStub(os.path.realpath(ROOT))
    try:
        import storage.manifest as manifest
    except ImportError:          # code predating R2: nothing to stub
        yield stub
        return
    monkeypatch.setattr(manifest, "_git", stub)
    yield stub
    assert {c for c in stub.calls} <= GIT_COMMANDS


@pytest.fixture
def store(tmp_path, monkeypatch, git_stub):
    import storage.integration as integration
    from storage.store import RunStore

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
    from services import (
        STRATEGIES,
        BacktestService,
        BayesianOptimizationService,
        MonteCarloService,
        OptimizationService,
        ResearchService,
        WalkForwardService,
    )
    return {
        "bt": BacktestService(STRATEGIES),
        "mc": MonteCarloService(STRATEGIES),
        "opt": OptimizationService(STRATEGIES),
        "bay": BayesianOptimizationService(STRATEGIES),
        "wf": WalkForwardService(STRATEGIES),
        "res": ResearchService(),
    }


def _rich_backtest_request(csv: str, **kw):
    from services import BacktestRequest
    base = dict(
        params=dict(SMA_PARAMS), capital=25_000.0, commission=0.04, slippage=0.01,
        stop_loss_pct=0.02, take_profit_pct=0.05,
        cost_model_type="spread", cost_model_params={"spread_bps": 3.0},
        risk_manager_params={"max_position_weight": 0.8, "max_leverage": 1.5},
        volume_limit=0.5, periods_per_year=8760, close_on_end=True,
    )
    base.update(kw)
    return BacktestRequest("sma_cross", csv, **base)


# ------------------------------------------------------------------ #
#  1. Backtest round trip                                             #
# ------------------------------------------------------------------ #

def test_backtest_round_trip_reproduces_exactly(svc, store, csv_path):
    """Rebuild the request from the stored record and re-run: identical bytes.

    total_return in this codebase is a fraction: equity[-1] / initial_capital - 1
    (engine/metrics.py), and equity[0] == initial_capital (first fill is at bar 1).
    """
    from services.reproduce import request_from_record

    req = _rich_backtest_request(csv_path)
    out = svc["bt"].run(req)
    assert out.experiment_id
    rec = store.get(out.experiment_id)
    eq = out.internals.result.equity_curve
    trades = out.internals.result.trades
    assert len(trades) > 0
    assert eq.iloc[0] == req.capital
    assert out.metrics["total_return"] == pytest.approx(
        eq.iloc[-1] / eq.iloc[0] - 1, abs=1e-12)

    rebuilt = request_from_record(rec)
    assert rebuilt == req
    out2 = svc["bt"].run(rebuilt)
    eq2 = out2.internals.result.equity_curve
    assert eq2.to_numpy().tobytes() == eq.to_numpy().tobytes()
    assert eq2.index.equals(eq.index)
    pd.testing.assert_frame_equal(out2.internals.result.trades, trades, check_exact=True)

    stored_eq = store.load_equity(out.experiment_id)
    pd.testing.assert_series_equal(stored_eq, eq2, check_exact=True,
                                   check_names=False, check_freq=False)
    pd.testing.assert_frame_equal(store.load_trades(out.experiment_id),
                                  out2.internals.result.trades, check_exact=True)


# ------------------------------------------------------------------ #
#  2. Hash                                                            #
# ------------------------------------------------------------------ #

def test_config_hash_differs_when_stop_loss_differs(svc, store, csv_path):
    """Reproduced defect: SL 0.02 vs 0.03 used to share one config_hash."""
    a = svc["bt"].run(_rich_backtest_request(csv_path, stop_loss_pct=0.02))
    b = svc["bt"].run(_rich_backtest_request(csv_path, stop_loss_pct=0.03))
    ha = store.get(a.experiment_id).config_hash
    hb = store.get(b.experiment_id).config_hash
    assert ha is not None and hb is not None
    assert ha != hb


def test_config_hash_stable_and_key_order_independent(svc, store, csv_path):
    a = svc["bt"].run(_rich_backtest_request(csv_path))
    b = svc["bt"].run(_rich_backtest_request(csv_path))
    c = svc["bt"].run(_rich_backtest_request(
        csv_path, params={"slow": 20, "fast": 5},
        risk_manager_params={"max_leverage": 1.5, "max_position_weight": 0.8}))
    hashes = {store.get(r.experiment_id).config_hash for r in (a, b, c)}
    assert len(hashes) == 1
    rec = store.get(a.experiment_id)
    assert len(rec.manifest["config_sha256"]) == 64
    assert rec.config_hash == rec.manifest["config_sha256"][:16]


def test_n_jobs_excluded_from_hash_but_stored_exactly(svc, store, csv_path):
    from services import OptimizationRequest
    from services.config_builder import build_config

    req1 = OptimizationRequest("sma_cross", csv_path, param_grid=SMA_GRID, n_jobs=1)
    out = svc["opt"].run(req1)
    req2 = dataclasses.replace(req1, n_jobs=2)
    cfg = build_config(req2.capital, req2.commission, req2.slippage)
    id2 = store.save(out, request=req2, config=cfg)
    r1, r2 = store.get(out.experiment_id), store.get(id2)
    assert r1.config_hash == r2.config_hash
    assert r1.config["request"]["n_jobs"] == 1
    assert r2.config["request"]["n_jobs"] == 2


# ------------------------------------------------------------------ #
#  3. Effective config                                                #
# ------------------------------------------------------------------ #

def test_effective_config_recorded_and_diff_empty_after_rebuild(svc, store, csv_path):
    from services.config_builder import build_config
    from services.reproduce import effective_config_diff, request_from_record

    out = svc["bt"].run(_rich_backtest_request(csv_path))
    rec = store.get(out.experiment_id)
    eff = rec.config["effective_config"]
    for k in ("rebalance_band", "debit_rate", "credit_rate", "short_borrow_rate",
              "max_gross_leverage", "stop_loss_pct", "take_profit_pct"):
        assert k in eff
    assert eff["stop_loss_pct"] == 0.02
    assert eff["cost_model"]["__class__"] == "engine.costs.SpreadCost"
    assert eff["cost_model"]["params"] == {"spread_bps": 3.0, "commission_bps": 4.0}
    assert eff["risk_manager"]["__class__"] == "engine.risk.RiskManager"
    assert eff["risk_manager"]["params"]["max_leverage"] == 1.5
    assert rec.config["manifest_version"] == 1
    assert rec.manifest["config_hash_basis"] == "canonical_v1"

    r = request_from_record(rec)
    cfg = build_config(
        r.capital, r.commission, r.slippage, position_mode=r.position_mode,
        stop_loss_pct=r.stop_loss_pct, take_profit_pct=r.take_profit_pct,
        cost_model_type=r.cost_model_type, cost_model_params=r.cost_model_params,
        risk_manager_params=r.risk_manager_params, risk_free_rate=r.risk_free_rate,
        close_on_end=r.close_on_end, compute_regimes=r.compute_regimes,
        volume_limit=r.volume_limit, periods_per_year=r.periods_per_year,
    )
    assert effective_config_diff(rec, cfg) == []
    assert effective_config_diff(rec, dataclasses.replace(cfg, stop_loss_pct=0.03)) == [
        "stop_loss_pct"]


# ------------------------------------------------------------------ #
#  4. Walk-forward                                                    #
# ------------------------------------------------------------------ #

def test_walkforward_is_persisted(svc, store, csv_path):
    from services import WalkForwardRequest

    req = WalkForwardRequest("sma_cross", csv_path, param_grid=SMA_GRID,
                             train_bars=200, test_bars=100, n_jobs=1)
    out = svc["wf"].run(req)
    assert out.experiment_id is not None
    rec = store.get(out.experiment_id)
    assert rec.run_type == "walkforward"
    assert rec.extra["n_folds"] == out.n_folds == len(rec.extra["folds"]) > 0
    for f in rec.extra["folds"]:
        for k in ("train_start", "train_end", "test_start", "test_end"):
            assert isinstance(f[k], str)
            pd.Timestamp(f[k])   # parses as ISO
        assert isinstance(f["train_trial_count"], int)
        assert set(f) == {"fold", "train_start", "train_end", "test_start", "test_end",
                          "best_params", "best_train_metric", "test_metrics",
                          "train_trial_count"}
    assert rec.has_equity is True

    from services.reproduce import request_from_record
    rebuilt = dataclasses.replace(request_from_record(rec), n_jobs=1)
    out2 = svc["wf"].run(rebuilt)
    assert out2.n_folds == out.n_folds
    assert out2.metrics == out.metrics


# ------------------------------------------------------------------ #
#  5. Determinism                                                     #
# ------------------------------------------------------------------ #

def test_montecarlo_seeded_is_deterministic_and_rebuildable(svc, store, csv_path):
    from services import MonteCarloRequest
    from services.reproduce import request_from_record

    req = MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS, n_paths=50, seed=7)
    out = svc["mc"].run(req)
    rec = store.get(out.experiment_id)
    rp = rec.manifest["reproducibility"]
    assert rp["rebuildable"] is True and rp["deterministic"] is True, rp
    out2 = svc["mc"].run(request_from_record(rec))
    assert out2.stats == out.stats


def test_montecarlo_unseeded_is_not_deterministic(svc, store, csv_path):
    from services import MonteCarloRequest

    out = svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                          n_paths=20, seed=None))
    rp = store.get(out.experiment_id).manifest["reproducibility"]
    assert rp["deterministic"] is False
    assert any("seed" in r for r in rp["reasons"])


def test_bayesian_with_timeout_is_not_deterministic(svc, store, csv_path):
    from services import BayesianOptimizationRequest

    req = BayesianOptimizationRequest(
        "sma_cross", csv_path, param_space={"fast": [5, 10], "slow": [20, 40]},
        n_trials=3, seed=7, timeout=60.0, pruning=False)
    out = svc["bay"].run(req)
    rp = store.get(out.experiment_id).manifest["reproducibility"]
    assert rp["deterministic"] is False
    assert any("timeout" in r for r in rp["reasons"])


# ------------------------------------------------------------------ #
#  6. Optimisation, bayesian and research                             #
# ------------------------------------------------------------------ #

def _assert_full_manifest(rec):
    assert rec.config["manifest_version"] == 1
    assert "request" in rec.config and "effective_config" in rec.config
    assert rec.manifest["data_identity"]["status"] == "hashed"
    assert rec.manifest["reproducibility"]["rebuildable"] is True, rec.manifest[
        "reproducibility"]


def test_optimization_bayesian_research_manifests(svc, store, csv_path):
    from services import BayesianOptimizationRequest, OptimizationRequest, ResearchConfig
    from services.reproduce import request_from_record

    opt = svc["opt"].run(OptimizationRequest("sma_cross", csv_path, param_grid=SMA_GRID))
    _assert_full_manifest(store.get(opt.experiment_id))

    bay_req = BayesianOptimizationRequest(
        "sma_cross", csv_path, param_space={"fast": (5, 10), "slow": (20, 40)},
        n_trials=3, seed=7, pruning=False)
    bay = svc["bay"].run(bay_req)
    rec = store.get(bay.experiment_id)
    _assert_full_manifest(rec)
    assert rec.manifest["reproducibility"]["deterministic"] is True
    # tuple ranges and list choices mean different searches: both must survive
    assert request_from_record(rec).param_space == bay_req.param_space

    res_req = ResearchConfig(data_path=csv_path, trials=2, top_k=1, max_grid=4,
                             max_indicators=2, seed=7, research_mode=False)
    res = svc["res"].run(res_req)
    rec = store.get(res.experiment_id)
    assert rec.run_type == "research"
    _assert_full_manifest(rec)
    assert request_from_record(rec) == res_req


# ------------------------------------------------------------------ #
#  7. Legacy                                                          #
# ------------------------------------------------------------------ #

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


def test_manifest_version_recorded(store):
    """Reproduced defect: no manifest_version was stored."""
    run_id = store.save(_sample_response())
    rec = store.get(run_id)
    assert rec.manifest is not None
    assert rec.manifest.get("manifest_version") == 1


def test_legacy_save_without_request_keeps_stub_hash(store):
    from services.reproduce import NotReproducibleError, request_from_record

    resp = _sample_response()
    run_id = store.save(resp)
    rec = store.get(run_id)
    stub = {"data_path": "data/sample.csv"}
    assert rec.config == stub
    assert rec.config_hash == hashlib.sha256(
        json.dumps(stub, default=str).encode()).hexdigest()[:16]
    m = rec.manifest
    assert m["config_hash_basis"] == "legacy_stub"
    assert m["reproducibility"] == {"rebuildable": False, "deterministic": None,
                                    "reasons": ["no request/config supplied"]}
    assert "code_state" in m and "data_identity" in m
    with pytest.raises(NotReproducibleError) as ei:
        request_from_record(rec)
    assert "no request/config supplied" in ei.value.reasons


def test_old_format_row_loads_and_refuses_rebuild(store):
    from services.reproduce import NotReproducibleError, request_from_record

    old_manifest = {"experiment_id": "old0000000000000", "status": "completed",
                    "backtest_config": {"data_path": "x.csv"}}
    with store._write_txn() as conn:
        conn.execute(
            "INSERT INTO runs (run_id, run_type, created_at, strategy, data_path,"
            " config_json, config_hash, has_equity, has_trades, status, manifest_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, 'completed', ?)",
            ("old0000000000000", "backtest", "2026-01-01T00:00:00+00:00", "sma_cross",
             "x.csv", json.dumps({"data_path": "x.csv"}), "deadbeefdeadbeef",
             json.dumps(old_manifest)),
        )
    rec = store.get("old0000000000000")
    assert rec is not None and rec.manifest == old_manifest
    with pytest.raises(NotReproducibleError, match="legacy run"):
        request_from_record(rec)


# ------------------------------------------------------------------ #
#  8. Overrides                                                       #
# ------------------------------------------------------------------ #

def test_overrides_make_run_not_rebuildable(svc, store, csv_path):
    from strategy import SMACross

    req = dataclasses.replace(_rich_backtest_request(csv_path), strategy_name="my_sma")
    out = svc["bt"].run(req, overrides={"my_sma": SMACross})
    rp = store.get(out.experiment_id).manifest["reproducibility"]
    assert rp["rebuildable"] is False
    assert "request-scoped strategy override cannot be rebuilt from the manifest" in rp[
        "reasons"]


# ------------------------------------------------------------------ #
#  9. Data identity                                                   #
# ------------------------------------------------------------------ #

def test_changed_source_data_refuses_rebuild(svc, store, csv_path):
    from services.reproduce import NotReproducibleError, request_from_record

    out = svc["bt"].run(_rich_backtest_request(csv_path))
    rec = store.get(out.experiment_id)
    di = rec.manifest["data_identity"]
    assert di["status"] == "hashed"
    raw = Path(csv_path).read_bytes()
    assert di["sha256"] == hashlib.sha256(raw).hexdigest()
    assert di["size_bytes"] == len(raw)

    i = raw.rindex(b"1")
    Path(csv_path).write_bytes(raw[:i] + b"2" + raw[i + 1:])
    with pytest.raises(NotReproducibleError, match="source data changed"):
        request_from_record(rec)

    os.remove(csv_path)
    with pytest.raises(NotReproducibleError):
        request_from_record(rec)


def test_hashing_failure_marks_unavailable_and_still_saves(svc, store, csv_path, monkeypatch):
    import storage.manifest as manifest

    def boom(path):
        raise OSError("simulated read failure")

    monkeypatch.setattr(manifest, "_open_rb", boom)
    out = svc["bt"].run(_rich_backtest_request(csv_path))
    assert out.experiment_id is not None
    rec = store.get(out.experiment_id)
    di = rec.manifest["data_identity"]
    assert di["status"] == "unavailable"
    assert di["error"].startswith("OSError:")
    rp = rec.manifest["reproducibility"]
    assert rp["rebuildable"] is False
    assert any("unavailable" in r for r in rp["reasons"])


def test_lake_uri_is_not_hashed(tmp_path):
    from services import BacktestRequest
    from storage.manifest import capture_data_identity

    di = capture_data_identity(BacktestRequest("sma_cross", "lake://dukascopy/EURUSD/1h"))
    assert di["status"] == "not_hashed_lake_or_directory"
    assert di["dataset_ref"] is None
    assert di["limitation"] == ("data identity not recorded; use a DatasetRef for "
                                "reproducible lake data")
    di = capture_data_identity(BacktestRequest("sma_cross", str(tmp_path)))
    assert di["status"] == "not_hashed_lake_or_directory"


def test_data_hash_streams_in_chunks(tmp_path, monkeypatch):
    import storage.manifest as manifest
    from services import BacktestRequest

    p = tmp_path / "big.bin"
    blob = np.random.default_rng(0).bytes(int(2.5 * (1 << 20)))
    p.write_bytes(blob)
    sizes: list[int] = []
    real_open = manifest._open_rb

    class _Spy:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            sizes.append(n)
            return self.fh.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

    monkeypatch.setattr(manifest, "_open_rb", lambda path: _Spy(real_open(path)))
    di = manifest.capture_data_identity(BacktestRequest("sma_cross", str(p)))
    assert di["status"] == "hashed"
    assert di["sha256"] == hashlib.sha256(blob).hexdigest()
    assert sizes and all(0 < n <= (1 << 20) for n in sizes)


# ------------------------------------------------------------------ #
#  10. canonical()                                                    #
# ------------------------------------------------------------------ #

def test_canonical_rules():
    from storage.manifest import canonical, canonical_json, decode

    r: list = []
    assert canonical_json(canonical({"b": 1, "a": [1, 2]}, r)) == canonical_json(
        canonical({"a": [1, 2], "b": 1}, r))

    x = {"nan": float("nan"), "inf": float("inf"), "ninf": float("-inf"), "f": 0.5}
    c = canonical(x, r)
    assert c["nan"] == {"__float__": "nan"}
    assert c["inf"] == {"__float__": "inf"} and c["ninf"] == {"__float__": "-inf"}
    canonical_json(c)    # allow_nan=False must not raise
    d = decode(c)
    assert math.isnan(d["nan"]) and d["inf"] == math.inf and d["ninf"] == -math.inf
    assert d["f"] == 0.5

    assert canonical(np.float64(1.25), r) == 1.25
    assert type(canonical(np.int64(3), r)) is int

    class Color(enum.Enum):
        RED = "red"

    assert canonical(Color.RED, r) == "red"
    assert canonical_json(True) != canonical_json(1)
    assert canonical(True, r) is True
    assert r == []

    class Opaque:
        __slots__ = ()

        def __init__(self, *args, **kwargs):
            pass

    r2: list = []
    canonical({"thing": Opaque(), 1: "int key"}, r2)
    assert len(r2) >= 1

    r3: list = []

    class NoAttr:
        def __init__(self, missing):
            pass

    out = canonical(NoAttr(1), r3)
    assert out["__class__"].endswith("NoAttr")
    assert r3, "a missing constructor attribute must make the config incomplete"


def test_unknown_object_makes_config_incomplete(csv_path):
    from config import BacktestConfig
    from services import BacktestRequest
    from storage.manifest import build_run_config, reproducibility

    class Weird:
        def __init__(self, *, secret):
            self._secret = secret

    cfg = BacktestConfig(risk_manager=Weird(secret=1))
    req = BacktestRequest("sma_cross", csv_path)
    info = build_run_config("backtest", "sma_cross", req, cfg, False)
    assert info["config_complete"] is False and info["incomplete_reasons"]
    rp = reproducibility("backtest", req, info, {"status": "hashed"}, False)
    assert rp["rebuildable"] is False


# ------------------------------------------------------------------ #
#  11. Git fail-safe                                                  #
# ------------------------------------------------------------------ #

def _code_state(monkeypatch, stub, root):
    import storage.manifest as manifest
    monkeypatch.setattr(manifest, "_git", stub)
    cs = manifest.capture_code_state(str(root))
    assert set(stub.calls) <= GIT_COMMANDS
    return cs


@pytest.mark.parametrize("failure", [
    {"--show-toplevel": FileNotFoundError("git")},
    {"--show-toplevel": subprocess.TimeoutExpired("git", 5)},
    {"--show-toplevel": 128},
    "mismatch",
])
def test_git_failures_never_raise(monkeypatch, tmp_path, failure):
    if failure == "mismatch":
        stub = _GitStub("/somewhere/else")
    else:
        stub = _GitStub(os.path.realpath(tmp_path), fail=failure)
    cs = _code_state(monkeypatch, stub, tmp_path)
    assert cs["git_available"] is False
    assert cs["head"] is None and cs["dirty"] is None and cs["worktree_fingerprint"] is None


@pytest.mark.parametrize("exc", [FileNotFoundError("git"),
                                 subprocess.TimeoutExpired("git", 5), 1])
def test_git_every_command_failing_never_raises(monkeypatch, tmp_path, exc):
    stub = _GitStub(os.path.realpath(tmp_path),
                    fail={"--verify": exc, "status": exc, "diff": exc})
    cs = _code_state(monkeypatch, stub, tmp_path)
    assert cs["head"] is None and cs["dirty"] is None
    assert cs["worktree_fingerprint"] is None and cs["errors"]


def test_git_status_failing_alone_gives_dirty_none(monkeypatch, tmp_path):
    stub = _GitStub(os.path.realpath(tmp_path), fail={"status": 1})
    cs = _code_state(monkeypatch, stub, tmp_path)
    assert cs["head"] == FAKE_HEAD
    assert cs["dirty"] is None
    assert cs["worktree_fingerprint"] is None
    assert cs["errors"]


def test_git_clean_and_dirty(monkeypatch, tmp_path):
    clean = _code_state(monkeypatch, _GitStub(os.path.realpath(tmp_path)), tmp_path)
    assert clean["git_available"] is True
    assert clean["head"] == FAKE_HEAD and clean["dirty"] is False
    assert clean["tracked_dirty"] is False
    assert clean["untracked"]["count"] == 0 and clean["untracked"]["content_hashed"] is True
    assert clean["worktree_fingerprint"] is not None

    (tmp_path / "new.txt").write_bytes(b"hello")
    diff = b"diff --git a/x b/x\n+changed\n"
    status = b" M x\0?? new.txt\0R  b\0a\0"
    stub = _GitStub(os.path.realpath(tmp_path), status=status, diff=diff)
    dirty = _code_state(monkeypatch, stub, tmp_path)
    assert dirty["dirty"] is True and dirty["tracked_dirty"] is True
    assert dirty["tracked_diff_sha256"] == hashlib.sha256(diff).hexdigest()
    assert dirty["untracked"]["count"] == 1
    assert dirty["untracked"]["content_hashed"] is True
    assert dirty["worktree_fingerprint"] not in (None, clean["worktree_fingerprint"])

    (tmp_path / "new.txt").write_bytes(b"hellp")
    again = _code_state(monkeypatch, _GitStub(os.path.realpath(tmp_path), status=status,
                                              diff=diff), tmp_path)
    assert again["untracked"]["content_sha256"] != dirty["untracked"]["content_sha256"]


def test_git_untracked_symlink_hashes_target_not_content(monkeypatch, tmp_path):
    (tmp_path / "real.txt").write_bytes(b"x" * 10)
    os.symlink("real.txt", tmp_path / "link")
    stub = _GitStub(os.path.realpath(tmp_path), status=b"?? link\0")
    a = _code_state(monkeypatch, stub, tmp_path)
    (tmp_path / "real.txt").write_bytes(b"y" * 10)
    b = _code_state(monkeypatch, _GitStub(os.path.realpath(tmp_path),
                                          status=b"?? link\0"), tmp_path)
    assert a["untracked"]["content_hashed"] is True
    assert a["untracked"]["content_sha256"] == b["untracked"]["content_sha256"]


def test_git_untracked_over_cap_not_hashed(monkeypatch, tmp_path):
    import storage.manifest as manifest

    (tmp_path / "big.bin").write_bytes(b"0" * 2048)
    monkeypatch.setattr(manifest, "_UNTRACKED_CAP_BYTES", 1024)
    stub = _GitStub(os.path.realpath(tmp_path), status=b"?? big.bin\0")
    cs = _code_state(monkeypatch, stub, tmp_path)
    u = cs["untracked"]
    assert u["count"] == 1 and u["content_hashed"] is False and u["reason"]
    assert u["content_sha256"] is None
    assert cs["worktree_fingerprint"] is None
    assert cs["dirty"] is True


def test_real_git_capture_is_consistent():
    """The real read-only capture (not stubbed): consistency only."""
    from storage.manifest import capture_code_state

    cs = capture_code_state(str(ROOT))
    assert cs["head"] is None or (len(cs["head"]) == 40
                                  and all(ch in "0123456789abcdef" for ch in cs["head"]))
    assert cs["dirty"] in (True, False, None)
    if cs["git_available"] is False:
        assert cs["head"] is None and cs["dirty"] is None
    if cs["worktree_fingerprint"] is not None:
        assert cs["head"] is not None and cs["dirty"] is not None


# ------------------------------------------------------------------ #
#  12. Persistence failure                                            #
# ------------------------------------------------------------------ #

def test_persistence_failure_does_not_break_service(svc, store, csv_path):
    import storage.integration as integration

    class BrokenStore:
        def save(self, *a, **kw):
            raise RuntimeError("disk full")

    integration.reset_store(BrokenStore())
    out = svc["bt"].run(_rich_backtest_request(csv_path))
    assert out.experiment_id is None
    assert out.metrics


# ------------------------------------------------------------------ #
#  13. DatasetRef identity (N1)                                       #
# ------------------------------------------------------------------ #

_REF = dict(source="dukascopy", symbol="EURUSD", timeframe="1h", layer="silver")


def _ref_request(**ref_kw):
    from models.institutional import DatasetRef
    from services import BacktestRequest
    return BacktestRequest("sma_cross", "", dataset_ref=DatasetRef(**_REF, **ref_kw))


def _lineage(gen_id):
    return {"dataset_ref": {}, "generation": {"id": gen_id} if gen_id else None,
            "datasets": []}


def _rebuildable(req, di):
    from config import BacktestConfig
    from storage.manifest import build_run_config, reproducibility
    info = build_run_config("backtest", "sma_cross", req, BacktestConfig(), False)
    return reproducibility("backtest", req, info, di, False)


def test_dataset_ref_generation_id_is_pinned():
    from storage.manifest import capture_data_identity

    req = _ref_request(generation_id="gen-123")
    di = capture_data_identity(req, dataset_lineage=_lineage("gen-123"))
    assert di["status"] == "dataset_ref_pinned"
    assert di["generation_id"] == "gen-123"
    assert _rebuildable(req, di)["rebuildable"] is True


@pytest.mark.parametrize("snapshot", ["latest", "v1-tag"])
def test_dataset_ref_snapshot_is_mutable(snapshot):
    from storage.manifest import capture_data_identity

    req = _ref_request(snapshot=snapshot)
    di = capture_data_identity(req, dataset_lineage=_lineage("gen-9"))
    assert di["status"] == "dataset_ref_mutable"
    assert di["resolved_generation_id"] == "gen-9"
    assert di["reason"] == (f"DatasetRef uses mutable snapshot {snapshot!r}; "
                            "only a generation_id is immutable")
    rp = _rebuildable(req, di)
    assert rp["rebuildable"] is False
    assert any("mutable snapshot" in r for r in rp["reasons"])


@pytest.mark.parametrize("lineage", [None, _lineage(None), _lineage("other-gen")])
def test_dataset_ref_unresolved(lineage):
    from storage.manifest import capture_data_identity

    req = _ref_request(generation_id="gen-123")
    di = capture_data_identity(req, dataset_lineage=lineage)
    assert di["status"] == "dataset_ref_unresolved"
    assert di["reason"]
    rp = _rebuildable(req, di)
    assert rp["rebuildable"] is False
    assert any(di["reason"] in r for r in rp["reasons"])


def _record_from(req, di, run_type="backtest"):
    from config import BacktestConfig
    from storage.manifest import build_run_config, reproducibility
    from storage.store import RunRecord
    info = build_run_config(run_type, "sma_cross", req, BacktestConfig(), False)
    return RunRecord(
        run_id="r" * 16, run_type=run_type, created_at="", strategy="sma_cross",
        data_path="", config={"request": info["request"]}, config_hash=None,
        params=None, metrics=None, summary=None, extra=None, has_equity=False,
        has_trades=False,
        manifest={"manifest_version": 1, "data_identity": di,
                  "reproducibility": reproducibility(run_type, req, info, di, False)},
    )


def test_request_from_record_pins_generation_and_refuses_mismatch():
    from services.reproduce import NotReproducibleError, request_from_record
    from storage.manifest import capture_data_identity

    req = _ref_request(generation_id="gen-123")
    di = capture_data_identity(req, dataset_lineage=_lineage("gen-123"))
    rec = _record_from(req, di)
    rebuilt = request_from_record(rec)
    assert rebuilt.dataset_ref["generation_id"] == "gen-123"

    rec.manifest["data_identity"] = {**di, "generation_id": "gen-999"}
    with pytest.raises(NotReproducibleError, match="generation"):
        request_from_record(rec)

    mutable = _ref_request(snapshot="latest")
    rec = _record_from(mutable, capture_data_identity(
        mutable, dataset_lineage=_lineage("gen-1")))
    with pytest.raises(NotReproducibleError, match="mutable snapshot"):
        request_from_record(rec)


# ------------------------------------------------------------------ #
#  14. Data changing during execution (N2)                            #
# ------------------------------------------------------------------ #

def test_unchanged_file_pre_equals_post(svc, store, csv_path):
    out = svc["bt"].run(_rich_backtest_request(csv_path))
    di = store.get(out.experiment_id).manifest["data_identity"]
    assert di["status"] == "hashed"
    assert di["pre_sha256"] == di["post_sha256"] == di["sha256"]
    assert di["pre_hashed_at"] and di["post_hashed_at"]


def test_data_changed_during_execution(svc, store, csv_path, monkeypatch):
    import services.backtest_service as bs
    from services.reproduce import NotReproducibleError, request_from_record

    pre = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()

    class Tampering(bs.Backtester):
        def run(self, *a, **kw):
            result = super().run(*a, **kw)
            with open(csv_path, "ab") as fh:
                fh.write(b"\n")
            return result

    monkeypatch.setattr(bs, "Backtester", Tampering)
    out = svc["bt"].run(_rich_backtest_request(csv_path))
    assert out.experiment_id is not None
    rec = store.get(out.experiment_id)
    di = rec.manifest["data_identity"]
    post = hashlib.sha256(Path(csv_path).read_bytes()).hexdigest()
    assert di["status"] == "unavailable"
    assert di["reason"] == (f"source data changed during execution (pre-run sha256 {pre}, "
                            f"save-time sha256 {post})")
    rp = rec.manifest["reproducibility"]
    assert rp["rebuildable"] is False
    assert any("changed during execution" in r for r in rp["reasons"])
    with pytest.raises(NotReproducibleError):
        request_from_record(rec)


def test_direct_save_without_pre_hash_is_save_time_only(svc, store, csv_path):
    from services.config_builder import build_config

    req = _rich_backtest_request(csv_path)
    out = svc["bt"].run(req)
    cfg = build_config(req.capital, req.commission, req.slippage)
    rec = store.get(store.save(out, request=req, config=cfg))
    di = rec.manifest["data_identity"]
    assert di["status"] == "save_time_only"
    assert di["reason"] == ("no pre-run data hash; save-time hash cannot prove the data "
                            "used by the run")
    assert rec.manifest["reproducibility"]["rebuildable"] is False
