"""Tests for the FastAPI layer — uses httpx TestClient, no live server."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from httpx import ASGITransport, AsyncClient

from api.app import app

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv")
SAMPLE_2K = os.path.join(os.path.dirname(__file__), "..", "data", "sample_2k.csv")


@pytest.fixture
def client():
    """Synchronous test client."""
    from starlette.testclient import TestClient
    return TestClient(app)


@pytest.fixture
def async_client():
    """Async test client for async endpoint tests."""
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


# ─── GET /strategies ───────────────────────────────────────────────────

class TestStrategies:
    def test_list(self, client):
        r = client.get("/strategies")
        assert r.status_code == 200
        body = r.json()
        assert "strategies" in body
        assert "sma_cross" in body["strategies"]
        assert "rsi" in body["strategies"]


# ─── POST /backtest ────────────────────────────────────────────────────

class TestBacktest:
    def test_basic(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
        })
        assert r.status_code == 200
        body = r.json()
        assert body["strategy"] == "sma_cross"
        assert "summary" in body
        assert "metrics" in body
        assert "sharpe" in body["metrics"]
        assert "total_return" in body["metrics"]
        # no _internals leak
        assert "_internals" not in body

    def test_with_validation(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
            "validate": True,
        })
        assert r.status_code == 200
        body = r.json()
        assert "validation" in body
        assert body["validation"]["decision"] in ("APPROVED", "REJECTED", "REVIEW")
        assert "confidence" in body["validation"]
        assert "reasons" in body["validation"]
        assert "validation_summary" in body

    def test_without_validation(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
        })
        body = r.json()
        assert body.get("validation") is None

    def test_rsi_strategy(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "rsi",
            "data_path": SAMPLE,
            "params": {"period": 3, "oversold": 30, "overbought": 70},
        })
        assert r.status_code == 200
        assert "Total Return" in r.json()["summary"]

    def test_custom_capital(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
            "capital": 50_000,
        })
        assert r.status_code == 200

    def test_unknown_strategy_422(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "nonexistent",
            "data_path": SAMPLE,
        })
        assert r.status_code == 422
        assert "Unknown strategy" in r.json()["detail"]

    def test_missing_data_file_404(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": "data/does_not_exist_12345.csv",   # A-30: inside the data root
        })
        assert r.status_code == 404

    def test_negative_capital_422(self, client):
        r = client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "capital": -100,
        })
        assert r.status_code == 422  # Pydantic gt=0

    def test_missing_strategy_name_422(self, client):
        r = client.post("/backtest", json={
            "data_path": SAMPLE,
        })
        assert r.status_code == 422


# ─── POST /montecarlo ─────────────────────────────────────────────────

class TestMonteCarlo:
    def test_basic(self, client):
        r = client.post("/montecarlo", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
            "n_paths": 30,
            "seed": 42,
        })
        assert r.status_code == 200
        body = r.json()
        assert body["strategy"] == "sma_cross"
        assert body["n_paths"] == 30
        assert body["method"] == "block"
        assert "backtest_summary" in body
        assert "montecarlo_summary" in body
        assert "_internals" not in body

    def test_stats_keys(self, client):
        r = client.post("/montecarlo", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
            "n_paths": 30,
            "seed": 42,
        })
        stats = r.json()["stats"]
        for key in (
            "prob_ruin", "median_final_return", "mean_final_return",
            "p5_final_return", "p95_final_return",
            "median_max_drawdown", "worst_max_drawdown",
        ):
            assert key in stats
            assert isinstance(stats[key], (int, float))

    def test_zero_drawdown_gives_zero_ruin(self, client, tmp_path, monkeypatch):
        """A-01: ruin_threshold is a positive loss fraction at the API. Long-only
        SMA cross on a strictly rising series: the only equity dip is the entry
        commission, far above -50%, so prob_ruin must be 0 (it was always 1.0)."""
        import numpy as np
        import pandas as pd

        from config.platform import platform_settings
        monkeypatch.setattr(platform_settings, "api_data_roots", [tmp_path])   # A-30
        c = 100 * 1.01 ** np.arange(200)
        path = tmp_path / "rising.csv"
        pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=200, freq="h"),
                      "Open": c, "High": c, "Low": c, "Close": c,
                      "Volume": 1000.0}).to_csv(path, index=False)
        r = client.post("/montecarlo", json={
            "strategy_name": "sma_cross", "data_path": str(path),
            "params": {"fast": 3, "slow": 5}, "n_paths": 100, "seed": 1,
            "ruin_threshold": 0.5,
        })
        assert r.status_code == 200
        stats = r.json()["stats"]
        assert stats["worst_max_drawdown"] > -0.01
        assert stats["prob_ruin"] == 0.0

    def test_bootstrap_method(self, client):
        r = client.post("/montecarlo", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
            "n_paths": 30,
            "method": "bootstrap",
            "seed": 1,
        })
        assert r.status_code == 200
        assert r.json()["method"] == "bootstrap"

    def test_invalid_method_422(self, client):
        r = client.post("/montecarlo", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "n_paths": 30,
            "method": "invalid_method",
        })
        assert r.status_code == 422

    def test_paths_too_low_422(self, client):
        r = client.post("/montecarlo", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "n_paths": 1,
        })
        assert r.status_code == 422


# ─── POST /optimize ───────────────────────────────────────────────────

class TestOptimize:
    def test_basic(self, client):
        r = client.post("/optimize", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "param_grid": {"fast": [2, 3, 4], "slow": [4, 5, 6]},
        })
        assert r.status_code == 200
        body = r.json()
        assert body["strategy"] == "sma_cross"
        assert body["total_combinations"] == 9
        assert body["target"] == "sharpe"
        assert "best_params" in body
        assert "best_metric" in body
        assert isinstance(body["best_metric"], float)
        assert "best_result_summary" in body
        assert "_internals" not in body

    def test_top_runs_structured(self, client):
        r = client.post("/optimize", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "param_grid": {"fast": [2, 3], "slow": [4, 5]},
            "top": 2,
        })
        body = r.json()
        assert "top_runs" in body
        assert isinstance(body["top_runs"], list)
        assert len(body["top_runs"]) <= 2
        # no text representation in API response
        assert "top_runs_text" not in body

    def test_unknown_strategy_422(self, client):
        r = client.post("/optimize", json={
            "strategy_name": "nonexistent",
            "data_path": SAMPLE,
            "param_grid": {"fast": [2, 3]},
        })
        assert r.status_code == 422

    def test_missing_param_grid_422(self, client):
        r = client.post("/optimize", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
        })
        assert r.status_code == 422


# ─── POST /research ───────────────────────────────────────────────────

class TestResearch:
    def test_basic(self, client):
        r = client.post("/research", json={
            "data_path": SAMPLE_2K,
            "trials": 2,
            "top_k": 1,
            "holdout": 0,
            "max_grid": 4,
            "seed": 42,
        })
        assert r.status_code == 200
        body = r.json()
        assert body["trials"] == 2
        assert body["top_k"] == 1
        assert "summary" in body
        assert "total_trials" in body
        assert "approved_count" in body
        assert "selected_count" in body
        assert isinstance(body["selected"], list)
        assert "_internals" not in body

    def test_selected_structure(self, client):
        r = client.post("/research", json={
            "data_path": SAMPLE_2K,
            "trials": 2,
            "top_k": 1,
            "holdout": 0,
            "max_grid": 4,
            "seed": 42,
        })
        body = r.json()
        if body["selected"]:
            s = body["selected"][0]
            assert "trial_id" in s
            assert "indicator_names" in s
            assert "best_params" in s
            assert "sharpe" in s
            assert "decision" in s

    def test_missing_data_404(self, client):
        r = client.post("/research", json={
            "data_path": "data/does_not_exist_12345.csv",   # A-30: inside the data root
            "trials": 1,
        })
        assert r.status_code == 404


# ─── Async endpoint test ──────────────────────────────────────────────

class TestAsync:
    @pytest.mark.anyio
    async def test_backtest_async(self, async_client):
        r = await async_client.post("/backtest", json={
            "strategy_name": "sma_cross",
            "data_path": SAMPLE,
            "params": {"fast": 3, "slow": 5},
        })
        assert r.status_code == 200
        assert "sharpe" in r.json()["metrics"]

    @pytest.mark.anyio
    async def test_strategies_async(self, async_client):
        r = await async_client.get("/strategies")
        assert r.status_code == 200
        assert "sma_cross" in r.json()["strategies"]


# ── Batch B10a: A-30 data_path validation ─────────────────────────────

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ENDPOINTS = [
    ("/backtest", {"strategy_name": "sma_cross", "params": {"fast": 3, "slow": 5}}),
    ("/optimize", {"strategy_name": "sma_cross", "param_grid": {"fast": [3], "slow": [5]}}),
    ("/optimize/bayesian", {"strategy_name": "sma_cross", "param_space": {"fast": [3, 5]}}),
    ("/montecarlo", {"strategy_name": "sma_cross", "params": {"fast": 3, "slow": 5}}),
    ("/research", {"trials": 1}),
]


def _outside_csv(tmp_path):
    c = 100 * 1.01 ** np.arange(60)
    p = tmp_path / "outside.csv"
    pd.DataFrame({"Date": pd.date_range("2024-01-01", periods=60), "Open": c, "High": c,
                  "Low": c, "Close": c, "Volume": 1.0}).to_csv(p, index=False)
    return p


@pytest.mark.parametrize("endpoint,body", _ENDPOINTS)
def test_empty_data_path_is_a_422(client, endpoint, body):
    """A-30: data_path defaults to "" and Path("") is the cwd, so the old
    error was an IsADirectoryError -> 500. Without data_path or dataset_ref
    the request is invalid: 422."""
    r = client.post(endpoint, json={**body, "data_path": ""})
    assert r.status_code == 422
    assert "data_path or dataset_ref" in r.json()["detail"]


@pytest.mark.parametrize("endpoint,body", _ENDPOINTS)
def test_paths_outside_the_data_roots_are_refused(client, endpoint, body, tmp_path):
    """A-30: data_path accepted any server path (a valid CSV outside the
    data directory backtested with 200; /etc/hosts was read and its content
    echoed in the error). Paths must resolve inside an allowed data root
    (default: the repo's data/ directory): 403, before the file is opened."""
    for path in (str(_outside_csv(tmp_path)), "/etc/hosts", "data/../pyproject.toml"):
        r = client.post(endpoint, json={**body, "data_path": path})
        assert r.status_code == 403, (path, r.status_code)
        assert "outside the allowed data roots" in r.json()["detail"]


def test_symlink_out_of_the_root_is_refused(client, tmp_path, monkeypatch):
    """Resolution follows symlinks: a link inside an allowed root that points
    outside it is refused."""
    from config.platform import platform_settings
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.csv").symlink_to(_outside_csv(tmp_path))
    monkeypatch.setattr(platform_settings, "api_data_roots", [root])
    r = client.post("/backtest", json={"strategy_name": "sma_cross",
                                       "data_path": str(root / "link.csv")})
    assert r.status_code == 403


def test_configured_root_and_lake_uris_are_allowed(client, tmp_path, monkeypatch):
    from config.platform import platform_settings
    monkeypatch.setattr(platform_settings, "api_data_roots", [tmp_path])
    r = client.post("/backtest", json={"strategy_name": "sma_cross",
                                       "data_path": str(_outside_csv(tmp_path)),
                                       "params": {"fast": 3, "slow": 5}})
    assert r.status_code == 200
    r = client.post("/backtest", json={"strategy_name": "sma_cross",
                                       "data_path": "lake://none/XXX/1h"})
    assert r.status_code != 403   # lake URIs are resolved inside the lake


@pytest.mark.parametrize("path,status", [
    ("data", 422), ("data/", 422),                 # a directory inside the root
    ("data/x\x00.csv", 422),                       # embedded NUL
    ("data/catalog.db", 422),                      # not a data file type
])
def test_bad_paths_inside_the_root_are_422(client, path, status):
    r = client.post("/backtest", json={"strategy_name": "sma_cross", "data_path": path})
    assert r.status_code == status, (path, r.status_code, r.text[:120])


def test_filesystem_root_as_data_root(client, monkeypatch):
    """commonpath containment: a root of "/" contains every absolute path
    (old prefix check built "//" and matched nothing)."""
    import os
    from pathlib import Path

    from config.platform import platform_settings
    monkeypatch.setattr(platform_settings, "api_data_roots", [Path("/")])
    sample = os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv")
    r = client.post("/backtest", json={"strategy_name": "sma_cross",
                                       "data_path": os.path.abspath(sample),
                                       "params": {"fast": 3, "slow": 5}})
    assert r.status_code == 200


def test_montecarlo_accepts_a_dataset_ref_only_body(client):
    """User decision 2026-12-21: MonteCarloIn.data_path is optional ("")
    like the other four endpoints; a dataset_ref-only body reaches the ref
    loader (here: no such catalog snapshot -> 422 from the loader), instead
    of failing schema validation for a missing data_path."""
    ref = {"source": "t", "symbol": "EURUSD", "timeframe": "1h", "layer": "gold",
           "snapshot": "latest"}
    r = client.post("/montecarlo", json={"strategy_name": "sma_cross", "dataset_ref": ref})
    assert r.status_code == 422
    assert "DatasetRef" in r.json()["detail"]


def test_montecarlo_schema_data_path_optional():
    from api.schemas import MonteCarloIn
    assert MonteCarloIn(strategy_name="sma_cross").data_path == ""
    assert "data_path" not in MonteCarloIn.model_json_schema().get("required", [])


# ── DELETE /history/{run_id}: run_id validation (CodeQL path injection) ─

class _HistoryResponse:
    """Minimal response-like object: saved without artifacts."""
    strategy, data_path, params = "t", "data/x.csv", {"a": 1}
    metrics, summary, internals = {"sharpe": 1.0}, "s", None

    def to_dict(self):
        return {"strategy": self.strategy, "data_path": self.data_path,
                "params": self.params, "metrics": self.metrics}


@pytest.fixture
def history_store(tmp_path, monkeypatch):
    """A temporary RunStore behind the /history endpoints."""
    import api.app as api_app
    from storage.store import RunStore
    store = RunStore(db_path=str(tmp_path / "runs.db"),
                     artifact_dir=str(tmp_path / "artifacts"))
    monkeypatch.setattr(api_app, "get_store", lambda: store)
    yield store
    store.close()


def test_delete_history_valid_id_is_deleted(client, history_store):
    """Regression guard (also passes on the pre-fix code): API semantics for
    a valid id are unchanged, 200 {"deleted": id}."""
    rid = history_store.save(_HistoryResponse())
    r = client.delete(f"/history/{rid}")
    assert r.status_code == 200
    assert r.json() == {"deleted": rid}
    assert history_store.get(rid) is None


@pytest.mark.parametrize("bad", ["ABCDEF0123456789", "0" * 15, "0" * 17,
                                 "zzzzzzzzzzzzzzzz", "..evil", "nonexistent"])
def test_delete_history_invalid_id_is_404(client, history_store, bad):
    """Regression guard (also passes on the pre-fix code, where no row has
    these ids): an invalid id keeps the 404 "Run X not found" response and
    leaves other runs alone. The tampered-row test below discriminates."""
    keep = history_store.save(_HistoryResponse())
    r = client.delete(f"/history/{bad}")
    assert r.status_code == 404
    assert r.json()["detail"] == f"Run {bad} not found"
    assert history_store.get(keep) is not None


def test_delete_history_tampered_row_is_404(client, history_store, tmp_path):
    """A stored row whose run_id is not save()'s format (uppercase hex here,
    as in a tampered database) is not deleted through the API: 404, the row
    and its artifact file stay."""
    import sqlite3

    rid = history_store.save(_HistoryResponse())
    bad = "0123456789ABCDEF"
    con = sqlite3.connect(str(tmp_path / "runs.db"))
    con.execute("UPDATE runs SET run_id = ? WHERE run_id = ?", (bad, rid))
    con.commit()
    con.close()
    art = tmp_path / "artifacts" / f"{bad}_equity.csv"
    art.write_text("sentinel")
    r = client.delete(f"/history/{bad}")
    assert r.status_code == 404
    assert art.read_text() == "sentinel"
    con = sqlite3.connect(str(tmp_path / "runs.db"))
    assert con.execute("SELECT COUNT(*) FROM runs WHERE run_id = ?", (bad,)).fetchone()[0] == 1
    con.close()
