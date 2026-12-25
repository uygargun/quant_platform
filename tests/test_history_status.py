"""R3-lite: honest saved history (run status classification, UI and `qp history`).

``storage.run_status.classify_run`` decides from the stored manifest alone
whether a saved run is reproducible, not reproducible, or legacy. The saved
history (UI and CLI) shows only reproducible runs by default and says how many
were hidden.

Isolation: every test uses its own RunStore under ``tmp_path`` (installed with
``storage.integration.reset_store`` and restored at teardown); git capture is
stubbed for in-process saves; UI preferences are stubbed. The subprocess tests
use the session store that tests/conftest.py (or safe_pytest) redirects, and
only look at rows for their own temp CSV.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MAIN = str(ROOT / "main.py")
N_BARS = 400
SMA_PARAMS = {"fast": 5, "slow": 20}

LEGACY_TEXT = (
    "Legacy run: saved before reproducibility manifests (R2) or with an incomplete "
    "manifest. Its configuration record is incomplete, it may predate later correctness "
    "fixes or come from test runs, and it cannot be reproduced. Treat its numbers as "
    "historical only."
)
EMPTY_TEXT = (
    "No reproducible saved runs yet. Runs saved before R2 are legacy; tick "
    "'Show non-reproducible and legacy runs' to see them."
)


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
    monkeypatch.setattr(integration, "get_store_for_streamlit", lambda: s)
    try:
        yield s
    finally:
        s.close()
        integration._store, integration._disabled = prev_store, prev_disabled


@pytest.fixture(scope="module")
def svc():
    from services import STRATEGIES, BacktestService, MonteCarloService
    return {"bt": BacktestService(STRATEGIES), "mc": MonteCarloService(STRATEGIES)}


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


def _insert_pre_r2(store, run_id: str, created_at: str = "2026-01-01T00:00:00+00:00"):
    """A row as written before R2: no manifest_version."""
    old_manifest = {"experiment_id": run_id, "status": "completed",
                    "backtest_config": {"data_path": "x.csv"}}
    with store._write_txn() as conn:
        conn.execute(
            "INSERT INTO runs (run_id, run_type, created_at, strategy, data_path,"
            " config_json, config_hash, metrics_json, has_equity, has_trades, status,"
            " manifest_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 'completed', ?)",
            (run_id, "backtest", created_at, "sma_cross", "x.csv",
             json.dumps({"data_path": "x.csv"}), "deadbeefdeadbeef",
             json.dumps({"sharpe": 0.5}), json.dumps(old_manifest)),
        )


# ------------------------------------------------------------------ #
#  Classification table                                               #
# ------------------------------------------------------------------ #

def _full_manifest(**over):
    m = {
        "manifest_version": 1,
        "config_hash_basis": "canonical_v1",
        "config_sha256": "f" * 64,
        "data_identity": {"status": "hashed", "path": "x.csv", "sha256": "a" * 64},
        "reproducibility": {"rebuildable": True, "deterministic": True, "reasons": []},
    }
    m.update(over)
    return m


_FULL_CONFIG = {"manifest_version": 1, "request": {"strategy_name": "sma_cross"},
                "effective_config": {"initial_capital": 10_000.0}}


def _rec(manifest, config=_FULL_CONFIG, run_type="backtest"):
    from storage.store import RunRecord
    return RunRecord(
        run_id="r" * 16, run_type=run_type, created_at="2026-12-01T00:00:00+00:00",
        strategy="sma_cross", data_path="x.csv", config=config, config_hash=None,
        params=None, metrics={"sharpe": 1.0}, summary=None, extra=None,
        has_equity=False, has_trades=False, manifest=manifest,
    )


def _rp(**kw):
    rp = {"rebuildable": True, "deterministic": True, "reasons": []}
    rp.update(kw)
    return rp


def _rp_missing(key):
    rp = _rp()
    del rp[key]
    return rp


PRE_R2 = ("legacy", "Legacy (pre-R2)", ("saved before reproducibility manifests (R2)",))
INCOMPLETE_CFG = ("legacy", "Legacy (incomplete manifest)",
                  ("saved without a complete request/config",))
NR = "Saved, not reproducible"

CASES = [
    ("null_manifest", _rec(None), PRE_R2),
    ("empty_manifest", _rec({}), PRE_R2),
    ("manifest_not_dict", _rec(["manifest_version"]), PRE_R2),
    ("no_manifest_version", _rec({"experiment_id": "x", "status": "completed"}), PRE_R2),
    ("version_true", _rec(_full_manifest(manifest_version=True)),
     ("legacy", "Legacy (incomplete manifest)", ("unsupported manifest_version True",))),
    ("version_2", _rec(_full_manifest(manifest_version=2)),
     ("legacy", "Legacy (incomplete manifest)", ("unsupported manifest_version 2",))),
    ("version_str", _rec(_full_manifest(manifest_version="1")),
     ("legacy", "Legacy (incomplete manifest)", ("unsupported manifest_version '1'",))),
    ("legacy_stub", _rec(_full_manifest(config_hash_basis="legacy_stub")), INCOMPLETE_CFG),
    ("no_basis", _rec({k: v for k, v in _full_manifest().items()
                       if k != "config_hash_basis"}), INCOMPLETE_CFG),
    ("config_none", _rec(_full_manifest(), config=None), INCOMPLETE_CFG),
    ("config_no_request", _rec(_full_manifest(),
                               config={"effective_config": {"a": 1}}), INCOMPLETE_CFG),
    ("config_no_effective", _rec(_full_manifest(),
                                 config={"request": {"a": 1}}), INCOMPLETE_CFG),
    ("repro_missing", _rec({k: v for k, v in _full_manifest().items()
                            if k != "reproducibility"}),
     ("not_reproducible", NR, ("reproducibility status missing",))),
    ("repro_not_dict", _rec(_full_manifest(reproducibility=[True])),
     ("not_reproducible", NR, ("reproducibility status missing",))),
    ("rebuildable_false", _rec(_full_manifest(reproducibility=_rp(
        rebuildable=False, reasons=["data identity not verifiable (status: save_time_only)"]))),
     ("not_reproducible", NR, ("data identity not verifiable (status: save_time_only)",))),
    ("rebuildable_false_no_reason", _rec(_full_manifest(reproducibility=_rp(rebuildable=False))),
     ("not_reproducible", NR, ("rebuildable is false",))),
    ("rebuildable_none", _rec(_full_manifest(reproducibility=_rp(rebuildable=None))),
     ("not_reproducible", NR, ("rebuildable is false",))),
    ("rebuildable_0", _rec(_full_manifest(reproducibility=_rp(rebuildable=0))),
     ("not_reproducible", NR, ("rebuildable is false",))),
    ("rebuildable_1", _rec(_full_manifest(reproducibility=_rp(rebuildable=1))),
     ("not_reproducible", NR, ("rebuildable is false",))),
    ("rebuildable_str_true", _rec(_full_manifest(reproducibility=_rp(rebuildable="true"))),
     ("not_reproducible", NR, ("rebuildable is false",))),
    ("rebuildable_missing", _rec(_full_manifest(reproducibility=_rp_missing("rebuildable"))),
     ("not_reproducible", NR, ("rebuildable is false",))),
    ("deterministic_false", _rec(_full_manifest(reproducibility=_rp(
        deterministic=False, reasons=["seed is None: random draws differ between runs"]))),
     ("not_reproducible", NR, ("seed is None: random draws differ between runs",))),
    ("deterministic_none", _rec(_full_manifest(reproducibility=_rp(deterministic=None))),
     ("not_reproducible", NR, ("run is not deterministic",))),
    ("deterministic_missing",
     _rec(_full_manifest(reproducibility=_rp_missing("deterministic"))),
     ("not_reproducible", NR, ("run is not deterministic",))),
    ("inconsistent_data_identity", _rec(_full_manifest(
        data_identity={"status": "save_time_only", "sha256": "a" * 64})),
     ("not_reproducible", NR, ("inconsistent manifest: data identity save_time_only",))),
    ("data_identity_missing", _rec({k: v for k, v in _full_manifest().items()
                                    if k != "data_identity"}),
     ("not_reproducible", NR, ("inconsistent manifest: data identity None",))),
    ("unknown_run_type", _rec(_full_manifest(), run_type="portfolio"),
     ("not_reproducible", NR, ("unknown run type portfolio",))),
    ("pinned_dataset_ref", _rec(_full_manifest(
        data_identity={"status": "dataset_ref_pinned", "generation_id": "g1"})),
     ("reproducible", "Reproducible", ())),
    ("fully_reproducible", _rec(_full_manifest()), ("reproducible", "Reproducible", ())),
]


@pytest.mark.parametrize("record,expected", [c[1:] for c in CASES],
                         ids=[c[0] for c in CASES])
def test_classification_table(record, expected):
    from storage.run_status import LEGACY, NOT_REPRODUCIBLE, REPRODUCIBLE, classify_run

    assert (LEGACY, NOT_REPRODUCIBLE, REPRODUCIBLE) == (
        "legacy", "not_reproducible", "reproducible")
    st = classify_run(record)
    assert (st.status, st.label, st.reasons) == expected
    assert isinstance(st.reasons, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        st.status = "x"


@pytest.mark.parametrize("record", [
    _rec(_full_manifest(data_identity="oops")),
    _rec(_full_manifest(reproducibility=_rp(rebuildable=False, reasons=5))),
    object(),
    None,
], ids=["data_identity_str", "reasons_int", "plain_object", "none"])
def test_malformed_manifest_never_raises(record):
    from storage.run_status import NOT_REPRODUCIBLE, classify_run

    st = classify_run(record)
    assert st.status == NOT_REPRODUCIBLE
    assert len(st.reasons) == 1 and st.reasons[0].startswith("classification error: ")


def test_classify_does_not_touch_the_store(store, svc, csv_path, monkeypatch):
    from services import BacktestRequest
    from storage.run_status import classify_run

    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    rec = store.get(out.experiment_id)

    def boom(*a, **k):
        raise AssertionError("classify_run touched the store")

    for name in ("get", "query", "save", "load_equity", "load_trades", "delete"):
        monkeypatch.setattr(store, name, boom)
    assert classify_run(rec).status == "reproducible"


# ------------------------------------------------------------------ #
#  Real saved runs: classification agrees with request_from_record    #
# ------------------------------------------------------------------ #

def test_real_runs_agree_with_request_from_record(store, svc, csv_path):
    from services import BacktestRequest, MonteCarloRequest
    from services.config_builder import build_config
    from services.reproduce import NotReproducibleError, request_from_record
    from storage.run_status import LEGACY, NOT_REPRODUCIBLE, REPRODUCIBLE, classify_run

    req = BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS)
    out = svc["bt"].run(req)
    rec = store.get(out.experiment_id)
    assert classify_run(rec).status == REPRODUCIBLE
    assert request_from_record(rec) == req              # REPRODUCIBLE => rebuild succeeds

    seeded = svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                             n_paths=20, seed=7))
    srec = store.get(seeded.experiment_id)
    assert classify_run(srec).status == REPRODUCIBLE
    request_from_record(srec)

    # deterministic False: an unseeded MonteCarlo, real save
    unseeded = svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                               n_paths=20, seed=None))
    urec = store.get(unseeded.experiment_id)
    st = classify_run(urec)
    assert st.status == NOT_REPRODUCIBLE and st.label == NR
    assert any("seed" in r for r in st.reasons)

    # rebuildable False (no pre-run data hash): both reject
    nr_id = store.save(out, request=req,
                       config=build_config(req.capital, req.commission, req.slippage))
    nrec = store.get(nr_id)
    assert nrec.manifest["reproducibility"]["rebuildable"] is False
    st = classify_run(nrec)
    assert st.status == NOT_REPRODUCIBLE
    assert st.reasons == tuple(nrec.manifest["reproducibility"]["reasons"])
    with pytest.raises(NotReproducibleError):
        request_from_record(nrec)

    # legacy stub save (no request/config): both reject
    lrec = store.get(store.save(_sample_response()))
    assert classify_run(lrec).status == LEGACY
    with pytest.raises(NotReproducibleError):
        request_from_record(lrec)

    _insert_pre_r2(store, "old0000000000000")
    prec = store.get("old0000000000000")
    assert classify_run(prec).label == "Legacy (pre-R2)"
    with pytest.raises(NotReproducibleError):
        request_from_record(prec)


# ------------------------------------------------------------------ #
#  saved_history                                                      #
# ------------------------------------------------------------------ #

def _insert_row(store, run_id, created_at, manifest, config=_FULL_CONFIG, run_type="backtest"):
    with store._write_txn() as conn:
        conn.execute(
            "INSERT INTO runs (run_id, run_type, created_at, strategy, data_path,"
            " config_json, config_hash, metrics_json, has_equity, has_trades, status,"
            " manifest_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 'completed', ?)",
            (run_id, run_type, created_at, "sma_cross", "x.csv",
             None if config is None else json.dumps(config), None,
             json.dumps({"sharpe": 1.0}), None if manifest is None else json.dumps(manifest)),
        )


def _mixed_store(store):
    """Oldest first: R1, L1, N1, R2, L2, R3 (L = legacy, N = not reproducible)."""
    nr = _full_manifest(reproducibility=_rp(deterministic=False, reasons=["seed is None"]))
    rows = [("R1", _full_manifest()), ("L1", None), ("N1", nr), ("R2", _full_manifest()),
            ("L2", _full_manifest(config_hash_basis="legacy_stub")), ("R3", _full_manifest())]
    for i, (rid, m) in enumerate(rows):
        _insert_row(store, rid, f"2026-12-0{i + 1}T00:00:00+00:00", m)


def test_saved_history_hides_by_default(store):
    from ui.state import saved_history

    _mixed_store(store)
    entries, summary = saved_history()
    assert [e["id"] for e in entries] == ["R3", "R2", "R1"]
    assert summary == {"scanned": 6, "hidden_legacy": 2, "hidden_not_reproducible": 1,
                       "scan_limit_reached": False}
    for e in entries:
        assert e["status"] == "reproducible"
        assert e["status_label"] == "Reproducible"
        assert e["status_reasons"] == ()
        for k in ("id", "timestamp", "type", "label", "metrics", "equity_curve",
                  "full_output", "persistent", "has_equity"):
            assert k in e
        assert e["persistent"] is True


def test_saved_history_include_hidden(store):
    from ui.state import persistent_history, saved_history

    _mixed_store(store)
    entries, summary = saved_history(include_hidden=True)
    assert [e["id"] for e in entries] == ["R3", "L2", "R2", "N1", "L1", "R1"]
    assert summary == {"scanned": 6, "hidden_legacy": 0, "hidden_not_reproducible": 0,
                       "scan_limit_reached": False}
    by_id = {e["id"]: e for e in entries}
    assert by_id["L1"]["status"] == "legacy"
    assert by_id["L1"]["status_label"] == "Legacy (pre-R2)"
    assert by_id["N1"]["status"] == "not_reproducible"
    assert by_id["N1"]["status_reasons"] == ("seed is None",)
    # same entry format as persistent_history, plus the status keys
    plain = {e["id"]: e for e in persistent_history(limit=50)}
    for rid, e in by_id.items():
        base = {k: v for k, v in e.items()
                if k not in ("status", "status_label", "status_reasons")}
        assert base == plain[rid]


def test_saved_history_limit_applies_after_filtering(store):
    from ui.state import saved_history

    _mixed_store(store)
    entries, summary = saved_history(limit=2)
    assert [e["id"] for e in entries] == ["R3", "R2"]
    assert summary["hidden_legacy"] == 1 and summary["hidden_not_reproducible"] == 0
    assert summary["scanned"] == 3
    assert summary["scan_limit_reached"] is False


def test_saved_history_scan_limit_reached(store):
    from ui.state import saved_history

    _mixed_store(store)
    entries, summary = saved_history(limit=50, scan_limit=4)
    assert [e["id"] for e in entries] == ["R3", "R2"]
    assert summary == {"scanned": 4, "hidden_legacy": 1, "hidden_not_reproducible": 1,
                       "scan_limit_reached": True}


def test_saved_history_no_store(monkeypatch):
    import storage.integration as integration
    from ui.state import saved_history

    monkeypatch.setattr(integration, "get_store_for_streamlit", lambda: None)
    entries, summary = saved_history()
    assert entries == []
    assert summary["scanned"] == 0 and summary["scan_limit_reached"] is False


def test_saved_history_performance_3600_rows(store):
    """3,600 legacy rows (copies of a real legacy save): saved_history(limit=50)
    scans them all (none is visible) in under 1.0 s."""
    from ui.state import saved_history

    run_id = store.save(_sample_response())
    cur = store._conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,))
    cols = [d[0] for d in cur.description]
    row = dict(zip(cols, cur.fetchone(), strict=True))
    rows = []
    for i in range(3599):
        r = dict(row)
        r["run_id"] = f"p{i:015d}"
        r["created_at"] = f"2025-01-01T00:00:{i % 60:02d}.{i:06d}+00:00"
        rows.append(tuple(r[c] for c in cols))
    with store._write_txn() as conn:
        conn.executemany(
            f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            rows)
    assert store._conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 3600

    t0 = time.perf_counter()
    entries, summary = saved_history(limit=50)
    elapsed = time.perf_counter() - t0
    print(f"\nsaved_history(limit=50) over 3600 rows: {elapsed:.3f} s")
    assert entries == []
    assert summary["scanned"] == 3600 and summary["hidden_legacy"] == 3600
    assert elapsed < 1.0, f"saved_history took {elapsed:.3f} s for 3600 rows"


# ------------------------------------------------------------------ #
#  history_card_html                                                  #
# ------------------------------------------------------------------ #

_CARD_ENTRY = {
    "type": "backtest", "label": "sma_cross | bars.csv", "id": "abc123",
    "timestamp": "2026-12-01T00:00:00+00:00",
    "metrics": {"sharpe": 1.5, "cagr": 0.12, "max_drawdown": -0.1, "total_return": 0.2,
                "approved_count": 2, "selected_count": 1},
}

# The output of the pre-R3 implementation for _CARD_ENTRY, copied verbatim.
_CARD_EXPECTED = """
    <div class="history-card">
        <div class="h-top">
            <div>
                <span class="h-type backtest">backtest</span>
                <span class="h-label">sma_cross | bars.csv</span>
            </div>
            <span class="h-time">#abc123 &middot; 2026-12-01T00:00:00+00:00</span>
        </div>
        <div class="h-metrics"><span>Sharpe <span class="hm-val">1.50</span></span> \
<span>CAGR <span class="hm-val">+12.00%</span></span> \
<span>Max DD <span class="hm-val">-10.00%</span></span> \
<span>Return <span class="hm-val">+20.00%</span></span> \
<span>Approved <span class="hm-val">2</span></span> \
<span>Selected <span class="hm-val">1</span></span></div>
    </div>
    """


def test_history_card_without_status_is_byte_identical():
    from ui.components import history_card_html

    assert history_card_html(_CARD_ENTRY) == _CARD_EXPECTED
    assert history_card_html(_CARD_ENTRY, status=None) == _CARD_EXPECTED


def test_history_card_status_badge_is_escaped():
    from ui.components import history_card_html

    html = history_card_html(_CARD_ENTRY, status="Legacy (pre-R2)")
    assert "Legacy (pre-R2)" in html
    assert html != _CARD_EXPECTED
    evil = history_card_html(_CARD_ENTRY, status="<b>x</b>")
    assert "<b>x</b>" not in evil and "&lt;b&gt;x&lt;/b&gt;" in evil


# ------------------------------------------------------------------ #
#  UI (AppTest)                                                       #
# ------------------------------------------------------------------ #

def _history_page():
    import streamlit as st

    from ui.pages import history
    history.render(st.container(), {})


def _flatten(node, out):
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        for child in children.values():
            out.append(child)
            _flatten(child, out)
    return out


@pytest.fixture
def ui_store(store, svc, csv_path, monkeypatch):
    """2 legacy, 1 not reproducible, 1 reproducible (a validated backtest, newest)."""
    import ui.preferences as prefs
    from services import BacktestRequest, MonteCarloRequest
    monkeypatch.setattr(prefs, "load_preferences", lambda: {})
    monkeypatch.setattr(prefs, "save_preferences", lambda ctx: None)
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])

    _insert_pre_r2(store, "old0000000000000", "2020-01-01T00:00:00+00:00")
    legacy_id = store.save(_sample_response())
    svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                    n_paths=20, seed=None))
    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                        validate=True))
    return {"store": store, "legacy_id": legacy_id, "repro_id": out.experiment_id}


def _saved_runs_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_history_page, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    at.radio(key="hist_source").set_value("Saved Runs").run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _cards(at):
    return [m.value for m in at.markdown if 'class="history-card"' in m.value]


def test_ui_saved_runs_default_and_show_all(ui_store):
    at = _saved_runs_app()
    cards = _cards(at)
    assert len(cards) == 1
    assert ui_store["repro_id"] in cards[0] and "Reproducible" in cards[0]
    captions = [c.value for c in at.caption]
    assert ("3 runs hidden (2 legacy, 1 not reproducible) among the newest 4 saved runs."
            in captions), captions
    assert at.checkbox(key="hist_show_all").value is False

    at.checkbox(key="hist_show_all").check().run()
    assert not at.exception, [e.value for e in at.exception]
    cards = _cards(at)
    assert len(cards) == 4
    labels = ["Reproducible", "Saved, not reproducible", "Legacy (incomplete manifest)",
              "Legacy (pre-R2)"]
    for card, label in zip(cards, labels, strict=True):
        assert label in card
    assert not any(c.value.startswith("3 runs hidden") for c in at.caption)


def test_ui_empty_state(store, monkeypatch):
    import ui.preferences as prefs
    monkeypatch.setattr(prefs, "load_preferences", lambda: {})
    monkeypatch.setattr(prefs, "save_preferences", lambda ctx: None)
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    _insert_pre_r2(store, "old0000000000000")

    at = _saved_runs_app()
    assert _cards(at) == []
    assert any(EMPTY_TEXT in m.value for m in at.markdown)
    assert any(c.value.startswith("1 runs hidden (1 legacy, 0 not reproducible)")
               for c in at.caption)


def test_ui_legacy_detail_shows_exact_text(ui_store):
    at = _saved_runs_app()
    at.checkbox(key="hist_show_all").check().run()
    sel = at.selectbox(key="hist_saved_select")
    option = next(o for o in sel.options if o.startswith(ui_store["legacy_id"]))
    sel.set_value(option).run()
    assert not at.exception, [e.value for e in at.exception]
    assert LEGACY_TEXT in [w.value for w in at.warning]
    assert any("Legacy (incomplete manifest)" in m.value for m in at.markdown)


def test_ui_validated_backtest_detail_shows_c07(ui_store):
    from engine.notices import C07, NOTICE_TEXTS

    note = f"Note: {NOTICE_TEXTS[C07]}"
    at = _saved_runs_app()            # the only visible run is selected by default
    nodes = _flatten(at.main, [])
    types = [getattr(n, "type", None) for n in nodes]
    first_metric = types.index("metric")
    c07_idx = [i for i, n in enumerate(nodes)
               if getattr(n, "type", None) == "caption" and n.value == note]
    assert c07_idx and c07_idx[0] < first_metric, (c07_idx, first_metric)

    exp = next(e for e in at.expander if e.label == "Run Summary")
    exp_captions = [c.value for c in exp.caption]
    assert exp_captions and exp_captions[0] == note
    assert any("Reproducible" in m.value for m in at.markdown)


# ------------------------------------------------------------------ #
#  CLI `qp history`                                                   #
# ------------------------------------------------------------------ #

def _history(capsys, *argv):
    import main
    args = main.build_parser().parse_args(["history", *argv])
    code = 0
    try:
        args.func(args)
    except SystemExit as e:
        code = e.code
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def cli_store(store, svc, csv_path):
    from services import BacktestRequest, MonteCarloRequest

    _insert_pre_r2(store, "old0000000000000", "2020-01-01T00:00:00+00:00")
    legacy_id = store.save(_sample_response())
    nr = svc["mc"].run(MonteCarloRequest("sma_cross", csv_path, params=SMA_PARAMS,
                                         n_paths=20, seed=None))
    out = svc["bt"].run(BacktestRequest("sma_cross", csv_path, params=SMA_PARAMS))
    return {"legacy_id": legacy_id, "nr_id": nr.experiment_id, "repro_id": out.experiment_id}


def test_cli_history_default_shows_only_reproducible(cli_store, capsys):
    code, out, err = _history(capsys)
    assert code == 0
    assert cli_store["repro_id"] in out
    for rid in ("old0000000000000", cli_store["legacy_id"], cli_store["nr_id"]):
        assert rid not in out
    assert "3 hidden (2 legacy, 1 not reproducible); use --all to show" in err
    assert "Status" not in out


def test_cli_history_all_has_status_column(cli_store, capsys):
    code, out, err = _history(capsys, "--all")
    assert code == 0
    header = out.splitlines()[0]
    assert "Status" in header
    for rid in ("old0000000000000", cli_store["legacy_id"], cli_store["nr_id"],
                cli_store["repro_id"]):
        assert rid in out
    assert "Legacy (pre-R2)" in out and "Saved, not reproducible" in out
    assert "hidden" not in err


def test_cli_history_json_rows_have_status(cli_store, capsys):
    code, out, err = _history(capsys, "--json")
    assert code == 0
    rows = json.loads(out)
    assert [r["run_id"] for r in rows] == [cli_store["repro_id"]]
    assert rows[0]["status"] == "reproducible"
    assert rows[0]["status_label"] == "Reproducible"
    assert rows[0]["status_reasons"] == []
    assert "3 hidden (2 legacy, 1 not reproducible); use --all to show" in err

    code, out, _ = _history(capsys, "--json", "--all")
    rows = json.loads(out)
    assert len(rows) == 4
    by_id = {r["run_id"]: r for r in rows}
    assert by_id[cli_store["nr_id"]]["status"] == "not_reproducible"
    assert any("seed" in s for s in by_id[cli_store["nr_id"]]["status_reasons"])
    assert by_id["old0000000000000"]["status_label"] == "Legacy (pre-R2)"


def test_cli_history_filters_and_walkforward_type(cli_store, capsys, svc, csv_path):
    code, out, err = _history(capsys, "--type", "walkforward")
    assert code == 0
    assert "No runs found." in out

    code, out, err = _history(capsys, "--type", "montecarlo", "--json", "--all")
    assert [r["run_id"] for r in json.loads(out)] == [cli_store["nr_id"]]

    code, out, err = _history(capsys, "--strategy", "sma_cross", "--limit", "1", "--json")
    assert [r["run_id"] for r in json.loads(out)] == [cli_store["repro_id"]]


def test_cli_history_scan_limit_warning(store, capsys, monkeypatch):
    """The CLI scans at most 5,000 rows once (the UI cap), whatever --limit is;
    a fetch that returned the full cap warns that older runs may not have been
    scanned."""
    real_query = store.query
    seen = []

    def query(**kw):
        seen.append(kw["limit"])
        return real_query(**kw)

    rows = [(f"old{i:013d}", "backtest", f"2020-01-01T00:00:00.{i:06d}+00:00",
             "sma_cross", "x.csv", json.dumps({"experiment_id": "x"}))
            for i in range(5001)]
    with store._write_txn() as conn:
        conn.executemany(
            "INSERT INTO runs (run_id, run_type, created_at, strategy, data_path,"
            " manifest_json, has_equity, has_trades, status)"
            " VALUES (?, ?, ?, ?, ?, ?, 0, 0, 'completed')", rows)
    monkeypatch.setattr(store, "query", query)

    code, out, err = _history(capsys)
    assert seen == [5000]
    assert code == 0
    assert "No runs found." in out
    assert "5000 hidden (5000 legacy, 0 not reproducible); use --all to show" in err
    assert "Older runs may not have been scanned." in err
    assert "were not scanned" not in err

    code, out, err = _history(capsys, "--limit", "600")
    assert seen[-1] == 5000
    assert "5000 hidden (5000 legacy, 0 not reproducible); use --all to show" in err
    assert "Older runs may not have been scanned." in err


def test_cli_history_exact_cap_still_warns(store, capsys):
    """A store holding exactly 5,000 rows: the fetch returns the full cap, so
    the (hedged) warning is still shown."""
    rows = [(f"old{i:013d}", "backtest", f"2020-01-01T00:00:00.{i:06d}+00:00",
             "sma_cross", "x.csv", json.dumps({"experiment_id": "x"}))
            for i in range(5000)]
    with store._write_txn() as conn:
        conn.executemany(
            "INSERT INTO runs (run_id, run_type, created_at, strategy, data_path,"
            " manifest_json, has_equity, has_trades, status)"
            " VALUES (?, ?, ?, ?, ?, ?, 0, 0, 'completed')", rows)
    code, out, err = _history(capsys, "--limit", "600")
    assert "Older runs may not have been scanned." in err


def test_scan_cap_is_one_shared_constant():
    import inspect

    import main
    from storage.run_status import HISTORY_SCAN_LIMIT
    from ui.state import saved_history

    assert HISTORY_SCAN_LIMIT == 5000
    assert inspect.signature(saved_history).parameters["scan_limit"].default == 5000
    assert main.HISTORY_SCAN_LIMIT is HISTORY_SCAN_LIMIT


def test_ui_scan_limit_caption(store, monkeypatch):
    import ui.pages.history as history_page
    import ui.preferences as prefs
    from ui.state import saved_history

    monkeypatch.setattr(prefs, "load_preferences", lambda: {})
    monkeypatch.setattr(prefs, "save_preferences", lambda ctx: None)
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    monkeypatch.setattr(history_page, "saved_history",
                        lambda **kw: saved_history(**kw, scan_limit=2))
    for i in range(3):
        _insert_pre_r2(store, f"old000000000000{i}", f"2020-01-0{i + 1}T00:00:00+00:00")

    at = _saved_runs_app()
    assert ("2 runs hidden (2 legacy, 0 not reproducible) among the newest 2 saved runs."
            " Older runs may not have been scanned.") in [c.value for c in at.caption]


def test_cli_history_persistence_disabled(capsys, monkeypatch):
    import storage.integration as integration
    monkeypatch.setattr(integration, "_store", None)
    monkeypatch.setattr(integration, "_disabled", True)
    code, out, err = _history(capsys)
    assert code == 1
    assert "Persistence is disabled" in out


def _run_cli(*args):
    return subprocess.run([sys.executable, MAIN, *args], capture_output=True, text=True,
                          timeout=180, cwd=str(ROOT))


def test_cli_history_subprocess(tmp_path):
    """`python main.py history` in a subprocess on the session store: a fresh CLI
    backtest is listed as reproducible; --type walkforward is accepted."""
    csv = str(_write_csv(tmp_path / "sub_bars.csv"))
    r = _run_cli("run", "sma_cross", csv, "--param", "fast=5", "--param", "slow=20")
    assert r.returncode == 0, r.stderr[-2000:]
    r = _run_cli("history", "--json", "--limit", "5000")
    assert r.returncode == 0, r.stderr[-2000:]
    rows = [row for row in json.loads(r.stdout) if row.get("data_path") == csv]
    assert len(rows) == 1
    assert rows[0]["status"] == "reproducible"
    assert set(rows[0]) >= {"status", "status_label", "status_reasons"}
    r = _run_cli("history", "--type", "walkforward", "--all")
    assert r.returncode == 0, r.stderr[-2000:]
    assert os.path.exists(csv)
