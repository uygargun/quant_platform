"""Tests for the storage persistence layer.

Covers:
    - Schema creation and migration safety
    - Save / get / query / delete lifecycle
    - Parquet artifact storage (equity curves, trades)
    - Reload correctness (round-trip fidelity)
    - Config hashing for reproducibility
    - Tag management
    - Concurrent writes (WAL mode)
    - Integration with service response objects
    - Environment-variable disable switch
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import sqlite3
import threading
import time

import numpy as np
import pandas as pd
import pytest

from storage.store import _SCHEMA_VERSION, RunRecord, RunStore

# ================================================================== #
#  Fixtures                                                            #
# ================================================================== #

@pytest.fixture
def tmp_store(tmp_path):
    """Create a RunStore backed by a temp directory."""
    db = str(tmp_path / "test.db")
    art = str(tmp_path / "artifacts")
    store = RunStore(db_path=db, artifact_dir=art)
    yield store
    store.close()


@pytest.fixture
def sample_response():
    """Minimal BacktestResponse-like object for testing."""
    from engine.backtest import Result
    from services.responses import BacktestInternals, BacktestResponse

    n = 50
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    eq = pd.Series(np.cumsum(np.random.default_rng(42).normal(0.001, 0.02, n)) + 1,
                   index=idx) * 10_000
    trades = pd.DataFrame({
        "entry_time": [idx[5], idx[20]],
        "exit_time": [idx[15], idx[40]],
        "side": ["long", "short"],
        "avg_entry": [100.0, 105.0],
        "exit_price": [110.0, 95.0],
        "shares": [10.0, 10.0],
        "gross_pnl": [100.0, 100.0],
        "cost": [5.0, 5.0],
        "pnl": [95.0, 95.0],
    })
    metrics = {
        "sharpe": 1.5, "total_return": 0.15, "max_drawdown": -0.08,
        "cagr": 0.12, "sortino": 2.0, "volatility": 0.15,
        "win_rate": 0.6, "profit_factor": 1.8, "avg_trade": 47.5,
        "total_trades": 2,
    }
    result = Result(equity_curve=eq, trades=trades, metrics=metrics)

    return BacktestResponse(
        strategy="sma_cross",
        data_path="data/sample.csv",
        params={"fast": 10, "slow": 30},
        summary="--- Backtest Results ---\n  Sharpe  1.50",
        metrics=metrics,
        internals=BacktestInternals(result=result),
    )


# ================================================================== #
#  Schema tests                                                        #
# ================================================================== #

class TestSchema:
    def test_schema_creation(self, tmp_store):
        """Schema tables exist after initialization."""
        cur = tmp_store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
        tables = {row[0] for row in cur.fetchall()}
        assert "runs" in tables
        assert "_meta" in tables

    def test_schema_version(self, tmp_store):
        assert tmp_store.schema_version == _SCHEMA_VERSION

    def test_idempotent_init(self, tmp_path):
        """Opening the same DB twice doesn't corrupt schema."""
        db = str(tmp_path / "test.db")
        s1 = RunStore(db_path=db)
        s1.save(_make_dummy_response(), run_type="backtest")
        s1.close()

        s2 = RunStore(db_path=db)
        assert s2.schema_version == _SCHEMA_VERSION
        assert len(s2.list_recent()) == 1
        s2.close()

    def test_indexes_exist(self, tmp_store):
        cur = tmp_store._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )
        indexes = {row[0] for row in cur.fetchall()}
        assert "idx_runs_type" in indexes
        assert "idx_runs_strategy" in indexes
        assert "idx_runs_created" in indexes


# ================================================================== #
#  Save / Get lifecycle                                                #
# ================================================================== #

class TestSaveGet:
    def test_save_returns_run_id(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        assert isinstance(run_id, str)
        assert len(run_id) == 16

    def test_get_returns_record(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert isinstance(record, RunRecord)
        assert record.run_id == run_id
        assert record.run_type == "backtest"
        assert record.strategy == "sma_cross"

    def test_get_nonexistent_returns_none(self, tmp_store):
        assert tmp_store.get("nonexistent") is None

    def test_metrics_roundtrip(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert record.metrics["sharpe"] == 1.5
        assert record.metrics["total_return"] == 0.15
        assert record.metrics["total_trades"] == 2

    def test_params_roundtrip(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert record.params == {"fast": 10, "slow": 30}

    def test_config_hash_deterministic(self, tmp_store, sample_response):
        """Same response produces same config hash."""
        id1 = tmp_store.save(sample_response)
        id2 = tmp_store.save(sample_response)
        r1 = tmp_store.get(id1)
        r2 = tmp_store.get(id2)
        assert r1.config_hash == r2.config_hash
        assert r1.config_hash is not None

    def test_summary_persisted(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert "Backtest Results" in record.summary

    def test_created_at_is_iso(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        # Should be parseable as ISO 8601
        from datetime import datetime
        dt = datetime.fromisoformat(record.created_at)
        assert dt.year >= 2024


# ================================================================== #
#  Query                                                               #
# ================================================================== #

class TestQuery:
    def test_query_by_type(self, tmp_store, sample_response):
        tmp_store.save(sample_response)
        tmp_store.save(_make_dummy_response(), run_type="optimization")

        bt = tmp_store.query(run_type="backtest")
        assert len(bt) == 1
        assert bt[0].run_type == "backtest"

        opt = tmp_store.query(run_type="optimization")
        assert len(opt) == 1

    def test_query_by_strategy(self, tmp_store, sample_response):
        tmp_store.save(sample_response)
        results = tmp_store.query(strategy="sma_cross")
        assert len(results) == 1
        assert results[0].strategy == "sma_cross"

        results = tmp_store.query(strategy="rsi")
        assert len(results) == 0

    def test_query_limit(self, tmp_store):
        for _ in range(10):
            tmp_store.save(_make_dummy_response(), run_type="backtest")
        results = tmp_store.query(limit=3)
        assert len(results) == 3

    def test_query_order(self, tmp_store):
        ids = []
        for _ in range(3):
            ids.append(tmp_store.save(_make_dummy_response(), run_type="backtest"))
        desc = tmp_store.query(order="desc")
        asc = tmp_store.query(order="asc")
        assert desc[0].created_at >= desc[-1].created_at
        assert asc[0].created_at <= asc[-1].created_at

    def test_list_recent(self, tmp_store, sample_response):
        tmp_store.save(sample_response)
        recent = tmp_store.list_recent(5)
        assert len(recent) == 1


# ================================================================== #
#  Artifact storage (Parquet)                                          #
# ================================================================== #

class TestArtifacts:
    def test_equity_curve_roundtrip(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert record.has_equity

        eq = tmp_store.load_equity(run_id)
        assert isinstance(eq, pd.Series)
        assert len(eq) == 50

        # Values should match original (CSV roundtrip may lose freq metadata)
        orig = sample_response.internals.result.equity_curve
        np.testing.assert_array_almost_equal(eq.values, orig.values)

    def test_trades_roundtrip(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert record.has_trades

        trades = tmp_store.load_trades(run_id)
        assert isinstance(trades, pd.DataFrame)
        assert len(trades) == 2
        assert "pnl" in trades.columns

    def test_no_equity_when_disabled(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response, save_equity=False)
        record = tmp_store.get(run_id)
        assert not record.has_equity
        assert tmp_store.load_equity(run_id) is None

    def test_no_trades_when_disabled(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response, save_trades=False)
        record = tmp_store.get(run_id)
        assert not record.has_trades
        assert tmp_store.load_trades(run_id) is None

    def test_load_nonexistent_artifact(self, tmp_store):
        assert tmp_store.load_equity("nonexistent") is None
        assert tmp_store.load_trades("nonexistent") is None


# ================================================================== #
#  Delete                                                              #
# ================================================================== #

class TestDelete:
    def test_delete_removes_record(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        assert tmp_store.delete(run_id)
        assert tmp_store.get(run_id) is None

    def test_delete_removes_artifacts(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        # Verify artifacts exist first
        assert tmp_store.load_equity(run_id) is not None
        assert tmp_store.load_trades(run_id) is not None

        tmp_store.delete(run_id)
        assert tmp_store.load_equity(run_id) is None
        assert tmp_store.load_trades(run_id) is None

    def test_delete_nonexistent_returns_false(self, tmp_store):
        assert not tmp_store.delete("nonexistent")


# ================================================================== #
#  run_id validation (CodeQL path injection, storage/store.py)        #
# ================================================================== #

def _tamper_run_id(db: str, old: str, new: str) -> None:
    """Rewrite a stored run_id directly in SQLite (a tampered database)."""
    con = sqlite3.connect(db)
    try:
        con.execute("UPDATE runs SET run_id = ? WHERE run_id = ?", (new, old))
        con.commit()
    finally:
        con.close()


def _row_count(db: str, run_id) -> int:
    con = sqlite3.connect(db)
    try:
        return con.execute(
            "SELECT COUNT(*) FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
    finally:
        con.close()


# RunStore.save() creates run_id = uuid4().hex[:16]: exactly 16 lowercase hex.
_BAD_RUN_IDS = [
    "", "nonexistent", "0" * 15, "0" * 17,
    "ABCDEF0123456789",                           # uppercase
    "0123456789abcdeg",                           # non-hex letter
    "0123456789abcdef\n",                         # trailing newline
    "../evil", "..\\evil", "/0123456789abcdef",
    "0123456789abcde/", "0123456789abcde\\", "0123456789abcde\x00",
]
_NON_STRING_RUN_IDS = [None, 1234567890123456, b"0123456789abcdef",
                       ["0123456789abcdef"]]


class TestRunIdValidation:
    """A run_id reaches the artifact file paths
    ``<artifact_dir>/{run_id}_{name}{ext}``. Only the RunStore.save() format
    (16 lowercase hex characters) may do so: anything else would let a
    stored or supplied id name a file outside ``artifact_dir``."""

    def test_tampered_row_cannot_delete_outside_artifact(self, tmp_store, tmp_path):
        """artifact_dir = tmp/artifacts, so run_id "../evil" maps to
        tmp/artifacts/../evil_equity.csv = tmp/evil_equity.csv, outside the
        artifact directory. A database row with that id exists, so the row
        check alone does not stop the unlink: delete must refuse the id
        (False), leave the row in place and leave both outside files."""
        rid = tmp_store.save(_make_dummy_response())
        db = str(tmp_path / "test.db")
        _tamper_run_id(db, rid, "../evil")
        outside = [tmp_path / "evil_equity.csv", tmp_path / "evil_trades.csv"]
        for p in outside:
            p.write_text("sentinel")
        assert tmp_store.delete("../evil") is False
        assert all(p.read_text() == "sentinel" for p in outside)
        assert _row_count(db, "../evil") == 1

    def test_traversal_id_does_not_load_outside_artifact(self, tmp_store, tmp_path):
        """tmp/evil_equity.csv and tmp/evil_trades.csv are readable artifacts
        outside tmp/artifacts; "../evil" must not resolve to them."""
        pd.DataFrame({"equity": [1.0, 2.0, 3.0]}).to_csv(tmp_path / "evil_equity.csv")
        pd.DataFrame({"pnl": [1.0]}).to_csv(tmp_path / "evil_trades.csv")
        assert tmp_store._find_artifact("../evil", "equity") is None
        assert tmp_store._find_artifact("../evil", "trades") is None
        assert tmp_store.load_equity("../evil") is None
        assert tmp_store.load_trades("../evil") is None

    @pytest.mark.parametrize("bad", [
        "../evil",                                # outside artifact_dir
        "..\\evil",                               # literal name on POSIX
        "ABCDEF0123456789",                       # uppercase
        "0123456789abcde/",                       # a subdirectory
        "0123456789abcdef\n",                     # trailing newline
    ], ids=repr)
    def test_tampered_row_and_planted_file_are_left_alone(
        self, tmp_store, tmp_path, bad,
    ):
        """A row with *bad* exists and a readable artifact sits at the exact
        path the unvalidated code would use, os.path.join(artifact_dir,
        f"{bad}_equity.csv"). Unvalidated, delete() would remove both and
        load_equity() would read the file; validated, nothing is touched."""
        rid = tmp_store.save(_make_dummy_response())
        db = str(tmp_path / "test.db")
        _tamper_run_id(db, rid, bad)
        target = os.path.join(str(tmp_store._artifact_dir), f"{bad}_equity.csv")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        pd.DataFrame({"equity": [1.0, 2.0]}).to_csv(target)
        assert tmp_store.load_equity(bad) is None
        assert tmp_store.delete(bad) is False
        assert os.path.exists(target)
        assert _row_count(db, bad) == 1

    @pytest.mark.parametrize("bad", _BAD_RUN_IDS + _NON_STRING_RUN_IDS, ids=repr)
    def test_invalid_ids_are_rejected_without_side_effects(
        self, tmp_store, sample_response, bad,
    ):
        """Regression guard (most cases also held before validation): no
        row has *bad*, so nothing may change for the stored valid run."""
        rid = tmp_store.save(sample_response)
        assert tmp_store.delete(bad) is False
        assert tmp_store._find_artifact(bad, "equity") is None
        assert tmp_store._find_artifact(bad, "trades") is None
        assert tmp_store.load_equity(bad) is None
        assert tmp_store.load_trades(bad) is None
        # The valid run and its artifacts are untouched.
        assert tmp_store.get(rid) is not None
        assert tmp_store.load_equity(rid) is not None
        assert tmp_store.load_trades(rid) is not None

    @pytest.mark.parametrize("bad", ["../evil", "ABCDEF0123456789", "", None], ids=repr)
    def test_artifact_path_rejects_invalid_id(self, tmp_store, bad):
        """_artifact_path is only called by save() with its own generated id;
        any other id is a programming error, so it raises."""
        with pytest.raises(ValueError, match="invalid run_id"):
            tmp_store._artifact_path(bad, "equity")

    def test_entry_path_helper(self, tmp_path):
        """_entry_path (added with the delete() symlink fix) returns only a
        direct child of the resolved base, without resolving the entry: a
        symlink entry comes back as the link's own path."""
        from storage.store import _entry_path

        base = tmp_path / "artifacts"
        base.mkdir()
        real = os.path.realpath(str(base))
        (tmp_path / "artifacts_evil").mkdir()
        (base / "link_equity.csv").symlink_to(tmp_path / "elsewhere.csv")
        assert _entry_path(base, "x_equity.csv") == os.path.join(real, "x_equity.csv")
        assert _entry_path(base, "link_equity.csv") == os.path.join(real, "link_equity.csv")
        for bad in ("../artifacts_evil/x", "../x", "sub/x", "", ".", "..",
                    os.path.abspath(os.sep)):
            assert _entry_path(base, bad) is None, bad

    def test_contained_path_helper(self, tmp_path):
        """Unit test of the containment helper added by this fix (no pre-fix
        equivalent). Containment is by whole path component: a sibling
        directory whose name starts with the artifact directory's name is
        outside it."""
        from storage.store import _contained_path

        base = str(tmp_path / "artifacts")
        (tmp_path / "artifacts_evil").mkdir()
        real = os.path.realpath(base)
        assert _contained_path(base, "x_equity.csv") == os.path.join(real, "x_equity.csv")
        assert _contained_path(base + os.sep, "x_equity.csv") == os.path.join(real, "x_equity.csv")
        assert _contained_path(base, "b/../c") == os.path.join(real, "c")
        for escape in ("../artifacts_evil/x_equity.csv", "../x_equity.csv",
                       "a/../../x_equity.csv", ".", "", os.path.abspath(os.sep)):
            assert _contained_path(base, escape) is None, escape
        root = os.path.abspath(os.sep)                 # a filesystem root as base
        assert _contained_path(root, "x") == os.path.join(root, "x")
        for itself in ("", ".", ".."):                 # the root itself is not inside it
            assert _contained_path(root, itself) is None, itself

    def test_symlink_inside_artifact_dir_leading_out_is_refused(
        self, tmp_store, tmp_path, sample_response,
    ):
        """A stored run's artifact is a symlink to a file outside
        artifact_dir. The target is not loaded; delete() removes the link
        (the run's own directory entry) and leaves the outside file intact."""
        rid = tmp_store.save(sample_response)
        link = tmp_store._find_artifact(rid, "equity")
        outside = tmp_path / "outside_equity.csv"
        pd.DataFrame({"equity": [1.0]}).to_csv(outside)
        link.unlink()
        link.symlink_to(outside)
        assert tmp_store._find_artifact(rid, "equity") is None
        assert tmp_store.load_equity(rid) is None
        assert tmp_store.delete(rid) is True
        assert not os.path.lexists(link)
        assert outside.read_text().startswith(",equity")

    def test_delete_removes_symlink_not_another_runs_artifact(
        self, tmp_store, sample_response,
    ):
        """Run A's equity artifact is a symlink to run B's equity file (both
        inside artifact_dir). delete(A) must remove A's directory entry, the
        link, never the file it points to: B keeps its artifact."""
        a, b = tmp_store.save(sample_response), tmp_store.save(sample_response)
        link = tmp_store._find_artifact(a, "equity")
        target = tmp_store._find_artifact(b, "equity")
        link.unlink()
        link.symlink_to(target)
        assert tmp_store.delete(a) is True
        assert not os.path.lexists(link)
        assert target.is_file() and not target.is_symlink()
        assert tmp_store.load_equity(b) is not None
        assert tmp_store.get(b) is not None

    def test_artifact_dir_with_dotdot_after_symlink(self, tmp_path, sample_response):
        """Regression guard for valid ids: passes on the pre-fix code, and
        fails on a lexical (normpath-only) containment helper.

        artifact_dir = T/link/../artifacts with link -> T/real/deep: the
        kernel resolves it to T/real/artifacts, where save() writes. Load
        and delete must use that same directory (a lexical normpath would
        give T/artifacts and miss the files)."""
        (tmp_path / "real" / "deep").mkdir(parents=True)
        (tmp_path / "link").symlink_to(tmp_path / "real" / "deep")
        art = os.path.join(str(tmp_path / "link"), "..", "artifacts")
        store = RunStore(db_path=str(tmp_path / "t.db"), artifact_dir=art)
        try:
            rid = store.save(sample_response)
            written = list((tmp_path / "real" / "artifacts").glob(f"{rid}_*"))
            assert written, "save() writes under the kernel-resolved directory"
            assert store.load_equity(rid) is not None
            assert store.load_trades(rid) is not None
            assert store.delete(rid) is True
            assert not any(p.exists() for p in written)
        finally:
            store.close()

    def test_valid_id_round_trip_unchanged(self, tmp_store, sample_response):
        """The save/get/load/delete cycle and the manifest's artifact_paths
        strings are unchanged for ids created by save()."""
        import re

        rid = tmp_store.save(sample_response)
        assert re.fullmatch(r"[0-9a-f]{16}", rid)
        rec = tmp_store.get(rid)
        eq_path = tmp_store._find_artifact(rid, "equity")
        assert eq_path is not None and eq_path.parent == tmp_store._artifact_dir.resolve()
        assert rec.manifest["artifact_paths"]["equity"] == str(
            tmp_store._artifact_dir / eq_path.name)
        assert tmp_store._artifact_path(rid, "equity") == tmp_store._artifact_dir / eq_path.name
        assert tmp_store.load_equity(rid) is not None
        assert tmp_store.delete(rid) is True
        assert tmp_store.get(rid) is None
        assert tmp_store._find_artifact(rid, "equity") is None
        assert tmp_store._find_artifact(rid, "trades") is None


# ================================================================== #
#  Tags                                                                #
# ================================================================== #

class TestTags:
    def test_save_with_tags(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response, tags=["prod", "btc"])
        record = tmp_store.get(run_id)
        assert "prod" in record.tags
        assert "btc" in record.tags

    def test_add_tags(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response, tags=["v1"])
        tmp_store.add_tags(run_id, ["v2", "final"])
        record = tmp_store.get(run_id)
        assert set(record.tags) == {"v1", "v2", "final"}

    def test_add_tags_nonexistent_raises(self, tmp_store):
        with pytest.raises(ValueError, match="not found"):
            tmp_store.add_tags("nonexistent", ["tag"])

    def test_query_by_tags(self, tmp_store, sample_response):
        tmp_store.save(sample_response, tags=["prod", "btc"])
        tmp_store.save(_make_dummy_response(), run_type="backtest",
                       tags=["dev"])

        results = tmp_store.query(tags=["prod"])
        assert len(results) == 1
        assert "prod" in results[0].tags

    def test_no_tags(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        record = tmp_store.get(run_id)
        assert record.tags == []


# ================================================================== #
#  Concurrent writes                                                   #
# ================================================================== #

class TestConcurrency:
    def test_concurrent_writes(self, tmp_path):
        """Multiple threads can write simultaneously (WAL mode)."""
        db = str(tmp_path / "concurrent.db")
        n_threads = 4
        n_writes = 10
        errors = []

        def writer(thread_id):
            try:
                store = RunStore(db_path=db)
                for i in range(n_writes):
                    store.save(
                        _make_dummy_response(),
                        run_type="backtest",
                        tags=[f"thread_{thread_id}"],
                    )
                store.close()
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(i,))
                   for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Concurrent write errors: {errors}"

        store = RunStore(db_path=db)
        total = len(store.query(limit=999))
        assert total == n_threads * n_writes
        store.close()


# ================================================================== #
#  Cross-process writers (G-05)                                        #
# ================================================================== #

_SQLITE_CONNECT = sqlite3.connect   # unpatched, for the interfering writer


def _interleave_once(conn, trigger, db, sql, args=()):
    """Run ``sql`` from a second connection when ``conn`` starts ``trigger``.

    This stands in for another process writing at that moment. The second
    connection waits at most 0.2 s; if the store holds the write lock it is
    "blocked" and runs later via ``state["pending"]``.
    """
    state = {"fired": False, "outcome": None, "rowcount": None,
             "pending": None, "error": None}

    def other():
        c = _SQLITE_CONNECT(db, timeout=0.2)
        try:
            cur = c.execute(sql, args)
            c.commit()
            return cur.rowcount
        finally:
            c.close()

    # sqlite3 swallows exceptions raised in a trace callback, so record
    # them in state["error"] for the test to assert on.
    def trace(stmt):
        if state["fired"] or not stmt.lstrip().upper().startswith(trigger):
            return
        state["fired"] = True
        try:
            state["rowcount"] = other()
            state["outcome"] = "ran"
        except sqlite3.OperationalError as e:
            if "locked" in str(e):
                state["outcome"] = "blocked"
                state["pending"] = other
            else:
                state["error"] = e
        except Exception as e:
            state["error"] = e

    conn.set_trace_callback(trace)
    return state


def _mp_worker(db, wid, n, barrier, q):
    """Process body: open a fresh shared DB, save n runs, then tag run #1.

    On any error the barrier is aborted, so the other workers stop instead
    of waiting forever and the test fails promptly.
    """
    errors = []
    try:
        barrier.wait(timeout=60)
        store = RunStore(db_path=db)
        for _ in range(n):
            store.save(_make_dummy_response(), run_type="backtest",
                       save_equity=False, save_trades=False)
        barrier.wait(timeout=60)
        first = store.query(order="asc", limit=1)[0].run_id
        for j in range(n):
            store.add_tags(first, [f"w{wid}_{j}"])
        store.close()
    except Exception as e:
        barrier.abort()
        errors.append(f"{type(e).__name__}: {e}")
    q.put(errors)


class TestCrossProcess:
    """G-05. RunStore is shared by the Streamlit UI, the API and CLI runs,
    which are separate processes. ``_WRITE_LOCK`` is process-local, so
    cross-process safety rests on SQLite locking alone. Definition: N
    writers that each add k runs and k distinct tags to one run must leave
    exactly N*k runs (plus none lost) and N*k tags, with no writer raising.
    """

    def test_open_waits_for_a_writer_on_a_new_db(self, tmp_path):
        """A first-time open must wait for another connection's write lock.

        Hand derivation: connection A creates the file in the default
        rollback-journal mode and holds ``BEGIN IMMEDIATE`` for 0.3 s.
        Switching to WAL needs that lock. The store's 30 s busy timeout
        should make the open wait about 0.3 s and then succeed, leaving
        journal_mode = wal. Before G-05, SQLite did not apply the busy
        handler to ``PRAGMA journal_mode=WAL``, so the open raised
        "database is locked" after 0 s. That is the fresh-DB race between
        two processes.
        """
        db = str(tmp_path / "fresh.db")
        a = sqlite3.connect(db, isolation_level=None, check_same_thread=False)
        a.execute("CREATE TABLE warmup (x)")
        a.execute("BEGIN IMMEDIATE")
        threading.Timer(0.3, lambda: a.execute("COMMIT")).start()
        t0 = time.monotonic()
        store = RunStore(db_path=db)
        waited = time.monotonic() - t0
        a.close()
        mode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        store.close()
        assert mode == "wal"
        assert waited >= 0.25

    def test_add_tags_keeps_a_concurrent_tag(self, tmp_store, tmp_path):
        """add_tags must not overwrite a tag another process wrote meanwhile.

        Start: tags = "a". The store adds "b" while another writer appends
        "other" right when the store issues its UPDATE. Either order of
        two serialised read-modify-writes gives {a, b, other}. Before
        G-05 the store read "a" outside any transaction, the other writer
        committed "a,other", and the store then wrote "a,b": a lost update.
        """
        run_id = tmp_store.save(_make_dummy_response(), tags=["a"])
        db = str(tmp_path / "test.db")
        state = _interleave_once(
            tmp_store._conn, "UPDATE RUNS SET TAGS", db,
            "UPDATE runs SET tags = tags || ',other' WHERE run_id = ?",
            (run_id,),
        )
        tmp_store.add_tags(run_id, ["b"])
        assert state["fired"] and state["error"] is None
        if state["pending"]:
            state["pending"]()
        assert sorted(tmp_store.get(run_id).tags) == ["a", "b", "other"]

    def test_delete_reports_only_its_own_deletion(self, tmp_store, tmp_path):
        """delete() returns True only if this call removed the row.

        Another writer deletes the same run as the store issues its DELETE.
        Exactly one of the two may report a deletion: (store True) +
        (other rowcount) == 1. Before G-05 the store checked existence
        outside the transaction, so both reported a deletion (1 + 1).
        """
        run_id = tmp_store.save(_make_dummy_response())
        db = str(tmp_path / "test.db")
        state = _interleave_once(
            tmp_store._conn, "DELETE FROM RUNS", db,
            "DELETE FROM runs WHERE run_id = ?", (run_id,),
        )
        deleted = tmp_store.delete(run_id)
        assert state["fired"] and state["error"] is None
        if state["pending"]:
            state["rowcount"] = state["pending"]()
        assert int(deleted) + state["rowcount"] == 1
        assert tmp_store.get(run_id) is None

    def test_migration_tolerates_a_concurrent_column_add(
        self, tmp_path, monkeypatch,
    ):
        """Two processes upgrading a pre-``status`` DB must both succeed.

        The store checks ``PRAGMA table_info`` and then ALTERs. If another
        process adds ``status`` in between, an unprotected ALTER fails
        with "duplicate column name". The check and the ALTER must happen
        in one write transaction.

        ``sqlite3.connect`` is patched process-wide for the open only; this
        test runs no other threads.
        """
        import storage.store as store_mod

        db = str(tmp_path / "legacy.db")
        c = sqlite3.connect(db)
        c.execute(
            "CREATE TABLE runs (run_id TEXT PRIMARY KEY, run_type TEXT NOT NULL,"
            " created_at TEXT NOT NULL, strategy TEXT, data_path TEXT,"
            " config_json TEXT, config_hash TEXT, params_json TEXT,"
            " metrics_json TEXT, summary TEXT, extra_json TEXT,"
            " has_equity INTEGER NOT NULL DEFAULT 0,"
            " has_trades INTEGER NOT NULL DEFAULT 0, tags TEXT)"
        )
        c.execute("PRAGMA journal_mode=WAL")
        c.commit()
        c.close()

        states = []

        def connect(*a, **kw):
            conn = _SQLITE_CONNECT(*a, **kw)
            states.append(_interleave_once(
                conn, "ALTER TABLE RUNS ADD COLUMN STATUS", db,
                "ALTER TABLE runs ADD COLUMN status TEXT NOT NULL "
                "DEFAULT 'completed'",
            ))
            return conn

        monkeypatch.setattr(store_mod.sqlite3, "connect", connect)
        store = RunStore(db_path=db)
        monkeypatch.undo()
        assert states and states[0]["fired"] and states[0]["error"] is None
        cols = {r[1] for r in store._conn.execute("PRAGMA table_info(runs)")}
        assert {"status", "manifest_json"} <= cols
        store.close()
        RunStore(db_path=db).close()

    def test_processes_lose_no_runs_or_tags(self, tmp_path):
        """6 spawned processes share one new DB: each opens it at the same
        moment, saves 10 runs, then adds 10 distinct tags to the first run.
        Expected: no errors, 60 runs, 60 tags. Before G-05 (measured
        2026-12-22, 8 processes, 25 saves then 20 tags each): "database
        is locked" on open in 3/3 trials, and 140 of 160 tags lost in 3/3
        trials.
        """
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        db = str(tmp_path / "shared.db")
        n_proc, n = 6, 10
        barrier = ctx.Barrier(n_proc)
        q = ctx.Queue()
        procs = [ctx.Process(target=_mp_worker, args=(db, w, n, barrier, q),
                             daemon=True)
                 for w in range(n_proc)]
        errors = []
        try:
            for p in procs:
                p.start()
            for _ in procs:
                errors += q.get(timeout=90)
        finally:
            for p in procs:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
                    p.join()
        assert errors == []
        store = RunStore(db_path=db)
        runs = store.query(order="asc", limit=999)
        assert len(runs) == n_proc * n
        assert len(runs[0].tags) == n_proc * n
        store.close()


# ================================================================== #
#  Run type detection                                                  #
# ================================================================== #

class TestRunTypeDetection:
    def test_backtest_response_detected(self, tmp_store, sample_response):
        run_id = tmp_store.save(sample_response)
        assert tmp_store.get(run_id).run_type == "backtest"

    def test_manual_override(self, tmp_store):
        run_id = tmp_store.save(
            _make_dummy_response(), run_type="custom_type",
        )
        assert tmp_store.get(run_id).run_type == "custom_type"


# ================================================================== #
#  Integration with auto_persist                                       #
# ================================================================== #

class TestIntegration:
    def test_auto_persist_disabled_by_env(self, monkeypatch, tmp_path):
        """BACKTEST_NO_PERSIST=1 disables persistence."""
        monkeypatch.setenv("BACKTEST_NO_PERSIST", "1")

        from storage import integration
        integration.reset_store()  # clear cached store
        result = integration.auto_persist(_make_dummy_response())
        assert result is None

        # Clean up
        monkeypatch.delenv("BACKTEST_NO_PERSIST")
        integration.reset_store()

    def test_auto_persist_with_store(self, monkeypatch, tmp_path):
        """auto_persist saves to a custom store."""
        monkeypatch.delenv("BACKTEST_NO_PERSIST", raising=False)

        from storage import integration
        db = str(tmp_path / "auto.db")
        store = RunStore(db_path=db)
        integration.reset_store(store)

        run_id = integration.auto_persist(_make_dummy_response())
        assert run_id is not None

        record = store.get(run_id)
        assert record is not None

        integration.reset_store()
        store.close()

    def test_auto_persist_swallows_errors(self, tmp_path):
        """auto_persist never raises, even on error."""
        from storage import integration
        # Set store to something that will fail
        integration.reset_store("not_a_store")

        result = integration.auto_persist(_make_dummy_response())
        assert result is None

        integration.reset_store()


# ================================================================== #
#  Context manager                                                     #
# ================================================================== #

class TestContextManager:
    def test_context_manager(self, tmp_path):
        db = str(tmp_path / "ctx.db")
        with RunStore(db_path=db) as store:
            run_id = store.save(_make_dummy_response(), run_type="backtest")
            assert store.get(run_id) is not None


# ================================================================== #
#  Service response integration                                        #
# ================================================================== #

class TestServiceResponses:
    def test_optimization_response(self, tmp_store):
        """OptimizationResponse saves with correct extra fields."""
        from services.responses import (
            OptimizationInternals,
            OptimizationResponse,
        )
        resp = OptimizationResponse(
            strategy="sma_cross",
            data_path="data/sample.csv",
            target="sharpe",
            minimize=False,
            total_combinations=100,
            best_params={"fast": 10, "slow": 30},
            best_metric=1.8,
            best_result_summary="Best run summary",
            deflated_sharpe=1.2,
            internals=OptimizationInternals(),
        )
        run_id = tmp_store.save(resp)
        record = tmp_store.get(run_id)
        assert record.run_type == "optimization"
        assert record.extra["best_metric"] == 1.8
        assert record.extra["deflated_sharpe"] == 1.2

    def test_montecarlo_response(self, tmp_store):
        """MonteCarloResponse saves stats in extra."""
        from services.responses import (
            MonteCarloInternals,
            MonteCarloResponse,
            MonteCarloStats,
        )
        stats = MonteCarloStats(
            median_final_return=0.15,
            mean_final_return=0.12,
            p5_final_return=-0.05,
            p95_final_return=0.35,
            median_max_drawdown=-0.10,
            worst_max_drawdown=-0.25,
            prob_ruin=0.02,
        )
        resp = MonteCarloResponse(
            strategy="rsi",
            data_path="data/sample.csv",
            params={"period": 14},
            n_paths=1000,
            method="block",
            backtest_summary="BT summary",
            montecarlo_summary="MC summary",
            stats=stats,
            internals=MonteCarloInternals(),
        )
        run_id = tmp_store.save(resp)
        record = tmp_store.get(run_id)
        assert record.run_type == "montecarlo"
        assert record.extra["stats"]["median_final_return"] == 0.15
        assert record.extra["stats"]["prob_ruin"] == 0.02

    def test_research_response(self, tmp_store):
        """ResearchResponse saves selected strategies in extra."""
        from services.responses import (
            ResearchInternals,
            ResearchResponse,
            SelectedStrategyDetail,
        )
        selected = [
            SelectedStrategyDetail(
                trial_id=1,
                indicator_names=["rsi", "macd"],
                best_params={"a": 1},
                sharpe=1.2,
                deflated_sharpe=0.9,
                robustness=75.0,
                decision="APPROVED",
                is_holdout=True,
            ),
        ]
        resp = ResearchResponse(
            data_path="data/sample.csv",
            trials=100,
            top_k=5,
            holdout_pct=30.0,
            summary="Research summary",
            total_trials=100,
            approved_count=10,
            selected_count=1,
            failed_count=5,
            selected=selected,
            internals=ResearchInternals(),
        )
        run_id = tmp_store.save(resp)
        record = tmp_store.get(run_id)
        assert record.run_type == "research"
        assert record.extra["selected_count"] == 1
        assert record.extra["failed_count"] == 5
        assert len(record.extra["selected"]) == 1
        assert record.extra["selected"][0]["trial_id"] == 1


# ================================================================== #
#  Helpers                                                             #
# ================================================================== #

class _DummyResponse:
    """Minimal response-like object for tests that don't need service imports."""

    def __init__(self):
        self.strategy = "test_strategy"
        self.data_path = "data/test.csv"
        self.params = {"a": 1}
        self.metrics = {"sharpe": 1.0, "total_return": 0.1}
        self.summary = "Test summary"
        self.internals = None

    def to_dict(self):
        return {
            "strategy": self.strategy,
            "data_path": self.data_path,
            "params": self.params,
            "metrics": self.metrics,
            "summary": self.summary,
        }


def _make_dummy_response():
    return _DummyResponse()
