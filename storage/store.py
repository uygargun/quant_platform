"""RunStore — SQLite-backed experiment persistence with Parquet artifacts.

Schema:
    runs         — one row per experiment (backtest, optimization, etc.)
    artifacts/   — Parquet files keyed by run_id (equity curves, trades)

Thread and process safety:
    Each RunStore instance holds one connection per thread.  SQLite WAL mode
    allows concurrent readers alongside a single writer.  ``_WRITE_LOCK``
    only serialises writers inside one process, so every write that depends
    on a read (schema migration, tags, delete) runs in one
    ``BEGIN IMMEDIATE`` transaction, which other processes wait on through
    the busy timeout (G-05).

    Consequences:
    - The database must support WAL: ``":memory:"`` and filesystems
      without shared memory (some network mounts) raise on open.
    - ``delete`` returns False when the run is missing, including when
      another writer deleted it first.
    - Do not keep an unfinished cursor on ``store._conn``: its open read
      snapshot makes the next write fail at once with "database is locked"
      (SQLite does not retry a stale snapshot).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 1

_CREATE_TABLE = """\
CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT    PRIMARY KEY,
    run_type     TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    strategy     TEXT,
    data_path    TEXT,
    config_json  TEXT,
    config_hash  TEXT,
    params_json  TEXT,
    metrics_json TEXT,
    summary      TEXT,
    extra_json   TEXT,
    has_equity   INTEGER NOT NULL DEFAULT 0,
    has_trades   INTEGER NOT NULL DEFAULT 0,
    tags         TEXT,
    status       TEXT NOT NULL DEFAULT 'completed',
    manifest_json TEXT
);
"""

_CREATE_INDEX_TYPE = (
    "CREATE INDEX IF NOT EXISTS idx_runs_type ON runs (run_type);"
)
_CREATE_INDEX_STRATEGY = (
    "CREATE INDEX IF NOT EXISTS idx_runs_strategy ON runs (strategy);"
)
_CREATE_INDEX_CREATED = (
    "CREATE INDEX IF NOT EXISTS idx_runs_created ON runs (created_at);"
)
_CREATE_META = """\
CREATE TABLE IF NOT EXISTS _meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

_REPO_ROOT = Path(__file__).resolve().parents[1]

_WRITE_LOCK = threading.RLock()
_BUSY_TIMEOUT_S = 30.0


def _enable_wal(conn: sqlite3.Connection, timeout: float) -> None:
    """Switch *conn*'s database to WAL, waiting up to *timeout* seconds.

    SQLite does not apply the busy handler to ``PRAGMA journal_mode``: on a
    new file another connection's write lock makes it fail at once with
    "database is locked" (G-05), so retry it here.  Raises if the database
    is still locked at the deadline or WAL cannot be enabled.
    """
    deadline = time.monotonic() + timeout
    delay = 0.005
    while True:
        try:
            mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            break
        except sqlite3.OperationalError as e:
            if "locked" not in str(e) or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.1)
    if str(mode).lower() != "wal":
        raise sqlite3.OperationalError(
            f"RunStore needs WAL journal mode; SQLite kept {mode!r}"
        )


# ================================================================== #
#  RunRecord — read-side dataclass                                     #
# ================================================================== #

@dataclass
class RunRecord:
    """In-memory representation of a persisted run."""

    run_id: str
    run_type: str
    created_at: str
    strategy: str | None
    data_path: str | None
    config: dict | None
    config_hash: str | None
    params: dict | None
    metrics: dict | None
    summary: str | None
    extra: dict | None
    has_equity: bool
    has_trades: bool
    tags: list[str] = field(default_factory=list)
    status: str = "completed"
    manifest: dict | None = None


def default_db_path() -> Path:
    """Default RunStore database: ``$BACKTEST_RUNS_DB`` if set, otherwise
    ``storage/runs.db`` relative to the project root."""
    env = os.environ.get("BACKTEST_RUNS_DB", "").strip()
    if env:
        return Path(env)
    return Path(os.path.dirname(os.path.dirname(__file__))) / "storage" / "runs.db"


# ================================================================== #
#  RunStore                                                            #
# ================================================================== #

class RunStore:
    """Persistent experiment store backed by SQLite + Parquet files.

    Parameters
    ----------
    db_path : str or Path
        Path to the SQLite database file.  Created if absent.
        Default: ``$BACKTEST_RUNS_DB`` if set, otherwise ``storage/runs.db``
        relative to the project root.
    artifact_dir : str or Path or None
        Directory for Parquet artifacts.  Default: sibling ``artifacts/``
        directory next to *db_path*.
    """

    def __init__(
        self,
        db_path: str | None = None,
        artifact_dir: str | None = None,
    ):
        if db_path is None:
            db_path = default_db_path()
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)

        if artifact_dir is None:
            self._artifact_dir = self._db_path.parent / "artifacts"
        else:
            self._artifact_dir = Path(artifact_dir)
        self._artifact_dir.mkdir(parents=True, exist_ok=True)

        self._local = threading.local()
        # Initialise schema on the calling thread's connection
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        """Return a per-thread SQLite connection (created lazily)."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self._db_path),
                check_same_thread=True,
                timeout=_BUSY_TIMEOUT_S,
            )
            try:
                _enable_wal(conn, _BUSY_TIMEOUT_S)
                conn.execute(f"PRAGMA busy_timeout={int(_BUSY_TIMEOUT_S * 1000)}")
                conn.execute("PRAGMA foreign_keys=ON")
            except BaseException:
                conn.close()
                raise
            self._local.conn = conn
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        """Backward-compatible property — routes to thread-local connection."""
        return self._get_conn()

    @contextmanager
    def _write_txn(self) -> Iterator[sqlite3.Connection]:
        """One ``BEGIN IMMEDIATE`` transaction: commit on success, else roll back.

        IMMEDIATE takes the database write lock before any read, so a
        read-then-write inside it cannot interleave with another process's
        write (G-05).
        """
        with _WRITE_LOCK:
            conn = self._conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.commit()
            except BaseException:
                # Also after a failed commit, so the connection never stays
                # inside a transaction.
                conn.rollback()
                raise

    # ------------------------------------------------------------------ #
    #  Schema                                                              #
    # ------------------------------------------------------------------ #

    def _init_schema(self) -> None:
        """Create tables and apply migrations if needed."""
        # One transaction, so the column check and its ALTER cannot race
        # another process doing the same migration.
        with self._write_txn() as conn:
            for stmt in (_CREATE_TABLE, _CREATE_META, _CREATE_INDEX_TYPE,
                         _CREATE_INDEX_STRATEGY, _CREATE_INDEX_CREATED):
                conn.execute(stmt)
            self._ensure_column("runs", "status", "TEXT NOT NULL DEFAULT 'completed'")
            self._ensure_column("runs", "manifest_json", "TEXT")

            # Track schema version
            conn.execute(
                "INSERT OR IGNORE INTO _meta (key, value) VALUES (?, ?)",
                ("schema_version", str(_SCHEMA_VERSION)),
            )

    def _ensure_column(self, table: str, column: str, ddl: str) -> None:
        cols = {row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")}
        if column not in cols:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")

    @property
    def schema_version(self) -> int:
        cur = self._conn.execute(
            "SELECT value FROM _meta WHERE key = 'schema_version'"
        )
        row = cur.fetchone()
        return int(row[0]) if row else 0

    # ------------------------------------------------------------------ #
    #  Save                                                                #
    # ------------------------------------------------------------------ #

    def save(
        self,
        response,
        *,
        run_type: str | None = None,
        tags: list[str] | None = None,
        save_equity: bool = True,
        save_trades: bool = True,
        request=None,
        config=None,
        overrides_used: bool = False,
        data_identity_pre: dict | None = None,
    ) -> str:
        """Persist a service response and return the run_id.

        Accepts any of the typed response objects from the services layer
        (BacktestResponse, OptimizationResponse, etc.).

        Parameters
        ----------
        response : service response object
            Must support ``.to_dict()`` and optionally have an ``internals``
            attribute with engine Result objects.
        run_type : str, optional
            Override auto-detected run type.
        tags : list of str, optional
            User-defined tags for this run.
        save_equity : bool
            Whether to persist the equity curve as Parquet.
        save_trades : bool
            Whether to persist the trade log as Parquet.
        request, config : optional
            The service request and the effective BacktestConfig. Given
            both, the run gets a reproducible manifest (A-22): the canonical
            request and config are stored and ``config_hash`` is the first
            16 hex of their SHA-256. Without them the legacy stub hash is
            kept and the run is marked not rebuildable.
        overrides_used : bool
            A request-scoped strategy override was used (not rebuildable).
        data_identity_pre : dict, optional
            ``storage.manifest.capture_data_identity(request)`` taken before
            the data was loaded. A plain file is hashed again here; without a
            pre-run hash, or if the two differ, the run is not rebuildable.
        """
        from storage import manifest as mf

        run_id = uuid.uuid4().hex[:16]
        created_at = datetime.now(UTC).isoformat()

        # Auto-detect run type from response class name
        if run_type is None:
            run_type = _detect_run_type(response)

        # Extract fields from the response
        data = response.to_dict() if hasattr(response, "to_dict") else dict(response)

        strategy = data.get("strategy")
        data_path = data.get("data_path")
        params = data.get("params") or data.get("best_params")
        metrics = data.get("metrics")
        summary = data.get("summary")

        internals = getattr(response, "internals", None)
        code_state = mf.capture_code_state(str(_REPO_ROOT))

        # Build config snapshot from response fields
        config_stub = _extract_config(data)
        manifest_extra: dict = {"manifest_version": mf.MANIFEST_VERSION}
        if request is not None and config is not None:
            run_cfg = mf.build_run_config(run_type, strategy, request, config,
                                          overrides_used)
            config_snapshot = {
                **(config_stub or {}),
                "manifest_version": run_cfg["manifest_version"],
                "request": run_cfg["request"],
                "effective_config": run_cfg["effective_config"],
            }
            config_json = json.dumps(config_snapshot, default=str)
            config_hash = run_cfg["config_sha256"][:16]
            data_identity = mf.combine_data_identity(
                data_identity_pre,
                mf.capture_data_identity(request, data.get("dataset_lineage")),
            )
            manifest_extra.update(
                config_sha256=run_cfg["config_sha256"],
                config_hash_basis="canonical_v1",
                data_identity=data_identity,
                code_state=code_state,
                reproducibility=mf.reproducibility(
                    run_type, request, run_cfg, data_identity, overrides_used),
            )
        else:
            # Legacy stub: hash algorithm unchanged (existing rows stay comparable).
            config_json = json.dumps(config_stub, default=str) if config_stub else None
            config_hash = (
                hashlib.sha256(config_json.encode()).hexdigest()[:16]
                if config_json else None
            )
            manifest_extra.update(
                config_hash_basis="legacy_stub",
                data_identity=mf.capture_data_identity(data_path or ""),
                code_state=code_state,
                reproducibility={"rebuildable": False, "deterministic": None,
                                 "reasons": ["no request/config supplied"]},
            )

        # Type-specific extra fields
        extra = _extract_extra(data, run_type, internals) or {}
        extra["environment"] = _capture_environment(code_state)
        artifact_paths: dict[str, str] = {}

        # Try to save artifacts from internals
        has_equity = False
        has_trades = False

        if save_equity:
            eq = _extract_equity(internals, run_type)
            if eq is not None:
                path = self._save_artifact(eq.to_frame(name="equity"), run_id, "equity")
                artifact_paths["equity"] = str(path)
                has_equity = True

        if save_trades:
            trades_df = _extract_trades(internals, run_type)
            if trades_df is not None and len(trades_df) > 0:
                path = self._save_artifact(trades_df, run_id, "trades")
                artifact_paths["trades"] = str(path)
                has_trades = True

        manifest = _build_manifest(
            run_id=run_id,
            run_type=run_type,
            data=data,
            config=config_stub or {},
            environment=extra["environment"],
            artifact_paths=artifact_paths,
        )
        manifest.update(manifest_extra)
        extra["experiment_manifest"] = manifest

        # Insert row. SQLite still has one writer at a time even in WAL mode;
        # _write_txn serialises same-process writers and waits on others.
        with self._write_txn() as conn:
            conn.execute(
                    """INSERT INTO runs (
                        run_id, run_type, created_at, strategy, data_path,
                        config_json, config_hash, params_json, metrics_json,
                        summary, extra_json, has_equity, has_trades, tags, status,
                        manifest_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        run_id,
                        run_type,
                        created_at,
                        strategy,
                        data_path,
                        config_json,
                        config_hash,
                        _json_dumps(params),
                        _json_dumps(metrics),
                        summary,
                        _json_dumps(extra),
                        int(has_equity),
                        int(has_trades),
                        ",".join(tags) if tags else None,
                        manifest["status"],
                        _json_dumps(manifest),
                    ),
                )

        logger.info("Saved run %s (type=%s, strategy=%s)", run_id, run_type, strategy)
        return run_id

    # ------------------------------------------------------------------ #
    #  Get / Query                                                         #
    # ------------------------------------------------------------------ #

    def get(self, run_id: str) -> RunRecord | None:
        """Retrieve a single run by ID."""
        cur = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row, cur.description)

    def query(
        self,
        *,
        run_type: str | None = None,
        strategy: str | None = None,
        data_path: str | None = None,
        tags: list[str] | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: int = 50,
        order: str = "desc",
    ) -> list[RunRecord]:
        """Query runs with optional filters.

        Parameters
        ----------
        run_type : str, optional
            Filter by run type (backtest, optimization, etc.).
        strategy : str, optional
            Filter by strategy name.
        data_path : str, optional
            Filter by data file path.
        tags : list of str, optional
            Require all listed tags to be present.
        since / until : str, optional
            ISO 8601 date bounds on created_at.
        limit : int
            Max results (default 50).
        order : str
            "desc" (newest first) or "asc".
        """
        clauses: list[str] = []
        params: list[Any] = []

        if run_type:
            clauses.append("run_type = ?")
            params.append(run_type)
        if strategy:
            clauses.append("strategy = ?")
            params.append(strategy)
        if data_path:
            clauses.append("data_path = ?")
            params.append(data_path)
        if since:
            clauses.append("created_at >= ?")
            params.append(since)
        if until:
            clauses.append("created_at <= ?")
            params.append(until)
        if tags:
            for tag in tags:
                clauses.append("',' || tags || ',' LIKE ?")
                params.append(f"%,{tag},%")

        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        direction = "DESC" if order == "desc" else "ASC"
        sql = (
            f"SELECT * FROM runs{where} "
            f"ORDER BY created_at {direction} LIMIT ?"
        )
        params.append(limit)

        cur = self._conn.execute(sql, params)
        return [
            self._row_to_record(row, cur.description)
            for row in cur.fetchall()
        ]

    def list_recent(self, limit: int = 20) -> list[RunRecord]:
        """Convenience: most recent runs across all types."""
        return self.query(limit=limit, order="desc")

    def count(self, **filters) -> int:
        """Count runs matching filters."""
        records = self.query(**filters, limit=999_999)
        return len(records)

    # ------------------------------------------------------------------ #
    #  Artifacts                                                           #
    # ------------------------------------------------------------------ #

    def load_equity(self, run_id: str) -> pd.Series | None:
        """Load the equity curve artifact for a run."""
        path = self._find_artifact(run_id, "equity")
        if path is None:
            return None
        df = _read_artifact(path)
        return df["equity"]

    def load_trades(self, run_id: str) -> pd.DataFrame | None:
        """Load the trades artifact for a run."""
        path = self._find_artifact(run_id, "trades")
        if path is None:
            return None
        return _read_artifact(path)

    def _save_artifact(
        self, df: pd.DataFrame, run_id: str, name: str,
    ) -> Path:
        path = self._artifact_path(run_id, name)
        _write_artifact(df, path)
        return path

    def _find_artifact(self, run_id: str, name: str) -> Path | None:
        """Find artifact file regardless of format extension.

        None for a run_id that is not save()'s format (see _is_run_id).
        """
        if not _is_run_id(run_id):
            return None
        for ext in (".parquet", ".csv"):
            p = _contained_path(self._artifact_dir, f"{run_id}_{name}{ext}")
            if p is not None and os.path.exists(p):
                return Path(p)
        return None

    def _artifact_path(self, run_id: str, name: str) -> Path:
        ext = ".parquet" if _HAS_PARQUET else ".csv"
        filename = f"{run_id}_{name}{ext}"
        if not _is_run_id(run_id) or _contained_path(self._artifact_dir, filename) is None:
            raise ValueError(f"invalid run_id {run_id!r}")
        # Same path as before validation: its string is stored in the manifest.
        return self._artifact_dir / filename

    # ------------------------------------------------------------------ #
    #  Delete                                                              #
    # ------------------------------------------------------------------ #

    def delete(self, run_id: str) -> bool:
        """Delete a run and its artifacts.

        Returns True only if this call removed the row; a run deleted
        concurrently by another writer returns False. A run_id that is not
        save()'s format returns False and touches neither the database nor
        any file, even if a (tampered) row with that id exists.
        """
        if not _is_run_id(run_id):
            return False
        with self._write_txn() as conn:
            cur = conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            if cur.rowcount == 0:
                return False

        # Remove artifacts (check all possible extensions)
        for name in ("equity", "trades"):
            for ext in (".parquet", ".csv"):
                # The run's own directory entry, not a symlink's target.
                path = _entry_path(self._artifact_dir, f"{run_id}_{name}{ext}")
                if path is not None:
                    Path(path).unlink(missing_ok=True)
        return True

    # ------------------------------------------------------------------ #
    #  Tags                                                                #
    # ------------------------------------------------------------------ #

    def add_tags(self, run_id: str, tags: list[str]) -> None:
        """Add tags to an existing run."""
        # Read and write in one transaction so a concurrent add is kept.
        with self._write_txn() as conn:
            row = conn.execute(
                "SELECT tags FROM runs WHERE run_id = ?", (run_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Run {run_id} not found")
            existing = {t for t in (row[0] or "").split(",") if t}
            existing.update(tags)
            conn.execute(
                "UPDATE runs SET tags = ? WHERE run_id = ?",
                (",".join(sorted(existing)), run_id),
            )

    # ------------------------------------------------------------------ #
    #  Internals                                                           #
    # ------------------------------------------------------------------ #

    def _row_to_record(self, row: tuple, description) -> RunRecord:
        cols = [d[0] for d in description]
        d = dict(zip(cols, row, strict=True))
        tags_raw = d.get("tags") or ""
        return RunRecord(
            run_id=d["run_id"],
            run_type=d["run_type"],
            created_at=d["created_at"],
            strategy=d.get("strategy"),
            data_path=d.get("data_path"),
            config=_json_loads(d.get("config_json")),
            config_hash=d.get("config_hash"),
            params=_json_loads(d.get("params_json")),
            metrics=_json_loads(d.get("metrics_json")),
            summary=d.get("summary"),
            extra=_json_loads(d.get("extra_json")),
            has_equity=bool(d.get("has_equity")),
            has_trades=bool(d.get("has_trades")),
            tags=[t for t in tags_raw.split(",") if t],
            status=d.get("status") or "completed",
            manifest=_json_loads(d.get("manifest_json")),
        )

    def close(self) -> None:
        """Close the current thread's database connection."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ================================================================== #
#  Helpers                                                             #
# ================================================================== #

try:
    import pyarrow  # noqa: F401
    _HAS_PARQUET = True
except ImportError:
    try:
        import fastparquet  # noqa: F401
        _HAS_PARQUET = True
    except ImportError:
        _HAS_PARQUET = False


# RunStore.save() creates run_id = uuid4().hex[:16].
_RUN_ID_RE = re.compile(r"[0-9a-f]{16}")


def _is_run_id(run_id) -> bool:
    """True only for save()'s run_id format: 16 lowercase hex characters."""
    return isinstance(run_id, str) and _RUN_ID_RE.fullmatch(run_id) is not None


def _contained_path(base_dir, filename: str) -> str | None:
    """Join *filename* to *base_dir* and verify containment; None if outside.

    Normalise + startswith is the pattern CodeQL recognises as a
    path-injection sanitiser (normpath in ui/presets.py). realpath is used
    so the result is the file the kernel opens: the same file save() wrote
    through ``artifact_dir / filename`` even when artifact_dir has a ``..``
    after a symlink, and a symlink inside base_dir that leads outside is
    refused. The prefix ends with a separator, so a sibling such as
    ``artifacts_evil`` is outside ``artifacts``; ``os.path.join(base, "")``
    adds exactly one, also for a filesystem root. The base directory itself
    is not a file inside it.
    """
    base = os.path.realpath(str(base_dir))
    path = os.path.realpath(os.path.join(base, filename))
    if path == base or not path.startswith(os.path.join(base, "")):
        return None
    return path


def _entry_path(base_dir, filename: str) -> str | None:
    """The directory entry *filename* directly inside realpath(base_dir), or
    None; the entry itself is not resolved.

    For delete(): unlink removes a symlink, never its target, so an artifact
    that is a link (to another run's file, or outside base_dir) loses only
    the link. The entry must be a direct child of the resolved base, so no
    path component between base and the entry can be a symlink; normalise +
    startswith as in _contained_path.
    """
    base = os.path.realpath(str(base_dir))
    path = os.path.normpath(os.path.join(base, filename))
    if (path == base or not path.startswith(os.path.join(base, ""))
            or os.path.dirname(path) != base):
        return None
    return path


def _write_artifact(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to the best available format."""
    if path.suffix == ".parquet" and _HAS_PARQUET:
        df.to_parquet(path, compression="snappy")
    else:
        # Fall back to CSV if parquet not available
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path)


def _read_artifact(path: Path) -> pd.DataFrame:
    """Read an artifact file in any supported format."""
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    else:
        return pd.read_csv(path, index_col=0, parse_dates=True)


def _detect_run_type(response) -> str:
    """Infer run_type from the response class name."""
    cls_name = type(response).__name__
    mapping = {
        "BacktestResponse": "backtest",
        "MonteCarloResponse": "montecarlo",
        "OptimizationResponse": "optimization",
        "BayesianOptimizationResponse": "bayesian",
        "ResearchResponse": "research",
        "WalkForwardResponse": "walkforward",
    }
    return mapping.get(cls_name, "unknown")


def _extract_config(data: dict) -> dict | None:
    """Build a config snapshot from common response fields."""
    keys = ("capital", "commission", "slippage")
    config = {}
    for k in keys:
        if k in data:
            config[k] = data[k]
    # Research-specific config fields
    for k in ("trials", "top_k", "holdout_pct", "data_path"):
        if k in data:
            config[k] = data[k]
    # Optimization-specific
    for k in ("target", "minimize", "total_combinations"):
        if k in data:
            config[k] = data[k]
    # Monte Carlo-specific
    for k in ("n_paths", "method"):
        if k in data:
            config[k] = data[k]
    return config or None


def _extract_extra(data: dict, run_type: str, internals=None) -> dict | None:
    """Extract type-specific fields into extra_json."""
    extra: dict = {}

    if run_type == "backtest":
        for k in ("regime_breakdown", "validation", "validation_summary"):
            if data.get(k) is not None:
                extra[k] = data[k]

    elif run_type == "montecarlo":
        stats = data.get("stats")
        if stats is not None:
            extra["stats"] = dict(stats) if hasattr(stats, "keys") else stats
        for k in ("backtest_summary", "montecarlo_summary"):
            if k in data:
                extra[k] = data[k]

    elif run_type in ("optimization", "bayesian"):
        for k in ("target", "minimize", "total_combinations",
                   "best_params", "best_metric", "best_result_summary",
                   "deflated_sharpe", "top_runs"):
            if data.get(k) is not None:
                extra[k] = data[k]
        # Bayesian-specific
        for k in ("n_trials", "n_completed"):
            if data.get(k) is not None:
                extra[k] = data[k]

    elif run_type == "research":
        for k in ("total_trials", "approved_count", "selected_count",
                   "failed_count"):
            if k in data:
                extra[k] = data[k]
        selected = data.get("selected")
        if selected:
            extra["selected"] = [
                dict(s) if hasattr(s, "keys") else s
                for s in selected
            ]

    elif run_type == "walkforward":
        for k in ("n_folds", "train_bars", "test_bars", "embargo_bars", "target",
                  "minimize", "is_oos_ratio", "param_stability_cv"):
            if k in data:
                extra[k] = data[k]
        wf_result = getattr(internals, "wf_result", None)
        if wf_result is not None:
            # Decision D: per-fold trial count only, not the per-trial Sharpes.
            extra["folds"] = [
                {
                    "fold": int(w.fold),
                    "train_start": _iso(w.train_start),
                    "train_end": _iso(w.train_end),
                    "test_start": _iso(w.test_start),
                    "test_end": _iso(w.test_end),
                    "best_params": _plain(w.best_params),
                    "best_train_metric": _plain(w.best_train_metric),
                    "test_metrics": _plain(w.test_metrics),
                    "train_trial_count": len(w.train_trial_sharpes_pp),
                }
                for w in wf_result.windows
            ]

    for k in (
        "dataset_lineage", "validation_report", "trial_accounting",
        "lineage_status", "approval_eligible", "experiment_id",
    ):
        if data.get(k) is not None:
            extra[k] = data[k]

    return extra or None


def _iso(x) -> str:
    return x.isoformat() if hasattr(x, "isoformat") else str(x)


def _plain(x):
    """numpy scalars -> Python scalars, recursively (floats kept as-is)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if hasattr(x, "item") and type(x).__module__ == "numpy":
        return x.item()
    return x


def _build_manifest(
    run_id: str,
    run_type: str,
    data: dict,
    config: dict,
    environment: dict,
    artifact_paths: dict[str, str],
) -> dict:
    """Build a compact reproducibility manifest for a persisted run."""
    dataset_lineage = data.get("dataset_lineage") or {}
    dataset_ref = dataset_lineage.get("dataset_ref")
    dataset_refs = [dataset_ref] if dataset_ref else []
    return {
        "experiment_id": run_id,
        "status": "completed",
        "dataset_refs": dataset_refs,
        "dataset_lineage": dataset_lineage,
        "strategy_spec": {
            "run_type": run_type,
            "strategy": data.get("strategy"),
            "params": data.get("params") or data.get("best_params"),
        },
        "backtest_config": config,
        "validation_config": data.get("validation_report"),
        "trial_accounting": data.get("trial_accounting"),
        "environment": environment,
        "artifact_paths": artifact_paths,
    }


def _extract_equity(internals, run_type: str) -> pd.Series | None:
    """Pull equity curve from internals based on run type."""
    if internals is None:
        return None
    # Backtest and Monte Carlo have internals.result
    result = getattr(internals, "result", None)
    if result is not None:
        return getattr(result, "equity_curve", None)
    # Optimization has internals.opt_result.best_result
    opt_result = getattr(internals, "opt_result", None)
    if opt_result is not None:
        best = getattr(opt_result, "best_result", None)
        if best is not None:
            return getattr(best, "equity_curve", None)
    # Walk-forward has internals.wf_result (stitched out-of-sample equity)
    wf_result = getattr(internals, "wf_result", None)
    if wf_result is not None:
        return getattr(wf_result, "equity_curve", None)
    return None


def _extract_trades(internals, run_type: str) -> pd.DataFrame | None:
    """Pull trades DataFrame from internals based on run type."""
    if internals is None:
        return None
    result = getattr(internals, "result", None)
    if result is not None:
        return getattr(result, "trades", None)
    opt_result = getattr(internals, "opt_result", None)
    if opt_result is not None:
        best = getattr(opt_result, "best_result", None)
        if best is not None:
            return getattr(best, "trades", None)
    wf_result = getattr(internals, "wf_result", None)
    if wf_result is not None:
        return getattr(wf_result, "trades", None)
    return None


def _capture_environment(code_state: dict | None = None) -> dict:
    """Capture reproducibility metadata: git SHA, Python version, key package versions.

    ``git_sha`` is set only when HEAD was actually read by
    ``storage.manifest.capture_code_state``; the full code state goes in the
    manifest, not here.
    """
    env: dict = {"python": sys.version.split()[0]}
    if code_state is None:
        from storage.manifest import capture_code_state
        code_state = capture_code_state(str(_REPO_ROOT))
    if code_state.get("head"):
        env["git_sha"] = code_state["head"]
    # Key package versions
    for pkg in ("numpy", "pandas", "polars"):
        try:
            mod = __import__(pkg)
            env[f"{pkg}_version"] = getattr(mod, "__version__", "?")
        except ImportError:
            pass
    return env


def _json_dumps(obj) -> str | None:
    if obj is None:
        return None
    return json.dumps(obj, default=str)


def _json_loads(s: str | None) -> dict | None:
    if s is None:
        return None
    return json.loads(s)
