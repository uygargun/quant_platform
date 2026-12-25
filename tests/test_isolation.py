"""A-23: a plain `pytest` run must never resolve platform state to the real
data lake, catalog or experiment store.

Definition: every path the test session would write through by default
(platform_settings data/raw/silver/gold dirs, catalog_db, the dukascopy cache
and RunStore's default runs.db) must lie outside <repo>/data and
<repo>/storage, in-process and in subprocesses the tests start (test_cli runs
main.py that way).

The check runs a child pytest with any outer isolation removed (QD_* vars,
BACKTEST_RUNS_DB and an injected sitecustomize), which is exactly what a bare
`pytest` sees. The child only reads paths; it never opens a store, so a
regression cannot itself write to production state.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PROTECTED = [REPO / "data", REPO / "storage"]
PROBE_ENV = "QP_ISOLATION_PROBE_OUT"

_PATHS_SNIPPET = (
    "import json, os\n"
    "from config.platform import platform_settings as s\n"
    "import storage.store as st\n"
    "legacy = os.path.join(os.path.dirname(os.path.dirname(st.__file__)), 'storage', 'runs.db')\n"
    "f = getattr(st, 'default_db_path', None)\n"
    "print(json.dumps({'data_dir': str(s.data_dir), 'raw_dir': str(s.raw_dir),\n"
    "    'silver_dir': str(s.silver_dir), 'gold_dir': str(s.gold_dir),\n"
    "    'catalog_db': str(s.catalog_db), 'dukascopy_cache': str(s.dukascopy.cache_dir),\n"
    "    'runstore_default': str(f()) if f else legacy}))\n"
)


def _paths_here() -> dict:
    ns: dict = {}
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(_PATHS_SNIPPET, ns)
    return json.loads(buf.getvalue())


def _leaks(paths: dict) -> list[str]:
    out = []
    for k, v in paths.items():
        p = Path(v).resolve()
        if any(p == d or d in p.parents for d in PROTECTED):
            out.append(f"{k} = {p}")
    return out


@pytest.mark.skipif(not os.environ.get(PROBE_ENV), reason="only runs inside the A-23 probe")
def test_probe_records_session_paths():
    """Inner half of the check: records the paths this session resolves, both
    in-process and in a child Python started the way test_cli starts main.py."""
    child = subprocess.run([sys.executable, "-c", _PATHS_SNIPPET],
                           capture_output=True, text=True, check=True)
    rec = {"in_process": _paths_here(), "subprocess": json.loads(child.stdout)}
    rec["in_process"].update(_runstore_paths_without_writing())
    Path(os.environ[PROBE_ENV]).write_text(json.dumps(rec))


class _Abort(Exception):
    pass


def _runstore_paths_without_writing() -> dict:
    """Paths a default RunStore() would use. mkdir and sqlite3.connect are
    stubbed and construction is aborted at the connect, so nothing is created
    or opened even if RunStore regressed to a production default."""
    from unittest import mock

    import storage.store as st

    seen: dict = {}

    def fake_connect(path, *a, **k):
        seen["runstore_db"] = str(path)
        raise _Abort

    def fake_mkdir(self, *a, **k):
        if self.name == "artifacts":
            seen["runstore_artifacts"] = str(self)

    with mock.patch.object(Path, "mkdir", fake_mkdir), \
         mock.patch.object(st.sqlite3, "connect", fake_connect), \
         pytest.raises(_Abort):
        st.RunStore()
    return seen


def test_plain_pytest_session_never_resolves_production_paths(tmp_path):
    """Before the fix the child resolves catalog_db = <repo>/data/catalog.db,
    gold_dir = <repo>/data/gold, runs.db = <repo>/storage/runs.db, etc."""
    out = tmp_path / "probe.json"
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("QD_")
           and k not in ("BACKTEST_RUNS_DB", "QV_SANDBOX_DIR", "PYTHONPATH")}
    env[PROBE_ENV] = str(out)
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
         f"{Path(__file__).relative_to(REPO)}::test_probe_records_session_paths"],
        cwd=REPO, env=env, capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rec = json.loads(out.read_text())
    leaks = _leaks(rec["in_process"]) + [f"subprocess {x}" for x in _leaks(rec["subprocess"])]
    assert leaks == []
    # RunStore() resolved its db and artifacts through the isolated default.
    assert rec["in_process"]["runstore_db"] == rec["in_process"]["runstore_default"]
    assert Path(rec["in_process"]["runstore_artifacts"]) == (
        Path(rec["in_process"]["runstore_default"]).parent / "artifacts")


def test_current_session_paths_are_isolated():
    """Same invariant for the session running this file."""
    assert _leaks(_paths_here()) == []


def test_runstore_default_path_honours_env(monkeypatch, tmp_path):
    from storage.store import default_db_path

    monkeypatch.setenv("BACKTEST_RUNS_DB", str(tmp_path / "x" / "runs.db"))
    assert default_db_path() == tmp_path / "x" / "runs.db"
    monkeypatch.delenv("BACKTEST_RUNS_DB")
    # resolve(): some test modules put tests/.. on sys.path, so __file__ may be
    # un-normalised (tests/../storage/store.py) yet point at the same file.
    assert default_db_path().resolve() == REPO / "storage" / "runs.db"


def test_nested_dukascopy_cache_dir_env_override(monkeypatch, tmp_path):
    from config.platform import PlatformSettings

    monkeypatch.setenv("QD_DUKASCOPY__CACHE_DIR", str(tmp_path / "duka"))
    assert PlatformSettings().dukascopy.cache_dir == (tmp_path / "duka").resolve()
