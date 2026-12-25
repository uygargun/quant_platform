"""Regression tests for the safe_pytest per-process marker layer (C-07 Task 2).

Incident (2026-12-23): a pooled run exited 0, then safe_pytest crashed with
JSONDecodeError on a 0-byte marker and never printed its fingerprint/leak lines.

Mechanism: ``with Pool(...)`` exits through ``Pool.terminate()``, which SIGTERMs
every worker still alive. A worker already inside its atexit ``_record`` had
opened ``<pid>.json`` with mode "w" (file created, 0 bytes) while the JSON sat
in the userspace buffer; SIGTERM's default action kills the process before the
buffer is flushed on close. ``json.loads("")`` then raises
"Expecting value: line 1 column 1 (char 0)".

Definition checked here: a marker is either complete valid JSON or absent
(written to ``*.json.tmp`` and renamed into place), and the verifier never
crashes on an unreadable marker: it reports it separately, still evaluates
every readable marker, and a leaking path still yields a leak.
"""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "quant-verify" / "scripts"


def _load_safe_pytest():
    spec = importlib.util.spec_from_file_location("qv_safe_pytest", SCRIPTS / "safe_pytest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _settings(root: Path) -> dict:
    return {k: str(root / "data" / k) for k in ("data_dir", "raw_dir", "silver_dir",
                                                "gold_dir", "catalog_db")}


def test_verify_markers_tolerates_unreadable_and_still_finds_leaks(tmp_path):
    """Markers: 1 empty, 1 truncated, 1 leftover .tmp, 1 clean, 1 leaking, and 1
    pointing at a sibling directory whose name has the sandbox name as a prefix
    (``qv-abc2`` vs ``qv-abc``), which a string startswith() check would accept.
    Expected: no exception; verified = 3 (clean, leak, sibling); unreadable =
    [empty, truncated]; incomplete = [the .tmp]; 2 leaks (outside path, sibling)."""
    sp = _load_safe_pytest()
    sandbox = tmp_path / "qv-abc"
    markers = sandbox / "markers"
    markers.mkdir(parents=True)
    (markers / "1-1.json").write_text("")
    (markers / "2-1.json").write_text('{"pid": 2, "sett')
    (markers / "3-1.json.tmp").write_text('{"pid": 3')
    (markers / "4-1.json").write_text(json.dumps({
        "pid": 4, "settings": _settings(sandbox),
        "runstore_paths": [[str(sandbox / "store" / "runs.db"), ""]]}))
    outside = tmp_path / "real_repo" / "data"
    (markers / "5-1.json").write_text(json.dumps({
        "pid": 5, "settings": {"data_dir": str(outside)}, "runstore_paths": []}))
    sibling = tmp_path / "qv-abc2" / "store" / "runs.db"
    (markers / "6-1.json").write_text(json.dumps({
        "pid": 6, "runstore_paths": [[str(sibling), ""]]}))

    res = sp.verify_markers(markers, sandbox)

    assert res["verified"] == 3
    assert res["unreadable"] == ["1-1.json", "2-1.json"]
    assert res["incomplete"] == ["3-1.json.tmp"]
    assert len(res["leaks"]) == 2
    assert any("pid 5" in x and str(outside) in x for x in res["leaks"])
    assert any("pid 6" in x and str(sibling) in x for x in res["leaks"])
    assert res["n_settings"] == 6 and res["n_store"] == 2


def test_verify_markers_malformed_shapes_are_unreadable(tmp_path):
    """Valid JSON of the wrong shape (not a dict, null setting, bad runstore entry)
    is unreadable, never a crash and never a verified marker."""
    sp = _load_safe_pytest()
    markers = tmp_path / "markers"
    markers.mkdir()
    (markers / "1-1.json").write_text("null")
    (markers / "2-1.json").write_text("[]")
    (markers / "3-1.json").write_text('{"pid": 3, "settings": {"data_dir": null}}')
    (markers / "4-1.json").write_text('{"pid": 4, "runstore_paths": [["only-one"]]}')
    res = sp.verify_markers(markers, tmp_path)
    assert res["verified"] == 0 and res["leaks"] == []
    assert res["unreadable"] == ["1-1.json", "2-1.json", "3-1.json", "4-1.json"]


def _mv(**kw) -> dict:
    return {"verified": 1, "unreadable": [], "incomplete": [], "leaks": [],
            "n_settings": 0, "n_store": 0, **kw}


def test_report_exit_codes_and_summary(capsys):
    """Exit precedence: protected change or leak -> 3 regardless of the child code
    or unverified markers; unverified markers alone -> child code with a WARNING
    (also printed on the exit-3 path); otherwise the child code."""
    sp = _load_safe_pytest()
    assert sp.report(0, [], _mv()) == 0
    assert sp.report(5, [], _mv()) == 5
    assert sp.report(0, [], _mv(unreadable=["1-1.json"])) == 0
    assert "unverified processes" in capsys.readouterr().err
    assert sp.report(0, ["data/catalog.db#sha256"], _mv()) == 3
    assert sp.report(1, [], _mv(leaks=["pid 9: settings.data_dir = /x"])) == 3
    assert sp.report(0, [], _mv(leaks=["pid 9: x"], incomplete=["2-1.json.tmp"])) == 3
    cap = capsys.readouterr()
    assert "ISOLATION FAILURE" in cap.err and "2-1.json.tmp" in cap.err
    assert "unreadable markers: 0; incomplete (.tmp) markers: 1" in cap.out
    assert sp.report(0, [], _mv(verified=0)) == 0
    assert "no process markers recorded" in capsys.readouterr().err


def test_verify_markers_missing_dir_is_zero_verified(tmp_path):
    """No markers directory at all: nothing verified, nothing unreadable, no leak."""
    sp = _load_safe_pytest()
    res = sp.verify_markers(tmp_path / "markers", tmp_path)
    assert res == {"verified": 0, "unreadable": [], "incomplete": [], "leaks": [],
                   "n_settings": 0, "n_store": 0}


_CHILD = textwrap.dedent("""
    import atexit, importlib.util, os, signal, sys
    spec = importlib.util.spec_from_file_location("qv_site", sys.argv[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    atexit.unregister(mod._record)          # call it explicitly, exactly once
    import types
    class RunStore:                         # stand-in with storage.store's attributes
        def __init__(self, db_path=None, artifact_dir=None):
            self._db_path, self._artifact_dir = db_path, artifact_dir or ""
    fake = types.SimpleNamespace(RunStore=RunStore)
    mod._patch_runstore(fake)               # the real observation path
    fake.RunStore("rel/runs.db")
    if sys.argv[2] == "kill":
        class _J:
            @staticmethod
            def dump(obj, f):
                f.write('{"pid": ')
                f.flush()
                os.kill(os.getpid(), signal.SIGTERM)
        mod.json = _J
    mod._record()
""")


def _run_child(tmp_path: Path, mode: str) -> subprocess.CompletedProcess:
    sandbox = tmp_path / "sb"
    sandbox.mkdir()
    env = {**os.environ, "QV_SANDBOX_DIR": str(sandbox)}
    # -S: no site, so the outer safe_pytest sitecustomize does not also write a marker here.
    return subprocess.run([sys.executable, "-S", "-c", _CHILD,
                           str(SCRIPTS / "_sandbox_sitecustomize.py"), mode],
                          env=env, cwd=tmp_path, capture_output=True, text=True, timeout=60)


def test_marker_killed_mid_write_leaves_no_json(tmp_path):
    """SIGTERM after part of the JSON is written and flushed: the process dies with
    -SIGTERM, no ``*.json`` marker exists (so the verifier cannot read a partial
    one), and exactly one ``*.json.tmp`` holds the partial bytes."""
    r = _run_child(tmp_path, "kill")
    assert r.returncode == -signal.SIGTERM, r.stderr
    markers = tmp_path / "sb" / "markers"
    assert list(markers.glob("*.json")) == []
    tmps = list(markers.glob("*.json.tmp"))
    assert len(tmps) == 1 and tmps[0].read_text() == '{"pid": '


def test_marker_clean_write_is_complete_unique_and_absolute(tmp_path):
    """Normal exit: exactly one complete marker named ``<pid>-<time_ns>.json``, no
    .tmp left over, and relative paths recorded as absolute against the child's
    cwd (empty paths stay empty)."""
    r = _run_child(tmp_path, "ok")
    assert r.returncode == 0, r.stderr
    markers = tmp_path / "sb" / "markers"
    files = list(markers.glob("*.json"))
    assert len(files) == 1 and list(markers.glob("*.json.tmp")) == []
    m = json.loads(files[0].read_text())
    pid, _, ns = files[0].stem.partition("-")
    assert int(pid) == m["pid"] and ns.isdigit()
    assert m["runstore_paths"] == [[os.path.join(str(tmp_path), "rel", "runs.db"), ""]]
