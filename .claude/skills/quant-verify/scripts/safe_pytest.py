"""Run pytest for this repo with platform state isolated and verified.

Usage (from the repo root, venv active):
    python .claude/skills/quant-verify/scripts/safe_pytest.py [pytest args...]
    python .claude/skills/quant-verify/scripts/safe_pytest.py tests/test_metrics.py -q
    python .claude/skills/quant-verify/scripts/safe_pytest.py --run <script.py> [args...]
      (runs any Python script, e.g. the check_*.py diagnostics, under the same isolation)

Three layers, all mandatory unless stated:

  1. PREVENTION (technical, macOS kernel sandbox via /usr/bin/sandbox-exec):
     pytest and every child process are denied all file writes under
     <repo>/data and <repo>/storage (lake raw/silver/gold, caches, downloads,
     catalog.db*, runs.db*, artifacts). A test that tries to write there gets
     EPERM and fails loudly. If sandbox-exec is unavailable the runner REFUSES
     to run unless --allow-unsandboxed is given (then layer 1 is absent).
     If already inside the quant-reviewer sandbox (QV_RO_SANDBOX=1, which denies
     all writes outside its scratch dir) the outer sandbox is used instead,
     because macOS does not allow nesting sandbox-exec.

  2. REDIRECTION (so tests still work): QD_* env vars point the shared
     platform_settings (catalog, raw/silver/gold) into a temp sandbox, and an
     injected sitecustomize redirects RunStore's hard-coded default path.
     TMPDIR is moved into the sandbox. Applies to subprocesses via PYTHONPATH.

  3. VERIFICATION (detection): fingerprints of every protected file before and
     after (size + mtime; sha256 for the SQLite files), plus per-process markers
     proving which catalog/lake/store paths were actually used.

Exit code: pytest's code if isolation verified; 3 if any protected state
changed or any process used a non-sandbox platform path; 4 if refused to run.
The sandbox directory is kept for inspection and its path printed.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]                     # .claude/skills/quant-verify/scripts -> repo
PROTECTED_DIRS = [REPO / "data", REPO / "storage"]
SQLITE_FILES = [REPO / "data" / "catalog.db", REPO / "data" / "catalog.db-wal",
                REPO / "storage" / "runs.db", REPO / "storage" / "runs.db-wal"]
SANDBOX_EXEC = "/usr/bin/sandbox-exec"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint() -> dict[str, list]:
    """Fingerprint protected data files (Python sources/bytecode excluded)."""
    fp: dict[str, list] = {}
    for root in PROTECTED_DIRS:
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d != "__pycache__"]
            for fn in fns:
                if fn.endswith((".py", ".pyc")):
                    continue
                p = Path(dp) / fn
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                fp[str(p.relative_to(REPO))] = [st.st_size, st.st_mtime_ns]
    for p in SQLITE_FILES:
        if p.exists():
            fp[str(p.relative_to(REPO)) + "#sha256"] = [_sha(p)]
    return fp


def process_is_sandboxed() -> bool:
    """Ask the macOS kernel whether this process already runs under a Seatbelt
    sandbox (do not trust the QV_RO_SANDBOX env var alone)."""
    try:
        import ctypes
        lib = ctypes.CDLL("/usr/lib/system/libsystem_sandbox.dylib")
        lib.sandbox_check.restype = ctypes.c_int
        lib.sandbox_check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        return lib.sandbox_check(os.getpid(), None, 0) == 1
    except Exception:
        return False


def kernel_profile() -> str:
    deny = "\n".join(f'  (subpath "{d.resolve()}")' for d in PROTECTED_DIRS)
    # Python sources live under data/ and storage/ too; denying writes there only
    # blocks bytecode caching (PYTHONDONTWRITEBYTECODE is set anyway).
    return f"(version 1)\n(allow default)\n(deny file-write*\n{deny})\n"


def main(argv: list[str]) -> int:
    allow_unsandboxed = "--allow-unsandboxed" in argv
    pytest_args = [a for a in argv if a != "--allow-unsandboxed"] or ["-q"]

    inside_reviewer = os.environ.get("QV_RO_SANDBOX") == "1" and process_is_sandboxed()
    use_kernel = os.path.exists(SANDBOX_EXEC) and not inside_reviewer
    if not use_kernel and not inside_reviewer and not allow_unsandboxed:
        print("REFUSED: /usr/bin/sandbox-exec not available, so writes to real data cannot "
              "be prevented. Re-run with --allow-unsandboxed to rely on redirection + "
              "detection only.", file=sys.stderr)
        return 4

    sandbox = Path(tempfile.mkdtemp(prefix="qv-pytest-")).resolve()
    site = sandbox / "site"
    site.mkdir()
    shutil.copy(HERE / "_sandbox_sitecustomize.py", site / "sitecustomize.py")
    (sandbox / "tmp").mkdir()

    env = dict(os.environ)
    env.update({
        "QV_SANDBOX_DIR": str(sandbox),
        "PYTHONPATH": os.pathsep.join(
            [str(site), str(REPO), env.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(sandbox / "tmp"),
        "QD_DATA_DIR": str(sandbox / "data"),
        "QD_RAW_DIR": str(sandbox / "data" / "raw"),
        "QD_SILVER_DIR": str(sandbox / "data" / "silver"),
        "QD_GOLD_DIR": str(sandbox / "data" / "gold"),
        "QD_CATALOG_DB": str(sandbox / "data" / "catalog.db"),
    })
    # Persistence stays ENABLED (tests assert on it) but lands in the sandbox store.
    env.pop("BACKTEST_NO_PERSIST", None)

    if pytest_args and pytest_args[0] == "--run":
        # Run an arbitrary Python script under the same isolation (e.g. check_*.py).
        if len(pytest_args) < 2:
            print("usage: safe_pytest.py --run <script.py> [args...]", file=sys.stderr)
            return 4
        cmd = [sys.executable, *pytest_args[1:]]
    else:
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *pytest_args]
    if use_kernel:
        prof = sandbox / "deny_platform_writes.sb"
        prof.write_text(kernel_profile())
        cmd = [SANDBOX_EXEC, "-f", str(prof), *cmd]

    layer1 = ("kernel sandbox-exec" if use_kernel else
              "quant-reviewer outer sandbox" if inside_reviewer else "NONE (--allow-unsandboxed)")
    print(f"[safe_pytest] sandbox: {sandbox}")
    print(f"[safe_pytest] write prevention: {layer1}")
    before = fingerprint()
    rc = subprocess.run(cmd, cwd=REPO, env=env).returncode
    after = fingerprint()

    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    return report(rc, changed, verify_markers(sandbox / "markers", sandbox))


def report(rc: int, changed: list[str], mv: dict) -> int:
    """Print the verification summary; return 3 on any protected-state change or
    leak, else the child's exit code."""
    leaks = mv["leaks"]
    print(f"[safe_pytest] child exit code: {rc}")
    print(f"[safe_pytest] processes with markers: {mv['verified']}; settings paths checked: "
          f"{mv['n_settings']}; RunStore paths checked: {mv['n_store']}")
    print(f"[safe_pytest] unreadable markers: {len(mv['unreadable'])}; incomplete (.tmp) "
          f"markers: {len(mv['incomplete'])}")
    print(f"[safe_pytest] protected state changed: {changed if changed else 'NONE'}")
    print(f"[safe_pytest] non-sandbox platform paths used: {leaks if leaks else 'NONE'}")
    if mv["unreadable"] or mv["incomplete"]:
        # Same information as a missing marker (a process killed before finishing
        # its record, e.g. by Pool.terminate): unverified, not evidence of a leak.
        print(f"[safe_pytest] WARNING: unverified processes: unreadable "
              f"{mv['unreadable']}, incomplete {mv['incomplete']}", file=sys.stderr)
    if changed or leaks:
        print("[safe_pytest] ISOLATION FAILURE", file=sys.stderr)
        return 3
    if mv["verified"] == 0:
        print("[safe_pytest] WARNING: no process markers recorded; redirection unverified",
              file=sys.stderr)
    return rc


def verify_markers(markers_dir: Path, sandbox: Path) -> dict:
    """Check every readable marker: each recorded platform path must be inside the
    sandbox. Unreadable ``*.json`` and leftover ``*.json.tmp`` markers are reported
    separately and never raise."""
    res = {"verified": 0, "unreadable": [], "incomplete": [], "leaks": [],
           "n_settings": 0, "n_store": 0}
    if not markers_dir.exists():
        return res
    sb = sandbox.resolve()

    def inside(p: str) -> bool:
        return Path(p).resolve().is_relative_to(sb)

    res["incomplete"] = sorted(p.name for p in markers_dir.glob("*.json.tmp"))
    for mf in sorted(markers_dir.glob("*.json")):
        # Any malformed marker (bad JSON, wrong shape, unresolvable path) is
        # unreadable; its partial findings are discarded so counts stay consistent.
        try:
            m = json.loads(mf.read_text())
            leaks, n_set, n_st = [], 0, 0
            for k, v in (m.get("settings") or {}).items():
                n_set += 1
                if not inside(v):
                    leaks.append(f"pid {m.get('pid')}: settings.{k} = {v}")
            store_paths = m.get("runstore_paths", []) + (
                [m["global_store"]] if m.get("global_store") else [])
            for db, art in store_paths:
                n_st += 1
                # explicit test paths (pytest tmp_path) live under sandbox/tmp too
                for p in (db, art):
                    if p and not inside(p):
                        leaks.append(f"pid {m.get('pid')}: RunStore path {p}")
        except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
            res["unreadable"].append(mf.name)
            continue
        res["verified"] += 1
        res["leaks"] += leaks
        res["n_settings"] += n_set
        res["n_store"] += n_st
    return res


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
