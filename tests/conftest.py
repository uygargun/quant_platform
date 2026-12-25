"""Session-wide isolation of platform state (A-23).

Runs before any test module imports the platform, so the shared
``platform_settings`` singleton, every default ``Catalog()`` and every default
``RunStore()`` resolve into a per-session temp directory instead of the real
``data/`` lake and catalog or ``storage/runs.db``. The variables are set in
``os.environ`` so subprocesses the tests start (e.g. ``python main.py``)
inherit them.

Any QD_* path variable or BACKTEST_RUNS_DB already set by the caller is
deliberately overwritten: a test run can never be pointed at a real lake or
experiment store.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

if "config.platform" in sys.modules or "storage.store" in sys.modules:
    raise RuntimeError(
        "tests/conftest.py must run before config.platform / storage.store are "
        "imported, otherwise test state would resolve to the real data lake"
    )

_ROOT = Path(tempfile.mkdtemp(prefix="qp-tests-")).resolve()
atexit.register(shutil.rmtree, _ROOT, True)

os.environ.update({
    "QD_DATA_DIR": str(_ROOT / "data"),
    "QD_RAW_DIR": str(_ROOT / "data" / "raw"),
    "QD_SILVER_DIR": str(_ROOT / "data" / "silver"),
    "QD_GOLD_DIR": str(_ROOT / "data" / "gold"),
    "QD_CATALOG_DB": str(_ROOT / "data" / "catalog.db"),
    "QD_DUKASCOPY__CACHE_DIR": str(_ROOT / "data" / "cache" / "dukascopy"),
    "BACKTEST_RUNS_DB": str(_ROOT / "storage" / "runs.db"),
})


import pytest  # noqa: E402


def _selects_python_path(callspec) -> bool:
    """A parametrised "python" variant that relied on close_on_end to force
    the Python execution path: the variant id contains "python" and a
    parameter sets close_on_end=True (a kwargs dict or a BacktestConfig), or
    a ``path`` parameter is "python"."""
    if "python" not in callspec.id.split("-"):
        return False
    for name, v in callspec.params.items():
        if isinstance(v, dict) and v.get("close_on_end") is True:
            return True
        if getattr(v, "close_on_end", None) is True and hasattr(v, "cost_model"):
            return True
        if name == "path" and v == "python":
            return True
    return False


@pytest.fixture(autouse=True)
def _python_variant_runs_python(request):
    """Since B11 (E-06) close_on_end also runs on the Numba path, so such
    "python" variants force the Python path explicitly (same config, same
    expected values). Patched by hand, so a test's own monkeypatch.undo()
    cannot remove it."""
    cs = getattr(request.node, "callspec", None)
    if cs is None or not _selects_python_path(cs):
        yield
        return
    import engine.backtest as _bt
    original = _bt.Backtester._can_use_numba
    _bt.Backtester._can_use_numba = lambda self: False
    try:
        yield
    finally:
        _bt.Backtester._can_use_numba = original
