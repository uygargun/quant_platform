"""sitecustomize injected by safe_pytest.py into every Python process it starts.

Not imported directly. safe_pytest.py copies this file to <sandbox>/site/sitecustomize.py
and puts that directory first on PYTHONPATH, so it also loads in subprocesses
(e.g. tests that run `python main.py`).

It does three things, only when QV_SANDBOX_DIR is set:
  1. Redirects storage.store.RunStore's default path (hard-coded relative to the
     package, no env override exists) and the nested dukascopy cache dir into
     the sandbox, via an import hook. (Catalog and lake dirs are redirected by
     QD_* env vars set in safe_pytest.py.)
  2. Records, at process exit, the effective platform paths it observed
     (settings dirs, catalog db, RunStore paths) to <sandbox>/markers/<pid>-<ns>.json.
     The marker is written to a .tmp file and renamed into place, so a process
     killed mid-write (e.g. a Pool worker SIGTERM'd by Pool.terminate) leaves an
     incomplete .tmp, never a partial .json.
  3. Nothing else: write *prevention* is done by the kernel sandbox in safe_pytest.py.
"""
import atexit
import json
import os
import sys
import time

_SANDBOX = os.environ.get("QV_SANDBOX_DIR")

if _SANDBOX:
    import importlib.abc

    _OBSERVED = {"pid": os.getpid(), "argv": sys.argv[:3], "runstore_paths": [],
                 "runstore_patched": False}

    def _abs(p):
        # Resolve relative paths against this process's cwd, not the verifier's.
        return os.path.abspath(p) if p else p

    def _patch_runstore(module):
        cls = getattr(module, "RunStore", None)
        if cls is None or getattr(cls, "_qv_patched", False):
            return
        orig_init = cls.__init__

        def __init__(self, db_path=None, artifact_dir=None, *a, **kw):
            if db_path is None:
                db_path = os.path.join(_SANDBOX, "store", "runs.db")
            orig_init(self, db_path, artifact_dir, *a, **kw)
            _OBSERVED["runstore_paths"].append(
                [_abs(str(getattr(self, "_db_path", db_path))),
                 _abs(str(getattr(self, "_artifact_dir", "")))])

        cls.__init__ = __init__
        cls._qv_patched = True
        _OBSERVED["runstore_patched"] = True

    def _patch_settings(module):
        # Nested setting with no env override (no env_nested_delimiter configured).
        s = getattr(module, "platform_settings", None)
        if s is not None and hasattr(s, "dukascopy"):
            from pathlib import Path
            s.dukascopy.cache_dir = Path(_SANDBOX) / "data" / "cache" / "dukascopy"
            _OBSERVED["dukascopy_cache_redirected"] = True

    _PATCHERS = {"storage.store": _patch_runstore, "config.platform": _patch_settings}

    class _RunStorePatcher(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name not in _PATCHERS:
                return None
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(name, path, target)
                if spec is not None and spec.loader is not None:
                    orig_exec = spec.loader.exec_module

                    def exec_module(module, _orig=orig_exec, _patch=_PATCHERS[name]):
                        _orig(module)
                        _patch(module)

                    spec.loader.exec_module = exec_module
                    return spec
            return None

    sys.meta_path.insert(0, _RunStorePatcher())

    def _record():
        try:
            mod = sys.modules.get("config.platform")
            if mod is not None and hasattr(mod, "platform_settings"):
                s = mod.platform_settings
                _OBSERVED["settings"] = {k: _abs(str(getattr(s, k))) for k in
                                         ("data_dir", "raw_dir", "silver_dir", "gold_dir",
                                          "catalog_db")}
                _OBSERVED["settings"]["dukascopy_cache_dir"] = _abs(str(s.dukascopy.cache_dir))
            integ = sys.modules.get("storage.integration")
            if integ is not None and getattr(integ, "_store", None) is not None:
                st = integ._store
                _OBSERVED["global_store"] = [_abs(str(getattr(st, "_db_path", ""))),
                                             _abs(str(getattr(st, "_artifact_dir", "")))]
            d = os.path.join(_SANDBOX, "markers")
            os.makedirs(d, exist_ok=True)
            # Unique name (PIDs are reused across many short-lived workers); atomic rename.
            name = os.path.join(d, f"{os.getpid()}-{time.time_ns()}")
            with open(name + ".json.tmp", "w") as f:
                json.dump(_OBSERVED, f)
            os.replace(name + ".json.tmp", name + ".json")
        except Exception as exc:  # never break the host process at exit
            sys.stderr.write(f"[qv-sandbox] marker write failed: {exc}\n")

    atexit.register(_record)
