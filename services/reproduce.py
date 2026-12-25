"""Rebuild a service request from a persisted run manifest (A-22).

``request_from_record`` refuses (``NotReproducibleError``) whenever the stored
manifest cannot reproduce the run: a legacy row, a run marked not rebuildable,
an unknown run type, a request whose fields no longer match the dataclass, or
source data that changed since the run was saved.
"""
from __future__ import annotations

import dataclasses
import os

from storage.manifest import canonical, decode, sha256_file

from .requests import (
    BacktestRequest,
    BayesianOptimizationRequest,
    MonteCarloRequest,
    OptimizationRequest,
    ResearchConfig,
    WalkForwardRequest,
)


class NotReproducibleError(ValueError):
    """The stored run cannot be rebuilt; ``.reasons`` says why."""

    def __init__(self, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__("run is not reproducible: " + "; ".join(self.reasons))


REQUEST_TYPES = {
    "backtest": BacktestRequest,
    "montecarlo": MonteCarloRequest,
    "optimization": OptimizationRequest,
    "bayesian": BayesianOptimizationRequest,
    "walkforward": WalkForwardRequest,
    "research": ResearchConfig,
}


def request_from_record(record):
    """Return the request that produced *record* (a ``RunRecord``)."""
    manifest = record.manifest or {}
    if not manifest or "manifest_version" not in manifest:
        raise NotReproducibleError(["legacy run: no manifest_version in the stored manifest"])
    rp = manifest.get("reproducibility") or {}
    if not rp.get("rebuildable"):
        raise NotReproducibleError(rp.get("reasons") or ["run marked not rebuildable"])
    cls = REQUEST_TYPES.get(record.run_type)
    if cls is None:
        raise NotReproducibleError([f"unknown run_type {record.run_type!r}"])
    stored = (record.config or {}).get("request")
    if not isinstance(stored, dict):
        raise NotReproducibleError(["no stored request"])
    names = {f.name for f in dataclasses.fields(cls)}
    if set(stored) != names:
        raise NotReproducibleError([
            f"stored request fields do not match {cls.__name__}: "
            f"missing {sorted(names - set(stored))}, extra {sorted(set(stored) - names)}"
        ])

    di = manifest.get("data_identity") or {}
    if di.get("status") == "hashed":
        path = di.get("path")
        if not path or not os.path.isfile(path):
            raise NotReproducibleError([f"source data missing: {path}"])
        try:
            digest, _size = sha256_file(path)
        except OSError as e:
            raise NotReproducibleError([f"source data unreadable: {type(e).__name__}: {e}"]) from e
        if digest != di.get("sha256"):
            raise NotReproducibleError(["source data changed since the run was saved"])
    elif di.get("status") == "dataset_ref_pinned":
        pinned = di.get("generation_id")
        ref = stored.get("dataset_ref")
        if not pinned or not isinstance(ref, dict) or ref.get("generation_id") != pinned:
            got = ref.get("generation_id") if isinstance(ref, dict) else None
            raise NotReproducibleError([
                f"stored DatasetRef generation_id {got!r} does not match the pinned "
                f"generation {pinned!r}"
            ])
    elif di.get("status") != "hashed":
        raise NotReproducibleError([
            f"data identity not verifiable (status: {di.get('status')})"
            + (f": {di['reason']}" if di.get("reason") else "")
        ])
    request = decode(stored)
    if di.get("status") == "dataset_ref_pinned":
        request["dataset_ref"] = {**request["dataset_ref"], "generation_id": di["generation_id"]}
    return cls(**request)


def effective_config_diff(record, cfg) -> list[str]:
    """Top-level keys where canonical(*cfg*) differs from the stored effective config."""
    stored = (record.config or {}).get("effective_config") or {}
    current = canonical(cfg, [])
    return sorted(k for k in set(stored) | set(current) if stored.get(k) != current.get(k))


# ------------------------------------------------------------------ #
#  Reproduction (R3-lite): re-run a saved run and compare exactly     #
# ------------------------------------------------------------------ #

IDENTICAL = "IDENTICAL"
DIFFERENT = "DIFFERENT"
INCOMPLETE = "INCOMPLETE"

CODE_STATE_NOTE = ("code-state comparison not performed (N3 deferred); reproduced on the "
                   "current working tree")

#: ``extra`` keys that identify the saved row rather than the run's results.
RESULT_EXCLUDED_KEYS = frozenset({"environment", "experiment_manifest", "experiment_id"})

_EQUAL, _DIFF, _NOT = "equal", "different", "not_compared"


def run_reproduction(record, request=None) -> str | None:
    """Re-run *record* through its normal service and return the new run id.

    *request* defaults to ``request_from_record(record)`` (which re-verifies
    the source data). The new run is saved by the service's own persistence;
    the returned id is None when it was not saved. *record* is never modified.
    """
    from services import (
        STRATEGIES,
        BacktestService,
        BayesianOptimizationService,
        MonteCarloService,
        OptimizationService,
        ResearchService,
        WalkForwardService,
    )

    if request is None:
        request = request_from_record(record)
    services = {
        "backtest": lambda: BacktestService(STRATEGIES),
        "montecarlo": lambda: MonteCarloService(STRATEGIES),
        "optimization": lambda: OptimizationService(STRATEGIES),
        "bayesian": lambda: BayesianOptimizationService(STRATEGIES),
        "walkforward": lambda: WalkForwardService(STRATEGIES),
        "research": lambda: ResearchService(),
    }
    factory = services.get(record.run_type)
    if factory is None:
        raise NotReproducibleError([f"unknown run_type {record.run_type!r}"])
    response = factory().run(request)
    return getattr(response, "experiment_id", None)


def _json_text(value) -> str:
    """Exact JSON text of a stored value (NaN and float bits preserved by repr)."""
    import json
    return json.dumps(value, sort_keys=True, default=str)


def _compare_dicts(name: str, old: dict | None, new: dict | None,
                   differences: list[str]) -> str:
    old, new = old or {}, new or {}
    diff_keys = sorted(k for k in set(old) | set(new)
                       if k not in old or k not in new
                       or _json_text(old[k]) != _json_text(new[k]))
    for k in diff_keys:
        a = _json_text(old[k]) if k in old else "<missing>"
        b = _json_text(new[k]) if k in new else "<missing>"
        differences.append(f"{name}.{k}: {a} != {b}")
    return _DIFF if diff_keys else _EQUAL


def _data_key(manifest: dict | None):
    di = (manifest or {}).get("data_identity") or {}
    status = di.get("status")
    if status == "hashed":
        key = (status, di.get("sha256"), di.get("pre_sha256"), di.get("post_sha256"))
        return key if di.get("sha256") else None
    if status == "dataset_ref_pinned":
        return (status, di.get("generation_id")) if di.get("generation_id") else None
    return None


def compare_reproduction(old_record, new_record, store) -> dict:
    """Compare a saved run with its reproduction, every item exactly.

    Returns ``{verdict, compared, differences, notes}``; ``compared`` maps
    config / data / metrics / results (and equity, trades when the original
    saved them) to "equal", "different" or "not_compared". The verdict is
    IDENTICAL only if every item was compared and is equal, DIFFERENT if any
    item differs, otherwise INCOMPLETE.
    """
    items = ["config", "data", "metrics", "results"]
    if old_record.has_equity:
        items.append("equity")
    if old_record.has_trades:
        items.append("trades")
    compared: dict[str, str] = {}
    differences: list[str] = []
    notes = [CODE_STATE_NOTE]

    if new_record is None:
        notes.append("the reproduced run was not saved; nothing was compared")
        return {"verdict": INCOMPLETE, "compared": {i: _NOT for i in items},
                "differences": differences, "notes": notes}

    old_m, new_m = old_record.manifest or {}, new_record.manifest or {}

    a, b = old_m.get("config_sha256"), new_m.get("config_sha256")
    if not a or not b:
        compared["config"] = _NOT
    elif a == b:
        compared["config"] = _EQUAL
    else:
        compared["config"] = _DIFF
        differences.append(f"config.config_sha256: {a} != {b}")

    a, b = _data_key(old_m), _data_key(new_m)
    if a is None or b is None:
        compared["data"] = _NOT
    elif a == b:
        compared["data"] = _EQUAL
    else:
        compared["data"] = _DIFF
        differences.append(f"data.identity: {a} != {b}")

    compared["metrics"] = _compare_dicts("metrics", old_record.metrics,
                                         new_record.metrics, differences)

    def _results(rec):
        return {k: v for k, v in (rec.extra or {}).items() if k not in RESULT_EXCLUDED_KEYS}

    compared["results"] = _compare_dicts("results", _results(old_record),
                                         _results(new_record), differences)

    if "equity" in items:
        compared["equity"] = _compare_equity(old_record, new_record, store,
                                             differences, notes)
    if "trades" in items:
        compared["trades"] = _compare_trades(old_record, new_record, store,
                                             differences, notes)

    values = set(compared.values())
    if _DIFF in values:
        verdict = DIFFERENT
    elif _NOT in values:
        verdict = INCOMPLETE
    else:
        verdict = IDENTICAL
    return {"verdict": verdict, "compared": compared, "differences": differences,
            "notes": notes}


def _load(store, name, run_id, notes):
    """The artifact, or None with a note saying why it could not be read."""
    try:
        value = getattr(store, f"load_{name}")(run_id)
    except Exception as e:
        reason = f"{type(e).__name__}: {e}"
        value = None
    else:
        reason = "file missing"
    if value is None:
        notes.append(f"{name} artifact for run {run_id} could not be read: {reason}")
    return value


def _compare_equity(old, new, store, differences, notes) -> str:
    if not new.has_equity:
        differences.append("equity: the reproduced run saved no equity curve")
        return _DIFF
    a = _load(store, "equity", old.run_id, notes)
    b = _load(store, "equity", new.run_id, notes)
    if a is None or b is None:
        return _NOT
    if (a.dtype == b.dtype and len(a) == len(b)
            and a.to_numpy().tobytes() == b.to_numpy().tobytes()
            and a.index.equals(b.index)):
        return _EQUAL
    differences.append(f"equity: curves differ (lengths {len(a)} and {len(b)})")
    return _DIFF


def _compare_trades(old, new, store, differences, notes) -> str:
    import pandas as pd

    if not new.has_trades:
        differences.append("trades: the reproduced run saved no trades")
        return _DIFF
    a = _load(store, "trades", old.run_id, notes)
    b = _load(store, "trades", new.run_id, notes)
    if a is None or b is None:
        return _NOT
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    except AssertionError as e:
        differences.append("trades: " + " ".join(str(e).split())[:300])
        return _DIFF
    return _EQUAL
