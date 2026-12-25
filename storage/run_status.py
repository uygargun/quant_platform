"""Saved-run status for history views (R3-lite).

``classify_run`` reads only the stored manifest and config of a ``RunRecord``
and says whether the run is REPRODUCIBLE, NOT_REPRODUCIBLE or LEGACY. It never
touches the store, never re-hashes data and never raises.

REPRODUCIBLE means the manifest permits a rebuild; the source data is
re-verified (re-hashed or the pinned generation checked) only when the run is
actually reproduced (``qp reproduce``).
"""
from __future__ import annotations

from dataclasses import dataclass

REPRODUCIBLE = "reproducible"
NOT_REPRODUCIBLE = "not_reproducible"
LEGACY = "legacy"

#: Most saved runs any history view fetches and classifies (UI and CLI).
HISTORY_SCAN_LIMIT = 5000
#: Shown when a fetch returned the full cap (the store may hold exactly that many).
SCAN_LIMIT_WARNING = "Older runs may not have been scanned."

_LABEL_PRE_R2 = "Legacy (pre-R2)"
_LABEL_INCOMPLETE = "Legacy (incomplete manifest)"
_LABEL_NOT_REPRODUCIBLE = "Saved, not reproducible"
_LABEL_REPRODUCIBLE = "Reproducible"

_VERIFIABLE_DATA = ("hashed", "dataset_ref_pinned")


@dataclass(frozen=True)
class RunStatus:
    status: str
    label: str
    reasons: tuple[str, ...] = ()


def _not_reproducible(reasons) -> RunStatus:
    return RunStatus(NOT_REPRODUCIBLE, _LABEL_NOT_REPRODUCIBLE, tuple(reasons))


def _stored_reasons(rp: dict, default: str) -> tuple[str, ...]:
    reasons = rp.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    out = tuple(str(r) for r in reasons)
    return out or (default,)


def classify_run(record) -> RunStatus:
    """Status of a saved run, from its manifest alone (first matching rule wins).

    REPRODUCIBLE: the manifest permits a rebuild; the data is re-verified when
    reproducing. Read-only; never raises (an error gives NOT_REPRODUCIBLE).
    """
    try:
        manifest = record.manifest
        if not isinstance(manifest, dict) or "manifest_version" not in manifest:
            return RunStatus(LEGACY, _LABEL_PRE_R2,
                             ("saved before reproducibility manifests (R2)",))
        v = manifest["manifest_version"]
        if not (type(v) is int and v == 1):
            return RunStatus(LEGACY, _LABEL_INCOMPLETE,
                             (f"unsupported manifest_version {v!r}",))
        config = record.config
        complete = (
            isinstance(config, dict)
            and isinstance(config.get("request"), dict) and bool(config["request"])
            and isinstance(config.get("effective_config"), dict)
            and bool(config["effective_config"])
        )
        if manifest.get("config_hash_basis") != "canonical_v1" or not complete:
            return RunStatus(LEGACY, _LABEL_INCOMPLETE,
                             ("saved without a complete request/config",))
        rp = manifest.get("reproducibility")
        if not isinstance(rp, dict):
            return _not_reproducible(["reproducibility status missing"])
        if rp.get("rebuildable") is not True:
            return _not_reproducible(_stored_reasons(rp, "rebuildable is false"))
        if rp.get("deterministic") is not True:
            return _not_reproducible(_stored_reasons(rp, "run is not deterministic"))
        di = manifest.get("data_identity")
        status = None if di is None else di.get("status")
        if status not in _VERIFIABLE_DATA:
            return _not_reproducible([f"inconsistent manifest: data identity {status}"])
        from services.reproduce import REQUEST_TYPES
        if record.run_type not in REQUEST_TYPES:
            return _not_reproducible([f"unknown run type {record.run_type}"])
        return RunStatus(REPRODUCIBLE, _LABEL_REPRODUCIBLE, ())
    except Exception as e:
        return _not_reproducible([f"classification error: {type(e).__name__}"])


def select_visible(records, *, limit: int, include_hidden: bool,
                   scan_limit: int) -> tuple[list, dict]:
    """Classify *records* (newest first, as fetched with ``limit=scan_limit``).

    Returns ``([(record, RunStatus), ...], summary)``: at most *limit* visible
    runs (every run if *include_hidden*, else only REPRODUCIBLE ones) and
    ``{scanned, hidden_legacy, hidden_not_reproducible, scan_limit_reached}``.
    Scanning stops once *limit* runs are visible; ``scan_limit_reached`` means
    every fetched row was examined and the fetch returned the full
    *scan_limit*, so older runs may not have been scanned.
    """
    visible: list = []
    hidden = {LEGACY: 0, NOT_REPRODUCIBLE: 0}
    scanned = 0
    for r in records:
        if len(visible) >= limit:
            break
        scanned += 1
        st = classify_run(r)
        if include_hidden or st.status == REPRODUCIBLE:
            visible.append((r, st))
        else:
            hidden[st.status] += 1
    summary = {
        "scanned": scanned,
        "hidden_legacy": hidden[LEGACY],
        "hidden_not_reproducible": hidden[NOT_REPRODUCIBLE],
        "scan_limit_reached": len(records) >= scan_limit and scanned == len(records),
    }
    return visible, summary
