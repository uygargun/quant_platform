"""Reproducible run manifest (A-22): canonical config, data identity, code state.

A persisted run records the exact service request and the effective
BacktestConfig in a canonical JSON form, hashes them (``config_sha256``),
records the identity of the source data and the state of the code, and says
whether the run can be rebuilt from the manifest and whether a re-run is
expected to be deterministic.

Nothing here raises on capture: a failure is recorded in the field it
affects. Git is only ever run read-only (four commands, ``_git``).
"""
from __future__ import annotations

import dataclasses
import enum
import hashlib
import inspect
import json
import logging
import math
import os
import subprocess
from datetime import UTC, date, datetime
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1

# Excluded from config_sha256 only; the exact value stays in the stored
# request (decision B: worker count does not change grid / walk-forward results).
HASH_EXCLUDED_REQUEST_FIELDS = ("n_jobs",)

_CHUNK = 1 << 20                      # 1 MiB streaming chunk
_UNTRACKED_CAP_BYTES = 64 << 20       # total untracked content hashed at most
_GIT_TIMEOUT_S = 5


# ------------------------------------------------------------------ #
#  Canonical form                                                     #
# ------------------------------------------------------------------ #

def canonical(x: Any, reasons: list) -> Any:
    """Return a JSON-safe, order-independent form of *x*.

    Anything that cannot be represented faithfully appends a reason to
    *reasons*; any reason means the config is incomplete.
    """
    if isinstance(x, enum.Enum):      # first: str / int enums become their value
        return canonical(x.value, reasons)
    if x is None or isinstance(x, str):
        return x if type(x) is str or x is None else str(x)
    if isinstance(x, bool):           # before int: True must not become 1
        return bool(x)
    if isinstance(x, int):
        return int(x)
    if isinstance(x, float):
        if math.isfinite(x):
            return float(x)
        return {"__float__": "nan" if math.isnan(x) else ("inf" if x > 0 else "-inf")}
    if _is_numpy_scalar(x):
        return canonical(x.item(), reasons)
    if isinstance(x, (datetime, date)):   # pandas Timestamp is a datetime
        return x.isoformat()
    if isinstance(x, tuple):
        # Tagged so decode() restores it: a bayesian (low, high) range and a
        # [choice, choice] list are different searches.
        return {"__tuple__": [canonical(v, reasons) for v in x]}
    if isinstance(x, list):
        return [canonical(v, reasons) for v in x]
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if not isinstance(k, str):
                reasons.append(f"non-str dict key {k!r} stored as str")
                k = str(k)
            out[k] = canonical(v, reasons)
        return out
    if callable(getattr(x, "to_dict", None)) and not isinstance(x, type):
        try:
            return canonical(x.to_dict(), reasons)
        except Exception as e:
            reasons.append(f"{type(x).__name__}.to_dict() failed: {type(e).__name__}: {e}")
            return {"__repr__": repr(x)}
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {
            f.name: canonical(getattr(x, f.name), reasons)
            for f in dataclasses.fields(x)
            if f.compare and not f.name.startswith("_")
        }
    if not isinstance(x, type) and hasattr(x, "__dict__"):
        return _canonical_object(x, reasons)
    reasons.append(f"unrepresentable {type(x).__name__} stored as repr")
    return {"__repr__": repr(x)}


def _is_numpy_scalar(x: Any) -> bool:
    try:
        import numpy as np
    except ImportError:          # pragma: no cover - numpy is a hard dependency
        return False
    return isinstance(x, np.generic)


def _canonical_object(obj: Any, reasons: list) -> dict:
    """Cost model / risk manager: class path + constructor parameters."""
    cls = type(obj)
    name = f"{cls.__module__}.{cls.__qualname__}"
    params: dict = {}
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError) as e:
        reasons.append(f"{name}: no constructor signature ({e})")
        return {"__class__": name, "params": params}
    for p in sig.parameters.values():
        if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if not hasattr(obj, p.name):
            reasons.append(f"{name}: constructor parameter {p.name!r} not stored on object")
            continue
        params[p.name] = canonical(getattr(obj, p.name), reasons)
    return {"__class__": name, "params": params}


def decode(x: Any) -> Any:
    """Inverse of :func:`canonical` for request fields."""
    if isinstance(x, list):
        return [decode(v) for v in x]
    if isinstance(x, dict):
        if set(x) == {"__float__"}:
            return float(x["__float__"])
        if set(x) == {"__tuple__"}:
            return tuple(decode(v) for v in x["__tuple__"])
        return {k: decode(v) for k, v in x.items()}
    return x


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _request_fields(request: Any) -> dict:
    """All dataclass fields of a request (``to_dict`` is not used: it may drop some)."""
    if dataclasses.is_dataclass(request) and not isinstance(request, type):
        return {f.name: getattr(request, f.name) for f in dataclasses.fields(request)}
    return dict(vars(request))


def build_run_config(run_type: str, strategy: str | None, request: Any, config: Any,
                     overrides_used: bool) -> dict:
    """Canonical request + effective config and their SHA-256."""
    reasons: list[str] = []
    req = canonical(_request_fields(request), reasons)
    eff = canonical(config, reasons)
    hashed_req = {k: v for k, v in req.items() if k not in HASH_EXCLUDED_REQUEST_FIELDS}
    basis = {
        "manifest_version": MANIFEST_VERSION,
        "run_type": run_type,
        "strategy": strategy,
        "request": hashed_req,
        "effective_config": eff,
    }
    return {
        "manifest_version": MANIFEST_VERSION,
        "request": req,
        "effective_config": eff,
        "config_complete": not reasons,
        "incomplete_reasons": reasons,
        "config_sha256": hashlib.sha256(canonical_json(basis).encode()).hexdigest(),
    }


# ------------------------------------------------------------------ #
#  Data identity                                                      #
# ------------------------------------------------------------------ #

def _open_rb(path):
    """The only way this module opens a file (read-only)."""
    return open(path, "rb")


def sha256_file(path: str) -> tuple[str, int]:
    """Stream SHA-256 of *path* in 1 MiB chunks; return (hexdigest, size)."""
    h = hashlib.sha256()
    size = 0
    with _open_rb(path) as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def _dataset_ref_identity(dataset_ref: Any, dataset_lineage: dict | None) -> dict:
    """Pinned only for a generation_id the load actually resolved (N1).

    A snapshot ref ("latest" or a tag) resolves to the newest matching
    generation at load time, so it can move: never rebuildable.
    """
    ref = canonical(dataset_ref, [])
    ref = ref if isinstance(ref, dict) else {}
    generation = (dataset_lineage or {}).get("generation") or {}
    resolved = generation.get("id") if isinstance(generation, dict) else None
    base = {"dataset_ref": ref}
    gen_id = ref.get("generation_id")
    if not gen_id and ref.get("snapshot"):
        return {**base, "status": "dataset_ref_mutable",
                "resolved_generation_id": resolved,   # information only
                "reason": f"DatasetRef uses mutable snapshot {ref['snapshot']!r}; "
                          "only a generation_id is immutable"}
    if not gen_id:
        reason = "DatasetRef names neither generation_id nor snapshot"
    elif dataset_lineage is None:
        reason = "no dataset lineage recorded for the DatasetRef"
    elif not resolved:
        reason = "dataset lineage has no resolved generation id"
    elif resolved != gen_id:
        reason = (f"resolved generation {resolved!r} does not match the "
                  f"DatasetRef generation_id {gen_id!r}")
    else:
        return {**base, "status": "dataset_ref_pinned", "generation_id": gen_id,
                "note": "immutable catalog generation, resolved at load time"}
    return {**base, "status": "dataset_ref_unresolved", "resolved_generation_id": resolved,
            "reason": reason}


def capture_data_identity(request: Any, dataset_lineage: dict | None = None) -> dict:
    """Identify the source data of a run (decision A). Never raises.

    *dataset_lineage* (the response's lineage) is needed to pin a DatasetRef
    to the generation that was actually loaded.
    """
    if isinstance(request, str):
        dataset_ref, path = None, request
    else:
        dataset_ref = getattr(request, "dataset_ref", None)
        path = getattr(request, "data_path", None)
    if dataset_ref is not None:
        try:
            return _dataset_ref_identity(dataset_ref, dataset_lineage)
        except Exception as e:
            return {"status": "dataset_ref_unresolved",
                    "reason": f"DatasetRef identity failed: {type(e).__name__}: {e}"}
    try:
        if not path:
            raise FileNotFoundError("no data_path")
        path = str(path)
        if path.startswith("lake://") or os.path.isdir(path):
            return {"status": "not_hashed_lake_or_directory", "path": path,
                    "dataset_ref": None,
                    "limitation": "data identity not recorded; use a DatasetRef "
                                  "for reproducible lake data"}
        if not os.path.isfile(path):
            raise FileNotFoundError(f"not a regular file: {path}")
        digest, size = sha256_file(path)
        return {"status": "hashed", "path": path, "sha256": digest, "size_bytes": size,
                "hashed_at": datetime.now(UTC).isoformat(), "note": "hashed at save time"}
    except Exception as e:
        return {"status": "unavailable", "path": path, "error": f"{type(e).__name__}: {e}"}


def combine_data_identity(pre: dict | None, post: dict) -> dict:
    """Merge the pre-run hash with the save-time one (N2).

    Only a plain-file hash taken before the data was loaded identifies the
    data the run used; the save-time hash only confirms it did not change.
    Limitation: a change that is reverted between the two hashes, or a change
    in the short window between the pre-run hash and the load, is not
    detected.
    """
    if post.get("status") != "hashed":
        return post                       # dataset_ref / lake / unavailable
    if pre is None:
        return {**post, "status": "save_time_only", "pre_sha256": None,
                "post_sha256": post["sha256"], "post_hashed_at": post["hashed_at"],
                "reason": "no pre-run data hash; save-time hash cannot prove the data "
                          "used by the run"}
    if pre.get("status") != "hashed":
        return {**post, "status": "unavailable", "pre_status": pre.get("status"),
                "post_sha256": post["sha256"],
                "reason": f"pre-run data hash unavailable (status: {pre.get('status')})",
                "error": pre.get("error")}
    if pre["sha256"] != post["sha256"]:
        return {"status": "unavailable", "path": post.get("path"),
                "pre_sha256": pre["sha256"], "post_sha256": post["sha256"],
                "pre_hashed_at": pre["hashed_at"], "post_hashed_at": post["hashed_at"],
                "reason": f"source data changed during execution (pre-run sha256 "
                          f"{pre['sha256']}, save-time sha256 {post['sha256']})"}
    return {**post, "sha256": pre["sha256"], "size_bytes": pre["size_bytes"],
            "pre_sha256": pre["sha256"], "post_sha256": post["sha256"],
            "pre_hashed_at": pre["hashed_at"], "post_hashed_at": post["hashed_at"],
            "note": "hashed before the run and again at save time (equal)"}


# ------------------------------------------------------------------ #
#  Code state                                                         #
# ------------------------------------------------------------------ #

_GIT_TOPLEVEL = ["git", "rev-parse", "--show-toplevel"]
_GIT_HEAD = ["git", "rev-parse", "--verify", "HEAD"]
_GIT_STATUS = ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"]
_GIT_DIFF = ["git", "diff", "HEAD", "--binary", "--no-ext-diff", "--no-textconv",
             "--no-color"]


def _git(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    """Run one read-only git command (stubbed in tests)."""
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0", "LC_ALL": "C"}
    return subprocess.run(args, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=_GIT_TIMEOUT_S, check=False)


def _run_git(args: list[str], cwd: str, errors: list) -> bytes | None:
    """stdout of a successful command, else None with the error recorded."""
    try:
        cp = _git(args, cwd)
    except Exception as e:
        errors.append(f"{' '.join(args[:2])}: {type(e).__name__}: {e}")
        return None
    if cp.returncode != 0:
        err = (cp.stderr or b"").decode(errors="replace").strip()[:200]
        errors.append(f"{' '.join(args[:2])}: exit {cp.returncode}: {err}")
        return None
    return cp.stdout or b""


def _parse_status(out: bytes) -> tuple[list[str], bool]:
    """Untracked paths and whether any tracked entry changed (porcelain v1 -z)."""
    untracked: list[str] = []
    tracked_dirty = False
    entries = out.split(b"\0")
    i = 0
    while i < len(entries):
        e = entries[i]
        i += 1
        if not e:
            continue
        xy, path = e[:2], e[3:]
        if xy == b"??":
            untracked.append(os.fsdecode(path))
            continue
        tracked_dirty = True
        if b"R" in xy or b"C" in xy:
            i += 1                       # skip the original path of a rename / copy
    return untracked, tracked_dirty


def _hash_untracked(root: str, paths: list[str], errors: list) -> dict:
    paths = sorted(paths)
    info: dict = {
        "count": len(paths),
        "paths_sha256": hashlib.sha256("\0".join(paths).encode()).hexdigest(),
        "content_sha256": None,
        "content_hashed": False,
        "reason": None,
    }
    try:
        total = 0
        for p in paths:
            st = os.lstat(os.path.join(root, p))
            if not os.path.islink(os.path.join(root, p)):
                total += st.st_size
        if total > _UNTRACKED_CAP_BYTES:
            info["reason"] = (f"untracked content {total} bytes exceeds cap "
                              f"{_UNTRACKED_CAP_BYTES} bytes")
            return info
        h = hashlib.sha256()
        for p in paths:
            full = os.path.join(root, p)
            h.update(p.encode() + b"\0")
            if os.path.islink(full):
                h.update(b"L" + os.fsencode(os.readlink(full)) + b"\0")
                continue
            h.update(b"F")
            with _open_rb(full) as fh:
                while True:
                    chunk = fh.read(_CHUNK)
                    if not chunk:
                        break
                    h.update(chunk)
            h.update(b"\0")
        info["content_sha256"] = h.hexdigest()
        info["content_hashed"] = True
    except Exception as e:
        info["reason"] = f"{type(e).__name__}: {e}"
        errors.append(f"untracked content: {type(e).__name__}: {e}")
    return info


def capture_code_state(repo_root: str) -> dict:
    """Read-only git snapshot of *repo_root* (decision F). Never raises."""
    errors: list[str] = []
    state: dict = {
        "git_available": False, "head": None, "dirty": None, "tracked_dirty": None,
        "tracked_diff_sha256": None, "untracked": None, "worktree_fingerprint": None,
        "errors": errors,
    }
    try:
        top = _run_git(_GIT_TOPLEVEL, repo_root, errors)
        if top is None:
            return state
        top_path = top.decode(errors="replace").strip()
        if os.path.realpath(top_path) != os.path.realpath(repo_root):
            errors.append(f"git toplevel {top_path!r} is not {repo_root!r}")
            return state
        state["git_available"] = True

        head = _run_git(_GIT_HEAD, repo_root, errors)
        if head is not None:
            h = head.decode(errors="replace").strip()
            if len(h) == 40 and all(c in "0123456789abcdef" for c in h):
                state["head"] = h
            else:
                errors.append(f"unexpected HEAD {h[:80]!r}")

        status = _run_git(_GIT_STATUS, repo_root, errors)
        if status is not None:
            untracked, tracked_dirty = _parse_status(status)
            state["dirty"] = bool(status.strip(b"\0"))
            state["tracked_dirty"] = tracked_dirty
            state["untracked"] = _hash_untracked(repo_root, untracked, errors)

        diff = _run_git(_GIT_DIFF, repo_root, errors)
        if diff is not None:
            state["tracked_diff_sha256"] = hashlib.sha256(diff).hexdigest()

        untracked_sha = (state["untracked"] or {}).get("content_sha256")
        if state["head"] and state["tracked_diff_sha256"] and untracked_sha:
            state["worktree_fingerprint"] = hashlib.sha256(
                f"{state['head']}\0{state['tracked_diff_sha256']}\0{untracked_sha}".encode()
            ).hexdigest()
    except Exception as e:   # defensive: capture must never break a save
        errors.append(f"{type(e).__name__}: {e}")
        logger.debug("code state capture failed", exc_info=True)
    return state


# ------------------------------------------------------------------ #
#  Reproducibility                                                    #
# ------------------------------------------------------------------ #

def reproducibility(run_type: str, request: Any, config_info: dict | None,
                    data_identity: dict | None, overrides_used: bool) -> dict:
    """Whether the run can be rebuilt from its manifest, and is deterministic."""
    reasons: list[str] = []
    rebuildable = True
    deterministic = True
    if request is None or config_info is None:
        return {"rebuildable": False, "deterministic": None,
                "reasons": ["no request/config supplied"]}
    if not config_info.get("config_complete", False):
        rebuildable = False
        reasons.append("config incomplete: " + "; ".join(
            config_info.get("incomplete_reasons") or []))
    if overrides_used:
        rebuildable = False
        reasons.append("request-scoped strategy override cannot be rebuilt from the manifest")
    di = data_identity or {}
    status = di.get("status")
    if status not in ("hashed", "dataset_ref_pinned"):
        rebuildable = False
        detail = di.get("reason") or di.get("error")
        reasons.append(f"data identity not verifiable (status: {status})"
                       + (f": {detail}" if detail else ""))

    if hasattr(request, "seed") and request.seed is None:
        deterministic = False
        reasons.append("seed is None: random draws differ between runs")
    if run_type == "bayesian":
        if getattr(request, "timeout", None) is not None:
            deterministic = False
            reasons.append("bayesian timeout set: the completed trial count depends on speed")
        if (getattr(request, "n_jobs", 1) or 1) > 1:
            deterministic = False
            reasons.append("bayesian n_jobs > 1: parallel trial order is not deterministic")
    return {"rebuildable": rebuildable, "deterministic": deterministic, "reasons": reasons}
