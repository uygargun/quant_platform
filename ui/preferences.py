"""Persistent user preferences for the dashboard.

Saves last-used sidebar settings to a JSON file so they survive across
sessions. ``load_preferences()`` is read once per session by the sidebar
and applied as widget defaults; ``save_preferences()`` writes only when
the values actually changed (not on every rerun).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)

_PREFS_PATH = Path(".streamlit_prefs.json")

# Last-written prefs (process-wide) — skip disk writes when unchanged.
_last_saved: dict | None = None


def _prefs_from_ctx(ctx: dict) -> dict:
    return {
        "strategy_name": ctx.get("strategy_name"),
        "capital": ctx.get("capital"),
        "commission": ctx.get("commission"),
        "slippage": ctx.get("slippage"),
        "position_mode": ctx.get("position_mode"),
        "cost_model_type": ctx.get("cost_model_type"),
        "risk_free_rate": ctx.get("risk_free_rate"),
        "close_on_end": ctx.get("close_on_end"),
        "compute_regimes": ctx.get("compute_regimes"),
        "periods_per_year": ctx.get("periods_per_year"),
    }


def save_preferences(ctx: dict) -> None:
    """Persist current sidebar context to disk if it changed."""
    global _last_saved
    prefs = _prefs_from_ctx(ctx)
    if prefs == _last_saved:
        return
    try:
        _PREFS_PATH.write_text(json.dumps(prefs, indent=2, default=str))
        _last_saved = prefs
    except Exception:
        log.debug("Failed to save preferences", exc_info=True)


def load_preferences() -> dict:
    """Load saved preferences from disk. Returns empty dict on failure."""
    if not _PREFS_PATH.exists():
        return {}
    try:
        prefs = json.loads(_PREFS_PATH.read_text())
        return prefs if isinstance(prefs, dict) else {}
    except Exception:
        log.debug("Failed to load preferences", exc_info=True)
        return {}
