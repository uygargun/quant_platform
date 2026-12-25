"""Cached data-lake queries shared by the sidebar and pages.

The lake inventory and per-symbol bounds are hit on every Streamlit rerun
by multiple components; caching them here keeps reruns from rescanning
Parquet partitions. TTL keeps the UI eventually consistent with new
ingestions without a manual refresh.
"""
from __future__ import annotations

import streamlit as st

_TTL_SECONDS = 300


@st.cache_data(ttl=_TTL_SECONDS, show_spinner=False)
def lake_inventory():
    """Return the full lake inventory as a Polars DataFrame."""
    from data.query.loader import list_available

    return list_available()


@st.cache_data(ttl=_TTL_SECONDS, show_spinner=False)
def data_capabilities(data_path: str):
    """DataCapabilities of the selected data (A-new-1), or None if unknown."""
    from services.data_service import capabilities_for_path

    try:
        return capabilities_for_path(data_path)
    except Exception:  # noqa: BLE001 - unreadable data is reported by the run itself
        return None


@st.cache_data(ttl=_TTL_SECONDS, show_spinner=False)
def symbol_bounds(source: str, symbol: str) -> tuple:
    """Return (min_ts, max_ts) of 1m data for a symbol, or (None, None)."""
    import polars as pl

    from data.query.loader import scan_symbol

    bounds = (
        scan_symbol(source, symbol, "1m")
        .select(
            pl.col("timestamp_utc").min().alias("ts_min"),
            pl.col("timestamp_utc").max().alias("ts_max"),
        )
        .collect()
    )
    return bounds["ts_min"][0], bounds["ts_max"][0]
