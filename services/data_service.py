"""DataService — single bridge between the Polars data lake and the pandas engine.

Two entry points:
    load_file(path)           — CSV/Parquet file → validated pandas DataFrame
    load_symbol(source, sym)  — Polars data lake → pandas DataFrame

Both return engine-compatible DataFrames: DatetimeIndex, float64 OHLCV columns,
sorted, unique timestamps, no NaNs.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from config import DataConfig

logger = logging.getLogger(__name__)
from models.data_requirements import DataField, infer_capabilities
from models.institutional import DatasetBundle, DatasetRef

# ── pandas validation (ported from legacy data/schema.py) ────────────

def _validate(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Validate and return a clean copy.  Never mutates the input."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Index must be DatetimeIndex, got {type(df.index).__name__}")

    missing = set(cfg.required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    for col in cfg.required_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' is not numeric (dtype={df[col].dtype})")

    df = df.copy()
    for col in cfg.required_columns:
        if df[col].dtype != "float64":
            df[col] = df[col].astype("float64")

    if not df.index.is_monotonic_increasing:
        raise ValueError("Index is not sorted in ascending order")

    # Duplicates mean an upstream bug (e.g. bar fragments from a resampler);
    # keeping one of them silently would feed the engine a partial bar (A-03).
    dupes = df.index.duplicated(keep=False)
    if dupes.any():
        raise ValueError(
            f"{int(df.index.duplicated().sum())} duplicate timestamps, "
            f"first at {df.index[dupes][0]}"
        )

    nan_counts = df[cfg.required_columns].isna().sum()
    has_nans = nan_counts[nan_counts > 0]
    if not has_nans.empty:
        raise ValueError(f"NaN values found: {has_nans.to_dict()}")

    return df


def _date_column_is_naive(col: pd.Series) -> bool:
    """True when the dates carry no timezone (they are then read as UTC).
    Mixed offsets (e.g. across a DST change) are timezone-aware: pandas raises
    or returns object dtype for them without utc=True."""
    try:
        parsed = pd.to_datetime(col)
    except ValueError:
        return False
    return isinstance(parsed.dtype, np.dtype) and parsed.dtype.kind == "M"


def _normalize(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Lowercase columns, build DatetimeIndex, sort, validate."""
    df.columns = df.columns.str.strip().str.lower()

    date_col = cfg.date_column.lower()
    if date_col in df.columns:
        naive = _date_column_is_naive(df[date_col])
        df[date_col] = pd.to_datetime(df[date_col], utc=True)
        df = df.set_index(date_col).sort_index()
        df.index.name = None
    elif isinstance(df.index, pd.DatetimeIndex):
        naive = df.index.tz is None
        df = df.sort_index()
    else:
        raise ValueError(
            f"Date column '{date_col}' not found and index is not DatetimeIndex. "
            f"Available columns: {list(df.columns)}"
        )

    out = _validate(df, cfg)
    out.attrs["naive_timestamps_assumed_utc"] = bool(naive)
    return out


def data_quality_report(df: pd.DataFrame) -> dict:
    """Data-quality counts for an engine-ready OHLCV frame (D-04).

    ohlc_inconsistent: bars violating low <= min(open, close) <= max(open, close) <= high
    non_positive_prices: bars with any OHLC price <= 0
    zero_range_bars: bars with high == low (reported only; normal on FX 1m)
    naive_timestamps_assumed_utc: the source timestamps had no timezone (CSV/lake
        dates are then read as UTC; a naive DatetimeIndex is kept as is)
    """
    o, h, lo, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    body_lo, body_hi = np.minimum(o, c), np.maximum(o, c)
    return {
        "rows": len(df),
        "ohlc_inconsistent": int(((lo > body_lo) | (body_hi > h)).sum()),
        "non_positive_prices": int(((o <= 0) | (h <= 0) | (lo <= 0) | (c <= 0)).sum()),
        "zero_range_bars": int((h == lo).sum()),
        "naive_timestamps_assumed_utc": bool(df.attrs.get("naive_timestamps_assumed_utc", False)),
    }


def _check_data_quality(df: pd.DataFrame, research_mode: bool, source: str) -> dict:
    """Research mode rejects inconsistent OHLC, non-positive prices and naive
    timestamps; legacy loads keep working but log a warning (D-04)."""
    q = data_quality_report(df)
    problems = {k: q[k] for k in ("ohlc_inconsistent", "non_positive_prices") if q[k]}
    if q["naive_timestamps_assumed_utc"]:
        problems["naive_timestamps_assumed_utc"] = True
    if problems:
        if research_mode:
            raise ValueError(
                f"Research mode: data quality check failed for {source}: {problems}"
            )
        logger.warning("Data quality issues in %s (legacy load, not rejected): %s",
                       source, problems)
    return q


# ── Polars → pandas conversion ───────────────────────────────────────

def _polars_to_engine_df(pldf: pl.DataFrame) -> pd.DataFrame:
    """Convert a Polars OHLCV DataFrame to an engine-compatible pandas DataFrame.

    Assumes the Polars frame has columns: timestamp_utc, open, high, low, close,
    volume (plus optional symbol, source, timeframe which are dropped).
    """
    pdf = pldf.to_pandas()

    if "timestamp_utc" in pdf.columns:
        pdf["timestamp_utc"] = pd.to_datetime(pdf["timestamp_utc"], utc=True)
        pdf = pdf.set_index("timestamp_utc").sort_index()
        pdf.index.name = None

    # Drop metadata columns the engine doesn't need
    for col in ("symbol", "source", "timeframe"):
        if col in pdf.columns:
            pdf = pdf.drop(columns=[col])

    # Ensure float64
    for col in ("open", "high", "low", "close", "volume"):
        if col in pdf.columns and pdf[col].dtype != "float64":
            pdf[col] = pdf[col].astype("float64")

    # Date / String columns have no time_zone attribute: naive as well.
    naive = ("timestamp_utc" in pldf.columns
             and getattr(pldf.schema["timestamp_utc"], "time_zone", None) is None)
    out = _validate(pdf, DataConfig())
    out.attrs["naive_timestamps_assumed_utc"] = bool(naive)
    return out


class DatasetRefError(ValueError):
    """A DatasetRef cannot be loaded exactly as referenced (D-03)."""


_REF_FIELDS = ("source", "symbol", "timeframe", "layer")


def _generations_like(catalog, ref) -> list[dict]:
    """Generations for the ref's source/symbol/timeframe in any layer."""
    rows = catalog._get_conn().execute(
        "SELECT layer FROM generations WHERE source = ? AND symbol = ? AND timeframe = ?",
        (ref.source, ref.symbol, ref.timeframe)).fetchall()
    return [{"layer": r[0]} for r in rows]


def _load_ref(ref: DatasetRef) -> tuple[pd.DataFrame, dict]:
    """Load exactly the catalog generation a DatasetRef names, with its lineage.

    D-03: the generation is resolved once (generation_id, or the latest
    generation with the snapshot tag for the ref's source / symbol /
    timeframe / layer), in the same catalog session that lists its
    datasets, and the lineage returned describes exactly what is loaded:

    - the generation and every dataset must match the ref's source, symbol,
      timeframe and layer;
    - every listed file must exist, and the bytes that are parsed must hash
      to the registered ``data_hash``;
    - ``start`` is inclusive; a date-only ``end`` includes that whole day.

    Any failure raises DatasetRefError; nothing is dropped or substituted.
    """
    import io
    from pathlib import Path as _Path

    from data.catalog.db import Catalog, compute_bytes_hash
    from data.query.loader import end_filter

    catalog = Catalog()
    try:
        if ref.generation_id:
            gen = catalog.get_generation(ref.generation_id)
            what = f"generation {ref.generation_id}"
        else:
            tag = None if ref.snapshot == "latest" else ref.snapshot
            gen = catalog.latest_generation(
                ref.source, ref.symbol, ref.timeframe, ref.layer, snapshot_tag=tag)
            what = (f"snapshot {ref.snapshot!r} of "
                    f"{ref.source}/{ref.symbol}/{ref.timeframe}/{ref.layer}")
        if gen is None:
            have = sorted({g["layer"] for g in _generations_like(catalog, ref)})
            hint = (f"; generations exist for layer(s) {have}: set DatasetRef.layer"
                    if have else "")
            raise DatasetRefError(f"DatasetRef: no catalog {what}{hint}")
        datasets = catalog.list_datasets(generation_id=gen["id"])
    finally:
        catalog.close()

    def _mismatch(row: dict) -> list[str]:
        return [f"{f}: ref {getattr(ref, f)!r} vs catalog {row.get(f)!r}"
                for f in _REF_FIELDS if row.get(f) != getattr(ref, f)]

    if bad := _mismatch(gen):
        raise DatasetRefError(f"DatasetRef does not match {what}: {'; '.join(bad)}")
    if not datasets:
        raise DatasetRefError(f"DatasetRef: {what} has no datasets")
    frames = []
    for ds in datasets:
        if bad := _mismatch(ds):
            raise DatasetRefError(
                f"DatasetRef: dataset {ds['partition_path']} does not match: {'; '.join(bad)}")
        path = _Path(ds["partition_path"])
        if not path.exists():
            raise DatasetRefError(f"DatasetRef: listed file missing: {path}")
        raw = path.read_bytes()
        if compute_bytes_hash(raw) != ds["data_hash"]:
            raise DatasetRefError(
                f"DatasetRef: {path} changed since it was registered (hash mismatch)")
        frames.append(raw)

    # Parsing, schema and range errors surface as DatasetRefError too (the
    # API maps ValueError to 422), never as a raw polars exception.
    try:
        pldf = pl.concat([pl.read_parquet(io.BytesIO(r)) for r in frames],
                         how="vertical_relaxed").sort("timestamp_utc")
        if ref.start:
            start = pd.to_datetime(ref.start, utc=True).to_pydatetime()
            pldf = pldf.filter(pl.col("timestamp_utc") >= start)
        if (expr := end_filter(ref.end)) is not None:
            pldf = pldf.filter(expr)
    except (pl.exceptions.PolarsError, ValueError, TypeError) as exc:
        raise DatasetRefError(f"DatasetRef: cannot load {what}: {exc}") from exc
    if pldf.is_empty():
        raise DatasetRefError(f"DatasetRef: no rows in [{ref.start}, {ref.end}] for {what}")
    lineage = {"dataset_ref": ref.to_dict(), "generation": gen, "datasets": datasets,
               "hashes_verified": True}
    return _polars_to_engine_df(pldf), lineage


# ── Public API ────────────────────────────────────────────────────────

def load_file(path: str | Path, cfg: DataConfig | None = None) -> pd.DataFrame:
    """Load a CSV, Parquet, or data lake URI into a validated engine-compatible DataFrame.

    Supports three formats:
        load_file("data/sample.csv")                    # CSV file
        load_file("data/output.parquet")                # Parquet file
        load_file("lake://dukascopy/EURUSD/1h")         # Data lake query

    Lake URIs support optional date range via query parameters:
        load_file("lake://dukascopy/EURUSD/4h?start=2024-01-01&end=2024-06-30")

    Drop-in replacement for the legacy CSVLoader(path).load() pattern.
    """
    path_str = str(path)

    # Data lake URI: lake://source/symbol/timeframe[?start=...&end=...]
    if path_str.startswith("lake://"):
        from urllib.parse import parse_qs, urlparse

        parsed = urlparse(path_str)
        # parsed.netloc = source, parsed.path = /symbol/timeframe
        source = parsed.netloc
        path_parts = [p for p in parsed.path.split("/") if p]
        if not path_parts:
            raise ValueError(
                f"Invalid lake URI: {path_str}  (expected lake://source/symbol[/timeframe])"
            )
        symbol = path_parts[0]
        timeframe = path_parts[1] if len(path_parts) > 1 else "1m"

        qs = parse_qs(parsed.query)
        start = qs.get("start", [None])[0]
        end = qs.get("end", [None])[0]

        return load_symbol(source, symbol, timeframe, start=start, end=end)

    cfg = cfg or DataConfig()
    p = Path(path)

    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")

    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)

    return _normalize(df, cfg)


def load_bundle(
    path: str | Path | None = None,
    *,
    dataset_ref: DatasetRef | dict | None = None,
    research_mode: bool = False,
    cfg: DataConfig | None = None,
) -> DatasetBundle:
    """Load data plus lineage metadata.

    Legacy ``path`` loads are supported but marked unsafe. Research mode
    requires an immutable DatasetRef so approval cannot be granted from an
    unversioned file path.
    """
    ref = DatasetRef.from_dict(dataset_ref)
    if research_mode and ref is None:
        raise ValueError("research_mode requires dataset_ref with generation_id or snapshot")

    if ref is not None:
        # D-03: data and lineage come from one resolution; any mismatch,
        # missing file or hash difference raises (both modes).
        df, lineage = _load_ref(ref)
        status = "verified"
        quality = _check_data_quality(df, research_mode, f"dataset_ref {ref.to_dict()}")
        caps = infer_capabilities(df, source=ref.source, symbol=ref.symbol)
        lineage = {**lineage, "data_capabilities": caps.to_dict()}
        return DatasetBundle(df, ref=ref, lineage_status=status, dataset_lineage=lineage,
                             data_quality=quality, capabilities=caps)

    if path is None:
        raise ValueError("Either path or dataset_ref is required")

    df = load_file(path, cfg=cfg)
    source, symbol = _lake_provenance(str(path))
    caps = infer_capabilities(df, source=source, symbol=symbol)
    return DatasetBundle(
        df,
        ref=None,
        lineage_status="unsafe_legacy_path",
        dataset_lineage={"data_path": str(path), "data_capabilities": caps.to_dict()},
        data_quality=_check_data_quality(df, research_mode, str(path)),
        capabilities=caps,
    )


def capabilities_for_path(path: str | Path):
    """Data capabilities of a legacy path, as load_bundle would record them.

    Provenance that already rules traded volume out (an FX source or symbol)
    decides without loading the data.
    """
    source, symbol = _lake_provenance(str(path))
    empty = pd.DataFrame({"volume": [1.0]})  # provenance-only probe
    caps = infer_capabilities(empty, source=source, symbol=symbol)
    if (source or symbol) and not caps.has(DataField.TRADED_VOLUME):
        return caps
    return infer_capabilities(load_file(path), source=source, symbol=symbol)


def _lake_provenance(path_str: str) -> tuple[str | None, str | None]:
    """(source, symbol) of a lake:// URI; (None, None) for a plain file."""
    if not path_str.startswith("lake://"):
        return None, None
    from urllib.parse import urlparse

    parsed = urlparse(path_str)
    parts = [p for p in parsed.path.split("/") if p]
    return parsed.netloc or None, (parts[0] if parts else None)


def load_symbol(
    source: str,
    symbol: str,
    timeframe: str = "1m",
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Load from the Polars data lake, return an engine-compatible pandas DataFrame.

    This is the ONE Polars→pandas conversion point.

    For timeframes other than 1m, uses load_timeframe() which resamples
    from 1m data on the fly (with gold-layer caching). This means you only
    need 1m data in the lake — all higher timeframes are derived automatically.

    Parameters
    ----------
    source : str
        Data source (e.g. "dukascopy", "histdata").
    symbol : str
        Instrument symbol (e.g. "EURUSD").
    timeframe : str
        Bar size (default "1m").
    start, end : str, optional
        ISO date strings for range filtering.
    """
    from data.research.multi_timeframe import load_timeframe as _load_tf

    pldf = _load_tf(source, symbol, timeframe, start=start, end=end)

    if pldf.is_empty():
        raise ValueError(
            f"No data found for {source}/{symbol}/{timeframe}"
            + (f" [{start} → {end}]" if start else "")
        )

    return _polars_to_engine_df(pldf)
