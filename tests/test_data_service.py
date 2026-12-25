"""Tests for services.data_service — file loading, validation, and Polars→pandas bridge."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import polars as pl
import pytest

from config import DataConfig
from services.data_service import (
    _polars_to_engine_df,
    _validate,
    data_quality_report,
    load_bundle,
    load_file,
)

SAMPLE_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "sample.csv")


# ── load_file (CSV) ─────────────────────────────────────────────────

class TestLoadFileCSV:
    def test_returns_valid_df(self):
        df = load_file(SAMPLE_CSV)
        assert isinstance(df.index, pd.DatetimeIndex)
        for col in ("open", "high", "low", "close", "volume"):
            assert col in df.columns
            assert df[col].dtype == np.float64
        assert len(df) == 10

    def test_columns_are_lowercase(self):
        df = load_file(SAMPLE_CSV)
        for col in df.columns:
            assert col == col.lower()

    def test_index_sorted(self):
        df = load_file(SAMPLE_CSV)
        assert df.index.is_monotonic_increasing

    def test_bad_date_column(self):
        cfg = DataConfig(date_column="nonexistent")
        with pytest.raises(ValueError, match="not found"):
            load_file(SAMPLE_CSV, cfg=cfg)

    def test_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            load_file("/tmp/does_not_exist_xyz.csv")


# ── load_file (lake:// URI) ─────────────────────────────────────────

class TestLoadFileLakeURI:
    def test_invalid_uri_raises(self):
        with pytest.raises(ValueError, match="Invalid lake URI"):
            load_file("lake://only_source")

    def test_delegates_to_load_symbol(self, tmp_path, monkeypatch):
        """lake:// URIs should call load_symbol internally."""
        import services.data_service as ds

        called_with = {}
        def fake_load_symbol(source, symbol, timeframe="1m", **kw):
            called_with.update(source=source, symbol=symbol, timeframe=timeframe)
            # Return a minimal valid DataFrame
            idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
            return pd.DataFrame(
                {"open": [1.0]*3, "high": [2.0]*3, "low": [0.5]*3,
                 "close": [1.5]*3, "volume": [100.0]*3},
                index=idx,
            )

        monkeypatch.setattr(ds, "load_symbol", fake_load_symbol)
        df = load_file("lake://dukascopy/EURUSD/1h")
        assert called_with == {"source": "dukascopy", "symbol": "EURUSD", "timeframe": "1h"}
        assert len(df) == 3

    def test_defaults_to_1m_timeframe(self, monkeypatch):
        import services.data_service as ds

        called_with = {}
        def fake_load_symbol(source, symbol, timeframe="1m", **kw):
            called_with["timeframe"] = timeframe
            idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
            return pd.DataFrame(
                {"open": [1.0]*3, "high": [2.0]*3, "low": [0.5]*3,
                 "close": [1.5]*3, "volume": [100.0]*3},
                index=idx,
            )

        monkeypatch.setattr(ds, "load_symbol", fake_load_symbol)
        load_file("lake://dukascopy/EURUSD")
        assert called_with["timeframe"] == "1m"

    def test_date_range_query_params(self, monkeypatch):
        """lake:// URIs with ?start=...&end=... should pass dates to load_symbol."""
        import services.data_service as ds

        called_with = {}
        def fake_load_symbol(source, symbol, timeframe="1m", start=None, end=None):
            called_with.update(
                source=source, symbol=symbol, timeframe=timeframe,
                start=start, end=end,
            )
            idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
            return pd.DataFrame(
                {"open": [1.0]*3, "high": [2.0]*3, "low": [0.5]*3,
                 "close": [1.5]*3, "volume": [100.0]*3},
                index=idx,
            )

        monkeypatch.setattr(ds, "load_symbol", fake_load_symbol)
        load_file("lake://dukascopy/EURUSD/4h?start=2024-01-01&end=2024-06-30")
        assert called_with["source"] == "dukascopy"
        assert called_with["symbol"] == "EURUSD"
        assert called_with["timeframe"] == "4h"
        assert called_with["start"] == "2024-01-01"
        assert called_with["end"] == "2024-06-30"

    def test_no_query_params_passes_none(self, monkeypatch):
        """lake:// URIs without query params should pass start=None, end=None."""
        import services.data_service as ds

        called_with = {}
        def fake_load_symbol(source, symbol, timeframe="1m", start=None, end=None):
            called_with.update(start=start, end=end)
            idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
            return pd.DataFrame(
                {"open": [1.0]*3, "high": [2.0]*3, "low": [0.5]*3,
                 "close": [1.5]*3, "volume": [100.0]*3},
                index=idx,
            )

        monkeypatch.setattr(ds, "load_symbol", fake_load_symbol)
        load_file("lake://dukascopy/EURUSD/1h")
        assert called_with["start"] is None
        assert called_with["end"] is None


# ── load_file (Parquet) ─────────────────────────────────────────────

class TestLoadFileParquet:
    def test_reads_parquet(self, tmp_path):
        idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
        df = pd.DataFrame(
            {"open": [1.0]*5, "high": [2.0]*5, "low": [0.5]*5,
             "close": [1.5]*5, "volume": [100.0]*5},
            index=idx,
        )
        df.index.name = "date"
        path = tmp_path / "test.parquet"
        df.to_parquet(path)

        result = load_file(str(path))
        assert isinstance(result.index, pd.DatetimeIndex)
        assert len(result) == 5


# ── _validate ────────────────────────────────────────────────────────

class TestValidate:
    def _make_ohlcv(self, n=10):
        idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
        rng = np.random.default_rng(42)
        close = 100 + rng.standard_normal(n).cumsum()
        return pd.DataFrame(
            {"open": close + rng.uniform(-1, 1, n),
             "high": close + abs(rng.standard_normal(n)),
             "low": close - abs(rng.standard_normal(n)),
             "close": close, "volume": rng.uniform(100, 1000, n)},
            index=idx,
        )

    def test_valid_passes(self):
        df = self._make_ohlcv()
        result = _validate(df, DataConfig())
        assert result["close"].dtype == np.float64

    def test_non_datetime_index_raises(self):
        df = self._make_ohlcv()
        df.index = range(len(df))
        with pytest.raises(ValueError, match="DatetimeIndex"):
            _validate(df, DataConfig())

    def test_unsorted_raises(self):
        df = self._make_ohlcv()
        df = df.iloc[::-1]
        with pytest.raises(ValueError, match="not sorted"):
            _validate(df, DataConfig())

    def test_duplicate_timestamps_raise(self):
        """A-03: duplicate timestamps must fail at the engine boundary. They mean
        an upstream bug (e.g. a resampler emitting bar fragments); silently
        keeping the last row hid it and fed the engine a partial bar.
        (Previously this test asserted the duplicate was dropped.)"""
        df = self._make_ohlcv()
        df = pd.concat([df, df.iloc[[0]]]).sort_index()
        with pytest.raises(ValueError, match="duplicate timestamps"):
            _validate(df, DataConfig())

    def test_missing_column_raises(self):
        df = self._make_ohlcv().drop(columns=["volume"])
        with pytest.raises(ValueError, match="Missing"):
            _validate(df, DataConfig())

    def test_nan_raises(self):
        df = self._make_ohlcv()
        df.iloc[3, df.columns.get_loc("close")] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            _validate(df, DataConfig())

    def test_does_not_mutate_input(self):
        df = self._make_ohlcv()
        original = df.copy()
        _validate(df, DataConfig())
        pd.testing.assert_frame_equal(df, original, check_dtype=False)


# ── _polars_to_engine_df ────────────────────────────────────────────

class TestPolarsToEngineDF:
    def test_converts_to_pandas(self):
        pldf = pl.DataFrame({
            "symbol": ["EURUSD"] * 5,
            "timestamp_utc": pl.datetime_range(
                start=pl.datetime(2024, 1, 1),
                end=pl.datetime(2024, 1, 1, 0, 4),
                interval="1m",
                eager=True,
            ).dt.replace_time_zone("UTC"),
            "open": [1.1]*5, "high": [1.2]*5,
            "low": [1.0]*5, "close": [1.15]*5,
            "volume": [100.0]*5,
            "source": ["test"]*5,
            "timeframe": ["1m"]*5,
        })
        pdf = _polars_to_engine_df(pldf)

        assert isinstance(pdf, pd.DataFrame)
        assert isinstance(pdf.index, pd.DatetimeIndex)
        assert len(pdf) == 5
        # metadata columns dropped
        assert "symbol" not in pdf.columns
        assert "source" not in pdf.columns
        assert "timeframe" not in pdf.columns
        # OHLCV columns present as float64
        for col in ("open", "high", "low", "close", "volume"):
            assert col in pdf.columns
            assert pdf[col].dtype == np.float64

    def test_sorted_by_timestamp(self):
        ts = pl.datetime_range(
            start=pl.datetime(2024, 1, 1),
            end=pl.datetime(2024, 1, 1, 0, 4),
            interval="1m",
            eager=True,
        ).dt.replace_time_zone("UTC")
        # Reverse order to test that output is sorted
        pldf = pl.DataFrame({
            "timestamp_utc": ts.reverse(),
            "open": [1.0]*5, "high": [1.0]*5,
            "low": [1.0]*5, "close": [1.0]*5,
            "volume": [1.0]*5,
        })
        pdf = _polars_to_engine_df(pldf)
        assert pdf.index.is_monotonic_increasing


# ── D-04: data-quality report and research-mode gate ────────────────

def _quality_frame():
    """r0 clean; r1 low 100.2 > open 100 (inconsistent); r2 high 100.4 < close
    100.5 (inconsistent); r3 o=h=l=c=100 (zero-range, consistent); r4 open -1,
    low -2 (non-positive, but low <= min(o, c) <= max(o, c) <= high holds).
    Expected: 2 inconsistent, 1 non-positive, 1 zero-range."""
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    return pd.DataFrame({
        "open":  [100.0, 100.0, 100.0, 100.0, -1.0],
        "high":  [101.0, 101.0, 100.4, 100.0, 1.0],
        "low":   [99.0, 100.2, 99.0, 100.0, -2.0],
        "close": [100.5, 100.5, 100.5, 100.0, 0.5],
        "volume": [1.0] * 5,
    }, index=idx)


class TestDataQuality:
    def test_report_counts_hand_derived(self):
        q = data_quality_report(_quality_frame())
        assert q == {"rows": 5, "ohlc_inconsistent": 2, "non_positive_prices": 1,
                     "zero_range_bars": 1, "naive_timestamps_assumed_utc": False}

    def test_naive_csv_timestamps_are_flagged(self, tmp_path):
        """Naive CSV times are still read as UTC (legacy), but the report says so."""
        df = _quality_frame().iloc[:1].copy()
        naive = df.reset_index(names="Date")
        naive["Date"] = naive["Date"].dt.tz_localize(None)
        naive.to_csv(tmp_path / "naive.csv", index=False)
        df.reset_index(names="Date").to_csv(tmp_path / "aware.csv", index=False)
        key = "naive_timestamps_assumed_utc"
        assert data_quality_report(load_file(tmp_path / "naive.csv"))[key] is True
        assert data_quality_report(load_file(tmp_path / "aware.csv"))[key] is False

    def test_mixed_dst_offsets_still_load_and_are_not_naive(self, tmp_path):
        """+01:00 then +02:00 (a DST change) is timezone-aware: it loads as UTC
        00:00 and 01:00 exactly as before D-04, and is not flagged naive."""
        base = _quality_frame().iloc[:2].reset_index(drop=True)
        base.insert(0, "Date", ["2024-03-31 01:00:00+01:00", "2024-03-31 03:00:00+02:00"])
        base.to_csv(tmp_path / "dst.csv", index=False)
        df = load_file(tmp_path / "dst.csv")
        assert list(df.index) == [pd.Timestamp("2024-03-31 00:00", tz="UTC"),
                                  pd.Timestamp("2024-03-31 01:00", tz="UTC")]
        assert data_quality_report(df)["naive_timestamps_assumed_utc"] is False

    @pytest.mark.parametrize("ts", [
        pl.Series("timestamp_utc", [pd.Timestamp("2024-01-01").date()]),
        pl.Series("timestamp_utc", ["2024-01-01"]),
    ], ids=["Date", "String"])
    def test_non_datetime_lake_column_still_converts(self, ts):
        """A Date/String timestamp column has no time_zone attribute; it must
        convert (as before D-04) and count as naive."""
        pldf = pl.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0],
                             "close": [1.0], "volume": [0.0]}).with_columns(ts)
        out = _polars_to_engine_df(pldf)
        assert out.attrs["naive_timestamps_assumed_utc"] is True

    def test_legacy_bundle_loads_and_reports(self, tmp_path, caplog):
        """Legacy (path) loads keep working but carry the report and warn."""
        _quality_frame().reset_index(names="Date").to_csv(tmp_path / "bad.csv", index=False)
        with caplog.at_level("WARNING"):
            b = load_bundle(tmp_path / "bad.csv")
        assert len(b.data) == 5
        assert b.data_quality["ohlc_inconsistent"] == 2
        assert b.data_quality["non_positive_prices"] == 1
        assert "data quality" in caplog.text.lower()

    @pytest.mark.parametrize("problem", ["ohlc", "non_positive", "naive"])
    def test_research_mode_rejects(self, monkeypatch, problem):
        """Research mode (verified DatasetRef) must refuse inconsistent OHLC,
        non-positive prices and naive timestamps assumed UTC."""
        import services.data_service as ds

        df = _quality_frame().iloc[:1].copy()
        if problem == "ohlc":
            df = _quality_frame().iloc[:2].copy()
        elif problem == "non_positive":
            df = _quality_frame().iloc[[0, 4]].copy()
        else:
            df.attrs["naive_timestamps_assumed_utc"] = True
        # D-03: data and lineage now come from one loader, _load_ref.
        monkeypatch.setattr(ds, "_load_ref", lambda ref: (df, {"generation": {"id": "g"}}))
        ref = {"source": "s", "symbol": "X", "timeframe": "1d", "layer": "gold",
               "snapshot": "latest"}   # B9c: layer is required
        with pytest.raises(ValueError, match="data quality"):
            load_bundle(dataset_ref=ref, research_mode=True)

    def test_research_mode_accepts_clean_data(self, monkeypatch):
        import services.data_service as ds

        df = _quality_frame().iloc[[0, 3]].copy()  # clean + zero-range (allowed)
        # D-03: data and lineage now come from one loader, _load_ref.
        monkeypatch.setattr(ds, "_load_ref", lambda ref: (df, {"generation": {"id": "g"}}))
        ref = {"source": "s", "symbol": "X", "timeframe": "1d", "layer": "gold",
               "snapshot": "latest"}   # B9c: layer is required
        b = load_bundle(dataset_ref=ref, research_mode=True)
        assert b.lineage_status == "verified"
        assert b.data_quality["zero_range_bars"] == 1

    def test_lake_frame_without_timezone_is_flagged(self):
        pldf = pl.DataFrame({
            "timestamp_utc": [pd.Timestamp("2024-01-01").to_pydatetime()],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [0.0],
        })
        assert _polars_to_engine_df(pldf).attrs.get("naive_timestamps_assumed_utc") is True


# ── Batch B9a: D-03 DatasetRef loads exactly what its lineage names ──

from datetime import UTC as _UTC  # noqa: E402
from datetime import datetime as _dt  # noqa: E402
from datetime import timedelta as _td  # noqa: E402


def _minute_bars(start, n, base=100.0):
    ts = [start + _td(minutes=i) for i in range(n)]
    c = [base + 0.01 * i for i in range(n)]
    return pl.DataFrame({"timestamp_utc": ts, "open": c, "high": [x + 0.5 for x in c],
                         "low": [x - 0.5 for x in c], "close": c, "volume": [1.0] * n},
                        schema_overrides={"timestamp_utc": pl.Datetime("us", "UTC")})


@pytest.fixture
def ref_catalog(tmp_path, monkeypatch):
    """A private catalog with one 1m/silver generation: two days of minute
    bars (2024-06-30 00:00 .. 2024-07-01 23:59) in two registered files."""
    from config.platform import platform_settings
    from data.catalog.db import Catalog, compute_file_hash
    monkeypatch.setattr(platform_settings, "catalog_db", tmp_path / "catalog.db")
    cat = Catalog()
    gen = cat.create_generation("t", "EURUSD", "1m", "silver")
    files = []
    for k, day in enumerate((_dt(2024, 6, 30, tzinfo=_UTC), _dt(2024, 7, 1, tzinfo=_UTC))):
        f = tmp_path / f"d{k}.parquet"
        _minute_bars(day, 1440, base=100.0 + 20 * k).write_parquet(f)
        cat.register_dataset("t", "EURUSD", "1m", "silver", str(f), 1440, None, None,
                             compute_file_hash(f), gen)
        files.append(f)
    cat.close()
    return gen, files


def _ref(gen, **kw):
    return {"source": "t", "symbol": "EURUSD", "timeframe": "1m", "layer": "silver",
            "generation_id": gen, **kw}


class TestDatasetRefLoad:
    def test_exact_generation_loads_and_is_verified(self, ref_catalog):
        gen, files = ref_catalog
        b = load_bundle(dataset_ref=_ref(gen), research_mode=True)
        assert len(b.data) == 2880 and b.lineage_status == "verified"
        lin = b.dataset_lineage
        assert lin["generation"]["id"] == gen and lin["hashes_verified"] is True
        assert sorted(d["partition_path"] for d in lin["datasets"]) == sorted(map(str, files))

    @pytest.mark.parametrize("override", [{"timeframe": "1h"}, {"layer": "gold"},
                                          {"symbol": "GBPUSD"}, {"source": "other"}])
    def test_ref_must_match_the_generation(self, ref_catalog, override):
        """D-03: a ref saying 1h (or gold, another symbol / source) for a 1m
        silver generation is refused; old code loaded the 1m bars and called
        them verified."""
        from services.data_service import DatasetRefError
        gen, _ = ref_catalog
        with pytest.raises(DatasetRefError, match="does not match"):
            load_bundle(dataset_ref=_ref(gen, **override))

    @pytest.mark.parametrize("research_mode", [False, True])
    def test_changed_file_is_refused(self, ref_catalog, research_mode):
        """D-03: a file rewritten after registration (prices x2, consistent
        OHLC) no longer hashes to data_hash -> refused (old: loaded, status
        verified)."""
        from services.data_service import DatasetRefError
        gen, files = ref_catalog
        d = pl.read_parquet(files[0])
        d.with_columns([pl.col(c) * 2 for c in ("open", "high", "low", "close")]
                       ).write_parquet(files[0])
        with pytest.raises(DatasetRefError, match="hash mismatch"):
            load_bundle(dataset_ref=_ref(gen), research_mode=research_mode)

    def test_missing_file_is_refused(self, ref_catalog):
        """D-03: old code silently skipped a listed file that no longer existed."""
        from services.data_service import DatasetRefError
        gen, files = ref_catalog
        files[1].unlink()
        with pytest.raises(DatasetRefError, match="missing"):
            load_bundle(dataset_ref=_ref(gen))

    def test_date_only_end_includes_the_whole_day(self, ref_catalog):
        """User decision 2026-12-21: end '2024-06-30' = all of 2024-06-30
        (1440 minute bars, last 23:59); old: <= 00:00 -> 1 bar. An end with a
        time is inclusive as given: 00:00..12:00 = 721 bars."""
        gen, _ = ref_catalog
        b = load_bundle(dataset_ref=_ref(gen, end="2024-06-30"))
        assert len(b.data) == 1440
        assert b.data.index[-1] == pd.Timestamp("2024-06-30 23:59", tz="UTC")
        b = load_bundle(dataset_ref=_ref(gen, end="2024-06-30T12:00:00"))
        assert len(b.data) == 721
        b = load_bundle(dataset_ref=_ref(gen, start="2024-07-01", end="2024-07-01"))
        assert len(b.data) == 1440

    def test_snapshot_uses_the_refs_layer_and_its_generation(self, ref_catalog, tmp_path):
        """D-03: for a snapshot ref, the lineage generation and the loaded
        files are the same (old: lineage looked up ref.layer while the data
        came from a layer derived from the timeframe)."""
        from data.catalog.db import Catalog, compute_file_hash
        from services.data_service import DatasetRefError
        cat = Catalog()
        gold = cat.create_generation("t", "EURUSD", "1h", "gold", snapshot_tag="s1")
        f = tmp_path / "h.parquet"
        hours = _minute_bars(_dt(2024, 6, 30, tzinfo=_UTC), 48).with_columns(
            pl.datetime_range(_dt(2024, 6, 30, tzinfo=_UTC), _dt(2024, 7, 1, 23, tzinfo=_UTC),
                              "1h", eager=True).alias("timestamp_utc"))
        hours.write_parquet(f)
        cat.register_dataset("t", "EURUSD", "1h", "gold", str(f), 48, None, None,
                             compute_file_hash(f), gold)
        cat.close()
        ref = {"source": "t", "symbol": "EURUSD", "timeframe": "1h", "snapshot": "s1"}
        # B9c: the ref names its layer; a different layer is never substituted.
        with pytest.raises(DatasetRefError, match="no catalog snapshot"):
            load_bundle(dataset_ref={**ref, "layer": "silver"})
        b = load_bundle(dataset_ref={**ref, "layer": "gold"})
        assert b.dataset_lineage["generation"]["id"] == gold and len(b.data) == 48


def test_lake_date_only_end_includes_the_whole_day(tmp_path):
    """User decision 2026-12-21: the same rule for lake loads
    (load_timeframe / lake:// URIs): end '2024-03-15' on 1m data keeps the
    whole day (old: only 00:00)."""
    from data.research.multi_timeframe import load_timeframe
    d = tmp_path / "source=test" / "symbol=EURUSD" / "timeframe=1m" / "year=2024"
    d.mkdir(parents=True)
    _minute_bars(_dt(2024, 3, 15, tzinfo=_UTC), 2 * 1440).write_parquet(d / "03.parquet")
    out = load_timeframe("test", "EURUSD", "1m", end="2024-03-15", raw_dir=tmp_path)
    assert out.height == 1440
    out = load_timeframe("test", "EURUSD", "1m", end="2024-03-15T06:00:00", raw_dir=tmp_path)
    assert out.height == 361


def test_end_filter_rule():
    from datetime import date

    from data.query.loader import end_filter
    df = pl.DataFrame({"timestamp_utc": [_dt(2024, 6, 30, 23, 59, tzinfo=_UTC),
                                         _dt(2024, 7, 1, tzinfo=_UTC)]})
    assert df.filter(end_filter("2024-06-30")).height == 1
    assert df.filter(end_filter(date(2024, 6, 30))).height == 1
    assert df.filter(end_filter("2024-07-01T00:00:00")).height == 2   # a time: inclusive
    assert end_filter(None) is None


# ── B9a review conditions ────────────────────────────────────────────

class TestDatasetRefLoadConditions:
    def test_superseded_generation_is_refused(self, ref_catalog):
        """A partition re-registered under a newer generation (catalog upsert
        moves the row) leaves the old generation without datasets: its bytes
        no longer exist, so loading it raises."""
        from data.catalog.db import Catalog, compute_file_hash
        from services.data_service import DatasetRefError
        gen, files = ref_catalog
        cat = Catalog()
        g2 = cat.create_generation("t", "EURUSD", "1m", "silver")
        for f in files:
            cat.register_dataset("t", "EURUSD", "1m", "silver", str(f), 1440, None, None,
                                 compute_file_hash(f), g2)
        cat.close()
        with pytest.raises(DatasetRefError, match="has no datasets"):
            load_bundle(dataset_ref=_ref(gen))
        assert len(load_bundle(dataset_ref=_ref(g2)).data) == 2880

    def test_hash_covers_the_parsed_bytes(self, ref_catalog, monkeypatch):
        """No check-then-read race: the file is overwritten right after it is
        read; the load returns the hashed bytes (close 100), and the next
        load refuses the changed file."""
        from pathlib import Path

        from services.data_service import DatasetRefError
        gen, files = ref_catalog
        real = Path.read_bytes
        swapped = []

        def read_then_swap(self):
            data = real(self)
            if self == files[0] and not swapped:
                d = pl.read_parquet(self)
                d.with_columns([pl.col(c) + 899 for c in ("open", "high", "low", "close")]
                               ).write_parquet(self)
                swapped.append(True)
            return data

        monkeypatch.setattr(Path, "read_bytes", read_then_swap)
        b = load_bundle(dataset_ref=_ref(gen))
        assert b.data["close"].iloc[0] == pytest.approx(100.0)
        with pytest.raises(DatasetRefError, match="hash mismatch"):
            load_bundle(dataset_ref=_ref(gen))

    def test_parse_errors_are_dataset_ref_errors(self, ref_catalog):
        """Condition 1: a partition whose timestamps are naive cannot be
        combined with UTC partitions; that surfaces as DatasetRefError (a
        ValueError -> HTTP 422), not a raw polars error."""
        from data.catalog.db import Catalog, compute_file_hash
        from services.data_service import DatasetRefError
        gen, files = ref_catalog
        d = pl.read_parquet(files[1]).with_columns(
            pl.col("timestamp_utc").dt.replace_time_zone(None))
        d.write_parquet(files[1])
        cat = Catalog()
        cat.register_dataset("t", "EURUSD", "1m", "silver", str(files[1]), 1440, None, None,
                             compute_file_hash(files[1]), gen)
        cat.close()
        with pytest.raises(DatasetRefError, match="cannot load"):
            load_bundle(dataset_ref=_ref(gen, start="2024-06-30"))

    def test_missing_layer_error_names_the_layers_that_exist(self, ref_catalog):
        """A silver ref for a timeframe that only has gold generations says
        which layers exist, instead of a bare 'not found'. (B9c: the layer
        is now explicit; this used the old silver default.)"""
        from data.catalog.db import Catalog
        from services.data_service import DatasetRefError
        cat = Catalog()
        cat.create_generation("t", "EURUSD", "1h", "gold", snapshot_tag="s")
        cat.close()
        with pytest.raises(DatasetRefError, match=r"layer\(s\) \['gold'\]"):
            load_bundle(dataset_ref={"source": "t", "symbol": "EURUSD", "timeframe": "1h",
                                     "layer": "silver", "snapshot": "s"})


@pytest.mark.parametrize("end,rows", [
    ("2024-06-30", 1), (" 2024-06-30 ", 1), ("20240630", 1),            # date-only: whole day
    (" 2024-06-30T23:59:00 ", 1), ("2024-07-01T00:00:00", 2),          # timed: inclusive, stripped
    ("2024-07-01T02:00:00+02:00", 2), ("2024-07-01T01:59:00+02:00", 1),  # aware -> UTC
])
def test_end_filter_strings(end, rows):
    from data.query.loader import end_filter
    df = pl.DataFrame({"timestamp_utc": [_dt(2024, 6, 30, 23, 59, tzinfo=_UTC),
                                         _dt(2024, 7, 1, tzinfo=_UTC)]})
    assert df.filter(end_filter(end)).height == rows


def test_end_filter_objects_and_errors():
    """A datetime / pd.Timestamp always carries a time (inclusive as given,
    even midnight); a date is date-only; other types raise ValueError."""
    from data.query.loader import end_filter
    df = pl.DataFrame({"timestamp_utc": [_dt(2024, 6, 30, tzinfo=_UTC),
                                         _dt(2024, 6, 30, 12, tzinfo=_UTC)]})
    assert df.filter(end_filter(pd.Timestamp("2024-06-30"))).height == 1
    assert df.filter(end_filter(_dt(2024, 6, 30))).height == 1
    assert end_filter("") is None and end_filter("   ") is None
    for bad in (np.datetime64("2024-06-30"), 20240630, "2024/06/30"):
        with pytest.raises(ValueError):
            end_filter(bad)


@pytest.fixture
def minute_lake(tmp_path):
    raw = tmp_path / "raw"
    d = raw / "source=test" / "symbol=EURUSD" / "timeframe=1m" / "year=2024"
    d.mkdir(parents=True)
    _minute_bars(_dt(2024, 3, 15, tzinfo=_UTC), 2 * 1440).with_columns(
        source=pl.lit("test"), symbol=pl.lit("EURUSD")).write_parquet(d / "03.parquet")
    return raw, tmp_path / "gold"


def test_load_range_explicit_midnight_is_a_time(minute_lake):
    """User decision 2026-12-21: only a date-only end means the whole day.
    '2024-03-15T00:00:00' carries a time -> inclusive as given: 1 row
    (old load_range extended any midnight string to end of day: 1440)."""
    from data.query.loader import load_range
    raw, _ = minute_lake
    assert load_range("test", "EURUSD", "2024-03-15", "2024-03-15T00:00:00",
                      base_dir=raw).height == 1
    assert load_range("test", "EURUSD", "2024-03-15", "2024-03-15", base_dir=raw).height == 1440


def test_date_only_end_on_resample_and_gold_cache_branches(minute_lake):
    """1h bars of 2024-03-15 with end '2024-03-15': 24 bars, both when
    resampled on the fly and when read from the gold cache."""
    from data.research.multi_timeframe import generate_timeframe, load_timeframe
    raw, gold = minute_lake
    fly = load_timeframe("test", "EURUSD", "1h", end="2024-03-15", raw_dir=raw, gold_dir=gold)
    assert fly.height == 24
    generate_timeframe("test", "EURUSD", "1h", raw_dir=raw, gold_dir=gold)
    cached = load_timeframe("test", "EURUSD", "1h", end="2024-03-15", raw_dir=raw, gold_dir=gold)
    assert cached.height == 24
    assert cached["timestamp_utc"].to_list() == fly["timestamp_utc"].to_list()


def test_date_only_end_on_snapshot_ref(ref_catalog, tmp_path):
    """A snapshot ref applies the same end rule: 48 hourly bars over two
    days, end = the first day -> 24. (B9c: snapshots load only through a
    DatasetRef; this used load_timeframe(snapshot=), now removed.)"""
    from data.catalog.db import Catalog, compute_file_hash
    cat = Catalog()
    g = cat.create_generation("t", "EURUSD", "1h", "gold", snapshot_tag="snap")
    f = tmp_path / "hours.parquet"
    _minute_bars(_dt(2024, 6, 30, tzinfo=_UTC), 48).with_columns(
        pl.datetime_range(_dt(2024, 6, 30, tzinfo=_UTC), _dt(2024, 7, 1, 23, tzinfo=_UTC),
                          "1h", eager=True).alias("timestamp_utc")).write_parquet(f)
    cat.register_dataset("t", "EURUSD", "1h", "gold", str(f), 48, None, None,
                         compute_file_hash(f), g)
    cat.close()
    b = load_bundle(dataset_ref={"source": "t", "symbol": "EURUSD", "timeframe": "1h",
                                 "layer": "gold", "snapshot": "snap", "end": "2024-06-30"})
    assert len(b.data) == 24


# ── Batch B9c: explicit DatasetRef layer (user decision 2026-12-21) ──

class TestExplicitLayer:
    """A dataset reference must name its layer (raw / bronze / silver /
    gold): no default, never inferred from the timeframe. Old: layer
    defaulted to "silver", any string was accepted."""

    def test_dataset_ref_requires_layer(self):
        from models.institutional import DatasetRef
        with pytest.raises(ValueError, match="layer"):
            DatasetRef(source="s", symbol="X", timeframe="1h", snapshot="latest")
        with pytest.raises(ValueError, match="layer"):
            DatasetRef.from_dict({"source": "s", "symbol": "X", "snapshot": "latest"})

    def test_dataset_ref_rejects_unknown_layer(self):
        from models.institutional import DatasetRef
        with pytest.raises(ValueError, match="layer"):
            DatasetRef(source="s", symbol="X", layer="platinum", snapshot="latest")

    @pytest.mark.parametrize("layer", ["raw", "bronze", "silver", "gold"])
    def test_dataset_ref_accepts_known_layers(self, layer):
        from models.institutional import DatasetRef
        r = DatasetRef.from_dict({"source": "s", "symbol": "X", "layer": layer,
                                  "snapshot": "latest"})
        assert r.layer == layer and r.to_dict()["layer"] == layer

    def test_load_bundle_rejects_a_ref_without_layer(self):
        # "explicit layer" is the constructor's message; a catalog miss hint
        # ("set DatasetRef.layer") must not satisfy this test.
        with pytest.raises(ValueError, match="explicit layer"):
            load_bundle(dataset_ref={"source": "t", "symbol": "EURUSD", "timeframe": "1h",
                                     "snapshot": "latest"})

    def test_api_model_requires_a_known_layer(self):
        from pydantic import ValidationError

        from api.schemas import DatasetRefModel
        with pytest.raises(ValidationError):
            DatasetRefModel(source="s", symbol="X", snapshot="latest")
        with pytest.raises(ValidationError):
            DatasetRefModel(source="s", symbol="X", snapshot="latest", layer="platinum")
        assert DatasetRefModel(source="s", symbol="X", snapshot="latest", layer="gold").layer \
            == "gold"

    def test_api_returns_422_for_a_ref_without_layer(self):
        from starlette.testclient import TestClient

        from api.app import app
        r = TestClient(app).post("/backtest", json={
            "strategy_name": "sma_cross", "params": {"fast": 3, "slow": 5},
            "dataset_ref": {"source": "t", "symbol": "EURUSD", "timeframe": "1h",
                            "snapshot": "latest"}})
        assert r.status_code == 422
        assert any(e["type"] == "missing" and e["loc"] == ["body", "dataset_ref", "layer"]
                   for e in r.json()["detail"])

    def test_lake_loaders_have_no_layer_inferring_snapshot_path(self):
        """Decision (a): snapshots load only through a DatasetRef (exact,
        hash-verified). load_timeframe / load_symbol no longer take
        `snapshot` (old: it picked gold for != 1m, silver for 1m)."""
        import inspect

        import data.research.multi_timeframe as mt
        from services.data_service import load_symbol
        assert "snapshot" not in inspect.signature(mt.load_timeframe).parameters
        assert "snapshot" not in inspect.signature(load_symbol).parameters
        assert not hasattr(mt, "_load_from_snapshot")


@pytest.mark.parametrize("layer", ["", "Gold", " gold", "gold ", None])
def test_layer_is_exact(layer):
    """B9c: the layer is one of four exact lowercase names; no case folding,
    trimming or empty value."""
    from pydantic import ValidationError

    from api.schemas import DatasetRefModel
    from models.institutional import DatasetRef
    with pytest.raises(ValueError, match="explicit layer"):
        DatasetRef(source="s", symbol="X", layer=layer, snapshot="latest")
    with pytest.raises(ValidationError):
        DatasetRefModel(source="s", symbol="X", layer=layer, snapshot="latest")


@pytest.mark.parametrize("endpoint,body", [
    ("/backtest", {"strategy_name": "sma_cross"}),
    ("/optimize", {"strategy_name": "sma_cross", "param_grid": {"fast": [3]}}),
    ("/optimize/bayesian", {"strategy_name": "sma_cross", "param_space": {"fast": [3, 5]}}),
    ("/montecarlo", {"strategy_name": "sma_cross", "data_path": "x.csv"}),
    ("/research", {}),
])
def test_every_endpoint_requires_the_layer(endpoint, body):
    from starlette.testclient import TestClient

    from api.app import app
    ref = {"source": "t", "symbol": "EURUSD", "timeframe": "1h", "snapshot": "latest"}
    r = TestClient(app).post(endpoint, json={**body, "dataset_ref": ref})
    assert r.status_code == 422
    assert any(e["type"] == "missing" and e["loc"] == ["body", "dataset_ref", "layer"]
               for e in r.json()["detail"])
