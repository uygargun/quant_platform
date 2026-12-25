"""Tests for market-aware multi-timeframe resampling.

Covers:
- OHLCV correctness (open=first, high=max, low=min, close=last, volume=sum)
- Monotonic timestamp checks
- Cross-timeframe consistency (1m vs aggregated higher TF)
- Intra-window gaps: one bar per window over all source bars (A-03)
- Cache layer (write + read back)
- load_timeframe fallback logic
"""

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from data.research.multi_timeframe import (
    TIMEFRAME_MAP,
    generate_timeframe,
    is_cached,
    load_timeframe,
    resample_market_aware,
    scan_cached_timeframe,
)


@pytest.fixture
def minute_df() -> pl.DataFrame:
    """60 minutes of continuous 1m data (no gaps)."""
    n = 60
    return pl.DataFrame({
        "timestamp_utc": pl.datetime_range(
            start=pl.datetime(2024, 1, 2, 10, 0),
            end=pl.datetime(2024, 1, 2, 10, 59),
            interval="1m", eager=True,
        ).dt.replace_time_zone("UTC"),
        "open": [1.1000 + i * 0.0001 for i in range(n)],
        "high": [1.1010 + i * 0.0001 for i in range(n)],
        "low": [1.0990 + i * 0.0001 for i in range(n)],
        "close": [1.1005 + i * 0.0001 for i in range(n)],
        "volume": [100.0 + i for i in range(n)],
        "symbol": ["EURUSD"] * n,
        "source": ["test"] * n,
    })


@pytest.fixture
def gapped_df() -> pl.DataFrame:
    """1m data with a 30-minute gap in the middle (simulates session break)."""
    # First segment: 10:00 - 10:29 (30 bars)
    n1 = 30
    seg1 = pl.DataFrame({
        "timestamp_utc": pl.datetime_range(
            start=pl.datetime(2024, 1, 2, 10, 0),
            end=pl.datetime(2024, 1, 2, 10, 29),
            interval="1m", eager=True,
        ).dt.replace_time_zone("UTC"),
        "open": [1.1000 + i * 0.0001 for i in range(n1)],
        "high": [1.1020 + i * 0.0001 for i in range(n1)],
        "low": [1.0980 + i * 0.0001 for i in range(n1)],
        "close": [1.1005 + i * 0.0001 for i in range(n1)],
        "volume": [100.0] * n1,
        "symbol": ["EURUSD"] * n1,
        "source": ["test"] * n1,
    })

    # Second segment: 11:00 - 11:29 (30-min gap from 10:29 to 11:00)
    n2 = 30
    seg2 = pl.DataFrame({
        "timestamp_utc": pl.datetime_range(
            start=pl.datetime(2024, 1, 2, 11, 0),
            end=pl.datetime(2024, 1, 2, 11, 29),
            interval="1m", eager=True,
        ).dt.replace_time_zone("UTC"),
        "open": [1.2000 + i * 0.0001 for i in range(n2)],
        "high": [1.2020 + i * 0.0001 for i in range(n2)],
        "low": [1.1980 + i * 0.0001 for i in range(n2)],
        "close": [1.2005 + i * 0.0001 for i in range(n2)],
        "volume": [200.0] * n2,
        "symbol": ["EURUSD"] * n2,
        "source": ["test"] * n2,
    })

    return pl.concat([seg1, seg2])


@pytest.fixture
def lake_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create a test lake with 1m data. Returns (raw_dir, gold_dir)."""
    raw_dir = tmp_path / "raw"
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()

    n = 1440  # 1 full day
    df = pl.DataFrame({
        "symbol": ["EURUSD"] * n,
        "timestamp_utc": pl.datetime_range(
            start=pl.datetime(2024, 3, 15, 0, 0),
            end=pl.datetime(2024, 3, 15, 23, 59),
            interval="1m", eager=True,
        ).dt.replace_time_zone("UTC"),
        "open": [1.1 + i * 0.0001 for i in range(n)],
        "high": [1.12 + i * 0.0001 for i in range(n)],
        "low": [1.08 + i * 0.0001 for i in range(n)],
        "close": [1.105 + i * 0.0001 for i in range(n)],
        "volume": [100.0] * n,
        "source": ["test"] * n,
        "timeframe": ["1m"] * n,
        "ingestion_timestamp_utc": [datetime(2024, 3, 16, tzinfo=UTC)] * n,
    })

    out_dir = (
        raw_dir / "source=test" / "symbol=EURUSD" / "timeframe=1m" / "year=2024"
    )
    out_dir.mkdir(parents=True)
    df.write_parquet(out_dir / "03.parquet")
    return raw_dir, gold_dir


# ---------------------------------------------------------------------------
# OHLCV Correctness
# ---------------------------------------------------------------------------

class TestOHLCVCorrectness:
    def test_open_is_first(self, minute_df: pl.DataFrame) -> None:
        """open = first open in the window."""
        result = resample_market_aware(minute_df, "5m")
        # First 5m bar should have the open of the first 1m bar
        assert result["open"][0] == pytest.approx(minute_df["open"][0])

    def test_high_is_max(self, minute_df: pl.DataFrame) -> None:
        """high = max high in the window."""
        result = resample_market_aware(minute_df, "5m")
        expected_high = minute_df["high"][:5].max()
        assert result["high"][0] == pytest.approx(expected_high)

    def test_low_is_min(self, minute_df: pl.DataFrame) -> None:
        """low = min low in the window."""
        result = resample_market_aware(minute_df, "5m")
        expected_low = minute_df["low"][:5].min()
        assert result["low"][0] == pytest.approx(expected_low)

    def test_close_is_last(self, minute_df: pl.DataFrame) -> None:
        """close = last close in the window."""
        result = resample_market_aware(minute_df, "5m")
        expected_close = minute_df["close"][4]
        assert result["close"][0] == pytest.approx(expected_close)

    def test_volume_is_sum(self, minute_df: pl.DataFrame) -> None:
        """volume = sum of volumes in the window."""
        result = resample_market_aware(minute_df, "5m")
        expected_vol = minute_df["volume"][:5].sum()
        assert result["volume"][0] == pytest.approx(expected_vol)

    def test_bar_count_5m(self, minute_df: pl.DataFrame) -> None:
        """60 1m bars → 12 5m bars."""
        result = resample_market_aware(minute_df, "5m")
        assert len(result) == 12

    def test_bar_count_15m(self, minute_df: pl.DataFrame) -> None:
        """60 1m bars → 4 15m bars."""
        result = resample_market_aware(minute_df, "15m")
        assert len(result) == 4

    def test_bar_count_30m(self, minute_df: pl.DataFrame) -> None:
        """60 1m bars → 2 30m bars."""
        result = resample_market_aware(minute_df, "30m")
        assert len(result) == 2

    def test_bar_count_1h(self, minute_df: pl.DataFrame) -> None:
        """60 1m bars → 1 1h bar."""
        result = resample_market_aware(minute_df, "1h")
        assert len(result) == 1

    def test_invalid_timeframe(self, minute_df: pl.DataFrame) -> None:
        with pytest.raises(ValueError, match="Unsupported timeframe"):
            resample_market_aware(minute_df, "7m")


# ---------------------------------------------------------------------------
# Monotonic Timestamps
# ---------------------------------------------------------------------------

class TestMonotonicTimestamps:
    @pytest.mark.parametrize("tf", ["3m", "5m", "15m", "30m", "1h"])
    def test_timestamps_monotonic(self, minute_df: pl.DataFrame, tf: str) -> None:
        """All resampled timestamps must be strictly increasing."""
        result = resample_market_aware(minute_df, tf)
        timestamps = result["timestamp_utc"].to_list()
        for i in range(1, len(timestamps)):
            assert timestamps[i] > timestamps[i - 1], (
                f"Non-monotonic at index {i}: {timestamps[i-1]} >= {timestamps[i]}"
            )

    def test_timestamps_utc(self, minute_df: pl.DataFrame) -> None:
        """Resampled timestamps must retain UTC timezone."""
        result = resample_market_aware(minute_df, "5m")
        dtype = result["timestamp_utc"].dtype
        assert isinstance(dtype, pl.Datetime)
        assert dtype.time_zone == "UTC"


# ---------------------------------------------------------------------------
# Cross-Timeframe Consistency
# ---------------------------------------------------------------------------

class TestCrossTimeframeConsistency:
    def test_1m_vs_5m_high(self, minute_df: pl.DataFrame) -> None:
        """Global high of 1m data must equal max of 5m highs."""
        df_5m = resample_market_aware(minute_df, "5m")
        assert minute_df["high"].max() == pytest.approx(df_5m["high"].max())

    def test_1m_vs_5m_low(self, minute_df: pl.DataFrame) -> None:
        """Global low of 1m data must equal min of 5m lows."""
        df_5m = resample_market_aware(minute_df, "5m")
        assert minute_df["low"].min() == pytest.approx(df_5m["low"].min())

    def test_1m_vs_5m_volume(self, minute_df: pl.DataFrame) -> None:
        """Total volume must be preserved across timeframes."""
        df_5m = resample_market_aware(minute_df, "5m")
        assert minute_df["volume"].sum() == pytest.approx(df_5m["volume"].sum())

    def test_1m_vs_1h_volume(self, minute_df: pl.DataFrame) -> None:
        """Total volume 1m == total volume 1h."""
        df_1h = resample_market_aware(minute_df, "1h")
        assert minute_df["volume"].sum() == pytest.approx(df_1h["volume"].sum())

    def test_5m_vs_15m_consistency(self, minute_df: pl.DataFrame) -> None:
        """Resampling 5m and 15m from same source must agree on global extremes."""
        df_5m = resample_market_aware(minute_df, "5m")
        df_15m = resample_market_aware(minute_df, "15m")
        assert df_5m["high"].max() == pytest.approx(df_15m["high"].max())
        assert df_5m["low"].min() == pytest.approx(df_15m["low"].min())
        assert df_5m["volume"].sum() == pytest.approx(df_15m["volume"].sum())

    def test_first_open_preserved(self, minute_df: pl.DataFrame) -> None:
        """First open is the same regardless of timeframe."""
        for tf in ["3m", "5m", "15m", "30m", "1h"]:
            result = resample_market_aware(minute_df, tf)
            assert result["open"][0] == pytest.approx(minute_df["open"][0]), (
                f"First open mismatch for {tf}"
            )

    def test_last_close_preserved(self, minute_df: pl.DataFrame) -> None:
        """Last close is the same regardless of timeframe."""
        for tf in ["3m", "5m", "15m", "30m", "1h"]:
            result = resample_market_aware(minute_df, tf)
            assert result["close"][-1] == pytest.approx(minute_df["close"][-1]), (
                f"Last close mismatch for {tf}"
            )


# ---------------------------------------------------------------------------
# Market-Gap Awareness
# ---------------------------------------------------------------------------

class TestMarketGapAwareness:
    def test_gap_does_not_merge_bars(self, gapped_df: pl.DataFrame) -> None:
        """Segments 10:00-10:29 and 11:00-11:29 fall in different 1h windows, so
        there are 2 partial bars (the gap itself does not split a window; see
        TestIntraWindowGaps)."""
        result = resample_market_aware(gapped_df, "1h")
        assert len(result) == 2
        # The second bar's open should come from the second segment
        assert result["open"][1] == pytest.approx(1.2000)

    def test_no_gap_merges_correctly(self, minute_df: pl.DataFrame) -> None:
        """Continuous data without gaps should merge normally."""
        result = resample_market_aware(minute_df, "1h")
        assert len(result) == 1

    def test_gap_preserves_volume(self, gapped_df: pl.DataFrame) -> None:
        """Total volume should be preserved even with gaps."""
        result = resample_market_aware(gapped_df, "5m")
        assert gapped_df["volume"].sum() == pytest.approx(result["volume"].sum())


class TestIntraWindowGaps:
    """A-03. Definition: per target window [s, s + d), open = first, high = max,
    low = min, close = last, volume = sum over ALL source bars in the window,
    with exactly one row per window timestamp. An intra-window hole (here longer
    than the old 5-minute "session" threshold) must not split the bar into
    fragments that share a timestamp; the engine then kept only the last one."""

    @staticmethod
    def _hour_with_hole() -> pl.DataFrame:
        """10:00-10:59 1m bars, minutes 20-25 missing (10:19 -> 10:26, a 7-min
        hole). Minute i: open 99.8 + i, high 100.5 + i, low 99.5 + i,
        close 100 + i, volume 1; except the hour's low (90 at minute 5, before
        the hole) and high (200 at minute 50, after it; the regular highs top
        out at 159.5)."""
        mins = [i for i in range(60) if not 20 <= i <= 25]
        ts = [datetime(2024, 1, 2, 10, i, tzinfo=UTC) for i in mins]
        return pl.DataFrame({
            "timestamp_utc": ts,
            "open": [99.8 + i for i in mins],
            "high": [200.0 if i == 50 else 100.5 + i for i in mins],
            "low": [90.0 if i == 5 else 99.5 + i for i in mins],
            "close": [100.0 + i for i in mins],
            "volume": [1.0] * len(mins),
        })

    def test_hole_mid_hour_gives_one_bar(self) -> None:
        """One 1h row at 10:00: open 99.8 (minute 0), high 200, low 90,
        close 159 (minute 59), volume 54 (60 minutes minus 6 missing)."""
        r = resample_market_aware(self._hour_with_hole(), "1h")
        assert r.select("timestamp_utc", "open", "high", "low", "close", "volume").rows() == [
            (datetime(2024, 1, 2, 10, 0, tzinfo=UTC), 99.8, 200.0, 90.0, 159.0, 54.0)]

    def test_engine_frame_keeps_the_full_bar(self) -> None:
        """Before the fix _validate silently kept the post-hole fragment, so the
        engine saw low 125.5 (minute 26) instead of the hour's low 90."""
        from services.data_service import _polars_to_engine_df

        pdf = _polars_to_engine_df(resample_market_aware(self._hour_with_hole(), "1h"))
        assert len(pdf) == 1
        assert (pdf["open"].iloc[0], pdf["low"].iloc[0]) == (99.8, 90.0)

    @pytest.mark.parametrize("tf", ["5m", "1h", "4h", "1d", "3d", "1w"])
    def test_matches_manual_window_aggregation(self, tf: str) -> None:
        """Invariant on 12 days of seeded 1m data with random holes (including
        multi-hour ones and a weekend): unique timestamps, and every row equals
        the aggregation of the source rows truncated to its window."""
        rng = np.random.default_rng(20260319)
        start = datetime(2024, 1, 3, tzinfo=UTC)
        ts = pl.datetime_range(start, datetime(2024, 1, 15, tzinfo=UTC), "1m",
                               closed="left", eager=True)
        keep = rng.random(len(ts)) > 0.02
        for a in rng.integers(0, len(ts) - 400, 25):  # holes of 6..400 minutes
            keep[a:a + int(rng.integers(6, 400))] = False
        n = int(keep.sum())
        close = 100 + rng.standard_normal(n).cumsum()
        df = pl.DataFrame({
            "timestamp_utc": ts.filter(pl.Series(keep)),
            "open": close + rng.uniform(-0.5, 0.5, n),
            "high": close + rng.uniform(0.5, 1.0, n),
            "low": close - rng.uniform(0.5, 1.0, n),
            "close": close,
            "volume": rng.uniform(1, 10, n),
        })
        r = resample_market_aware(df, tf)
        assert r["timestamp_utc"].is_unique().all()
        manual = (
            df.with_columns(pl.col("timestamp_utc").dt.truncate(TIMEFRAME_MAP[tf]).alias("w"))
            .group_by("w", maintain_order=True)
            .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(),
                 pl.col("close").last(), pl.col("volume").sum())
            .sort("w")
        )
        assert r["timestamp_utc"].to_list() == manual["w"].to_list()
        for c in ("open", "high", "low", "close"):
            assert r[c].to_list() == manual[c].to_list(), c
        np.testing.assert_allclose(r["volume"].to_numpy(), manual["volume"].to_numpy(), rtol=1e-12)


# ---------------------------------------------------------------------------
# Cache Layer
# ---------------------------------------------------------------------------

class TestCacheLayer:
    def test_generate_creates_cache(self, lake_dirs: tuple[Path, Path]) -> None:
        """generate_timeframe should write cached parquet files."""
        raw_dir, gold_dir = lake_dirs
        assert not is_cached("test", "EURUSD", "5m", gold_dir)
        generate_timeframe("test", "EURUSD", "5m", raw_dir=raw_dir, gold_dir=gold_dir)
        assert is_cached("test", "EURUSD", "5m", gold_dir)

    def test_cached_scan_returns_lazyframe(self, lake_dirs: tuple[Path, Path]) -> None:
        """scan_cached_timeframe should return a LazyFrame after generation."""
        raw_dir, gold_dir = lake_dirs
        generate_timeframe("test", "EURUSD", "1h", raw_dir=raw_dir, gold_dir=gold_dir)
        lf = scan_cached_timeframe("test", "EURUSD", "1h", gold_dir)
        assert lf is not None
        df = lf.collect()
        assert not df.is_empty()
        assert len(df) == 24  # 1440 min / 60 = 24 bars

    def test_cache_not_found_returns_none(self, lake_dirs: tuple[Path, Path]) -> None:
        """Non-existent cache should return None."""
        _raw_dir, gold_dir = lake_dirs
        lf = scan_cached_timeframe("test", "EURUSD", "4h", gold_dir)
        assert lf is None

    def test_cache_data_matches_on_the_fly(self, lake_dirs: tuple[Path, Path]) -> None:
        """Cached data must equal on-the-fly resample."""
        raw_dir, gold_dir = lake_dirs
        generate_timeframe("test", "EURUSD", "15m", raw_dir=raw_dir, gold_dir=gold_dir)
        cached = scan_cached_timeframe("test", "EURUSD", "15m", gold_dir).collect()

        # On-the-fly
        from data.query.loader import scan_symbol
        df_1m = scan_symbol("test", "EURUSD", "1m", raw_dir).collect()
        on_the_fly = resample_market_aware(df_1m, "15m")

        # Compare key columns
        for col in ("open", "high", "low", "close", "volume"):
            assert cached[col].to_list() == pytest.approx(on_the_fly[col].to_list())


# ---------------------------------------------------------------------------
# load_timeframe Fallback Logic
# ---------------------------------------------------------------------------

class TestLoadTimeframe:
    def test_1m_loads_raw(self, lake_dirs: tuple[Path, Path]) -> None:
        """timeframe='1m' loads raw data directly."""
        raw_dir, gold_dir = lake_dirs
        df = load_timeframe("test", "EURUSD", "1m", raw_dir=raw_dir, gold_dir=gold_dir)
        assert len(df) == 1440

    def test_cached_path(self, lake_dirs: tuple[Path, Path]) -> None:
        """If cache exists, load_timeframe uses it."""
        raw_dir, gold_dir = lake_dirs
        generate_timeframe("test", "EURUSD", "5m", raw_dir=raw_dir, gold_dir=gold_dir)
        df = load_timeframe("test", "EURUSD", "5m", raw_dir=raw_dir, gold_dir=gold_dir)
        assert len(df) == 1440 // 5

    def test_fallback_on_the_fly(self, lake_dirs: tuple[Path, Path]) -> None:
        """If no cache, load_timeframe resamples on-the-fly."""
        raw_dir, gold_dir = lake_dirs
        assert not is_cached("test", "EURUSD", "4h", gold_dir)
        df = load_timeframe("test", "EURUSD", "4h", raw_dir=raw_dir, gold_dir=gold_dir)
        assert len(df) == 1440 // 240  # 6 bars

    def test_date_range_filter(self, lake_dirs: tuple[Path, Path]) -> None:
        """load_timeframe respects start/end filters."""
        raw_dir, gold_dir = lake_dirs
        df = load_timeframe(
            "test", "EURUSD", "1m",
            start="2024-03-15T06:00:00",
            end="2024-03-15T11:59:59",
            raw_dir=raw_dir, gold_dir=gold_dir,
        )
        assert len(df) == 360  # 6 hours * 60

    def test_date_range_on_higher_tf(self, lake_dirs: tuple[Path, Path]) -> None:
        """Date range works for on-the-fly resampled timeframes."""
        raw_dir, gold_dir = lake_dirs
        df = load_timeframe(
            "test", "EURUSD", "1h",
            start="2024-03-15T06:00:00",
            end="2024-03-15T11:59:59",
            raw_dir=raw_dir, gold_dir=gold_dir,
        )
        assert len(df) == 6  # 6 hours

    def test_empty_on_missing(self, lake_dirs: tuple[Path, Path]) -> None:
        """Missing symbol returns empty DataFrame."""
        raw_dir, gold_dir = lake_dirs
        df = load_timeframe("test", "XAUUSD", "5m", raw_dir=raw_dir, gold_dir=gold_dir)
        assert df.is_empty()

    def test_all_supported_timeframes(self, lake_dirs: tuple[Path, Path]) -> None:
        """All timeframes in TIMEFRAME_MAP should work."""
        raw_dir, gold_dir = lake_dirs
        for tf in TIMEFRAME_MAP:
            df = load_timeframe("test", "EURUSD", tf, raw_dir=raw_dir, gold_dir=gold_dir)
            assert not df.is_empty(), f"Empty result for timeframe {tf}"
