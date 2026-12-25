"""R7 Batch 3c-2 / S3-1: characterization of decoding *daily* .bi5 tick files.

Dukascopy's documented S3 route serves one file per UTC day, with tick times as
milliseconds since the start of that day (the hourly endpoint uses the start of
the hour). These offline tests show that the CURRENT parser and aggregation
handle such files correctly when the caller anchors each file at its UTC day
start: ``parse_bi5(raw, day_start_utc, point_value)``.

Scope and limits:
- Synthetic records only, packed with a format declared here (">IIIff":
  ms offset, ask, bid, ask volume, bid volume), not the module's TICK_STRUCT.
  This is not a validation of the real file format (planned S3-2).
- Expected values are computed independently in the test with integer
  arithmetic on the offsets, never with the module's aggregation.
- The current parser has no explicit time base and accepts any offset, so the
  caller's choice of anchor decides the convention. An explicit time base and
  rejection of out-of-range offsets are S3-3 requirements and are deliberately
  not tested here.
"""

import struct
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from config.platform import DukascopyConfig
from data.ingestion.dukascopy import DukascopyDataSource, parse_bi5

RECORD = struct.Struct(">IIIff")     # declared independently of the module
PV = 1e5                             # EURUSD-style point value (pinned, not verified)
MS_HOUR = 3_600_000
MS_DAY = 86_400_000


def _day_file(ticks):
    """Decompressed daily-file bytes from (ms_since_day_start, price_int) pairs.

    ask == bid == price_int so the midpoint is exactly price_int / PV; both
    volumes are 1.0, so a bar's volume is 2 x its tick count.
    """
    return b"".join(RECORD.pack(ms, p, p, 1.0, 1.0) for ms, p in ticks)


def _decode(day, ticks):
    return parse_bi5(_day_file(ticks), day, PV)


def _bars(df, timeframe):
    src = DukascopyDataSource(config=DukascopyConfig())
    return src._aggregate_ticks(df, "EURUSD", timeframe)


# -- 1. Day-based anchoring and offset boundaries -----------------------------

@pytest.mark.parametrize("offset_ms", [
    0, 1, MS_HOUR - 1, MS_HOUR, 12 * MS_HOUR, 22 * MS_HOUR + 1, MS_DAY - 1,
])
def test_day_anchor_gives_day_start_plus_offset(offset_ms):
    day = datetime(2024, 1, 16, tzinfo=UTC)
    df = _decode(day, [(offset_ms, 110_000)])
    ts = df["timestamp_utc"][0]
    assert ts == day + timedelta(milliseconds=offset_ms)
    assert ts.date() == day.date()                      # never spills into the next day
    assert df["timestamp_utc"].dtype.time_zone == "UTC"
    assert df["bid"][0] == df["ask"][0] == pytest.approx(1.1)


def test_offsets_beyond_one_hour_are_kept_in_order_with_day_anchor():
    day = datetime(2024, 1, 16, tzinfo=UTC)
    offsets = [5 * MS_HOUR + 7, MS_HOUR + 3, 23 * MS_HOUR + 59 * 60_000 + 59_999]
    df = _decode(day, [(o, 110_000 + i) for i, o in enumerate(offsets)])
    assert df["timestamp_utc"].to_list() == [day + timedelta(milliseconds=o) for o in offsets]


# -- 2. UTC day boundary across consecutive daily files -----------------------

def test_consecutive_daily_files_split_exactly_at_midnight():
    d0 = datetime(2024, 1, 15, tzinfo=UTC)               # Monday
    d1 = d0 + timedelta(days=1)
    ticks = pl.concat([
        _decode(d0, [(1_000, 110_000), (MS_DAY - 1, 110_010)]),    # 00:00:01, 23:59:59.999
        _decode(d1, [(0, 110_020), (5_000, 110_030)]),             # 00:00:00, 00:00:05
    ])
    assert ticks["timestamp_utc"].to_list() == [
        d0 + timedelta(seconds=1), d0 + timedelta(milliseconds=MS_DAY - 1),
        d1, d1 + timedelta(seconds=5)]

    daily = _bars(ticks, "1d")
    assert daily["timestamp_utc"].to_list() == [d0, d1]
    assert daily["volume"].to_list() == [4.0, 4.0]                  # 2 ticks each, none shared
    assert daily["close"].to_list() == [1.1001, 1.1003]

    hourly = _bars(ticks, "1h")
    assert hourly["timestamp_utc"].to_list() == [d0, d0 + timedelta(hours=23), d1]
    assert hourly["volume"].to_list() == [2.0, 2.0, 4.0]

    minute = _bars(ticks, "1m")
    assert minute["timestamp_utc"].to_list() == [d0, d0 + timedelta(hours=23, minutes=59), d1]


# -- 3. Sunday open (winter and summer) ----------------------------------------

@pytest.mark.parametrize("sunday, open_hour", [
    (datetime(2024, 1, 14, tzinfo=UTC), 22),    # winter: 17:00 New York (EST) = 22:00 UTC
    (datetime(2024, 3, 10, tzinfo=UTC), 21),    # after the US DST change: 17:00 EDT = 21:00 UTC
])
def test_sunday_open_ticks_are_timestamped_from_the_day_start(sunday, open_hour):
    open_ms = open_hour * MS_HOUR
    offsets = [open_ms, open_ms + 250, open_ms + 61_000, MS_DAY - 1]
    df = _decode(sunday, [(o, 110_000 + i) for i, o in enumerate(offsets)])
    first = sunday + timedelta(hours=open_hour)
    assert df["timestamp_utc"][0] == first
    assert df["timestamp_utc"].to_list() == [sunday + timedelta(milliseconds=o) for o in offsets]
    hourly = _bars(df, "1h")
    assert hourly["timestamp_utc"].min() == first                   # no bar before the open
    expected = sorted({sunday + timedelta(hours=o // MS_HOUR) for o in offsets})
    assert hourly["timestamp_utc"].to_list() == expected


# -- 4. All seven timeframes from one synthetic day ----------------------------

def _full_day():
    """One tick at hh:mm:30 for every minute of 2024-01-16.

    The price path is non-monotone ((i * 37 + 50) % 101 points), so in most bars the
    high/low fall inside the bar rather than at its close/open; the test asserts at
    least one such bar per timeframe.
    """
    day = datetime(2024, 1, 16, tzinfo=UTC)
    ticks = [(i * 60_000 + 30_000, 110_000 + (i * 37 + 50) % 101) for i in range(1440)]
    return day, ticks


@pytest.mark.parametrize("timeframe, minutes", [
    ("1m", 1), ("5m", 5), ("15m", 15), ("30m", 30), ("1h", 60), ("4h", 240), ("1d", 1440),
])
def test_all_timeframes_reconstructed_from_daily_ticks(timeframe, minutes):
    day, ticks = _full_day()
    bars = _bars(_decode(day, ticks), timeframe)

    # Independent expectation: group minute index i by i // minutes.
    groups: dict[int, list[int]] = {}
    for i, (_, price) in enumerate(ticks):
        groups.setdefault(i // minutes, []).append(price)
    exp_labels = [day + timedelta(minutes=k * minutes) for k in sorted(groups)]
    exp = [(p[0] / PV, max(p) / PV, min(p) / PV, p[-1] / PV, 2.0 * len(p))
           for _, p in sorted(groups.items())]

    assert len(bars) == 1440 // minutes
    assert bars["timestamp_utc"].to_list() == exp_labels
    got = list(zip(bars["open"], bars["high"], bars["low"], bars["close"], bars["volume"],
                   strict=True))
    # Exact equality on purpose: the midpoint (p/PV + p/PV) / 2 equals p / PV exactly.
    assert got == exp
    if minutes > 1:   # the path really exercises high/low distinct from close/open
        assert any(h != c for _, h, _, c, _ in exp) and any(lo != o for o, _, lo, _, _ in exp)


# -- 5. Hourly labels, tick counts and a missing hour ---------------------------

def test_hourly_labels_tick_counts_and_missing_hours():
    day = datetime(2024, 1, 16, tzinfo=UTC)
    counts = {h: (h * 7) % 4 for h in range(24)}            # includes hours with 0 ticks
    ticks = [(h * MS_HOUR + j * 1_000, 110_000 + h) for h in range(24) for j in range(counts[h])]
    hourly = _bars(_decode(day, ticks), "1h")

    expected_hours = [h for h in range(24) if counts[h] > 0]
    assert 0 in [counts[h] for h in range(24)]              # the case is really exercised
    assert hourly["timestamp_utc"].to_list() == [day + timedelta(hours=h) for h in expected_hours]
    assert (hourly["volume"] / 2).to_list() == [float(counts[h]) for h in expected_hours]
    missing = {day + timedelta(hours=h) for h in range(24) if counts[h] == 0}
    assert missing.isdisjoint(set(hourly["timestamp_utc"].to_list()))   # no bar, no fill
