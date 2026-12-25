"""R7 Batch 3c-1: characterization of Dukascopy .bi5 parsing and aggregation.

These tests PIN THE CURRENT BEHAVIOUR (offline, synthetic ticks packed with the
module's own TICK_STRUCT; no real .bi5 files, no network). They are not a
statement that the behaviour is correct: field order, GMT timestamps, point
values and volume units are still unverified against real Dukascopy data
(planned as B3c-2). Where the current behaviour is known to be wrong (M3) the
test states the correct behaviour and is marked xfail(strict=True), so a future
fix must update it deliberately.

Current behaviour pinned here:
- record layout ">IIIff" = ms offset, ask, bid, ask volume, bid volume;
  price = integer / point value; tick time = hour + offset (no bound check);
- OHLC from the bid/ask midpoint; volume = bid volume + ask volume;
- bars labelled at window start, aligned to the UTC epoch (1d cuts at 00:00 UTC);
- out-of-order ticks are sorted; duplicate ticks are kept (counted twice);
- crossed, zero and huge quotes are accepted; validate() only warns;
- equal-timestamp ticks: high/low/volume are deterministic, open/close are NOT
  guaranteed (the sort does not keep input order for ties), so no order is asserted;
- URL months are 0-indexed; naive and UTC inputs give UTC hours;
- B-05: the fill gate reads the volume column itself, independently of the
  source's no-traded-volume capability declaration.
"""

import lzma
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import polars as pl
import pytest

import data.ingestion.dukascopy as duka
from config import BacktestConfig
from config.platform import DukascopyConfig
from data.ingestion.dukascopy import (
    TICK_STRUCT,
    Bi5Cache,
    DukascopyDataSource,
    _build_url,
    _DownloadStats,
    parse_bi5,
)
from engine import Backtester
from models.data_requirements import DataField, infer_capabilities

H = datetime(2024, 1, 2, 10, tzinfo=UTC)          # a Tuesday


def _raw(*ticks):
    """Decompressed bi5 bytes from (ms_offset, ask_int, bid_int, ask_vol, bid_vol)."""
    return b"".join(TICK_STRUCT.pack(*t) for t in ticks)


def _ticks(rows):
    """Tick frame from (timestamp, bid, ask, bid_vol, ask_vol) rows."""
    ts, bid, ask, bv, av = zip(*rows, strict=True)
    return pl.DataFrame({"timestamp_utc": list(ts), "bid": list(bid), "ask": list(ask),
                         "bid_volume": list(bv), "ask_volume": list(av)}).with_columns(
        pl.col("timestamp_utc").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))


def _bars(ticks, timeframe="1m"):
    src = DukascopyDataSource(config=DukascopyConfig())
    return src._aggregate_ticks(ticks, "EURUSD", timeframe)


# -- F1: record layout, point value, midpoint --------------------------------

@pytest.mark.parametrize("point_value, ask_int, bid_int, ask, bid", [
    (1e5, 110050, 110040, 1.10050, 1.10040),     # EURUSD-style
    (1e3, 150123, 150113, 150.123, 150.113),     # USDJPY / XAUUSD-style
])
def test_f1_layout_point_value_and_midpoint(point_value, ask_int, bid_int, ask, bid):
    df = parse_bi5(_raw((1500, ask_int, bid_int, 2.5, 1.5)), H, point_value)
    row = df.row(0, named=True)
    assert row["ask"] == pytest.approx(ask) and row["bid"] == pytest.approx(bid)
    assert (row["ask_volume"], row["bid_volume"]) == (2.5, 1.5)       # 4th field = ask vol
    assert row["timestamp_utc"] == H + timedelta(milliseconds=1500)
    assert df["timestamp_utc"].dtype.time_zone == "UTC"
    bar = _bars(df).row(0, named=True)
    assert bar["open"] == pytest.approx((ask + bid) / 2)
    assert bar["volume"] == pytest.approx(4.0)                        # bid + ask volume


def test_f1b_point_values_as_coded():
    # Pinned as coded; NOT verified against real files (XAGUSD 1e5 is suspect).
    assert {k: duka.DUKASCOPY_POINT_VALUES[k] for k in ("EURUSD", "USDJPY", "XAUUSD", "XAGUSD")} \
        == {"EURUSD": 1e5, "USDJPY": 1e3, "XAUUSD": 1e3, "XAGUSD": 1e5}


# -- F2: OHLC from many ticks -------------------------------------------------

def test_f2_ohlc_from_many_ticks():
    mids = [1.0, 1.3, 0.9, 1.2, 1.1]
    ticks = _ticks([(H + timedelta(seconds=10 * i), m, m, 1.0, 2.0) for i, m in enumerate(mids)])
    bar = _bars(ticks).row(0, named=True)
    assert (bar["open"], bar["high"], bar["low"], bar["close"]) == (1.0, 1.3, 0.9, 1.1)
    assert bar["volume"] == pytest.approx(15.0)
    assert bar["timestamp_utc"] == H


# -- F3: boundaries and alignment ---------------------------------------------

@pytest.mark.parametrize("timeframe, labels", [
    ("1m", [datetime(2024, 1, 2, 23, 59, tzinfo=UTC), datetime(2024, 1, 3, tzinfo=UTC)]),
    ("1h", [datetime(2024, 1, 2, 23, tzinfo=UTC), datetime(2024, 1, 3, tzinfo=UTC)]),
    ("4h", [datetime(2024, 1, 2, 20, tzinfo=UTC), datetime(2024, 1, 3, tzinfo=UTC)]),
    ("1d", [datetime(2024, 1, 2, tzinfo=UTC), datetime(2024, 1, 3, tzinfo=UTC)]),
])
def test_f3_window_start_labels_aligned_to_utc(timeframe, labels):
    last = datetime(2024, 1, 2, 23, 59, 59, 999000, tzinfo=UTC)
    first_next = datetime(2024, 1, 3, tzinfo=UTC)
    bars = _bars(_ticks([(last, 1.0, 1.0, 1.0, 1.0), (first_next, 2.0, 2.0, 1.0, 1.0)]), timeframe)
    assert bars["timestamp_utc"].to_list() == labels
    assert bars["close"].to_list() == [1.0, 2.0]


# -- F5: URL month indexing and UTC hour generation; F4 (M3): tz-aware input ---

def test_url_months_are_zero_indexed():
    assert _build_url("EURUSD", H).endswith("/EURUSD/2024/00/02/10h_ticks.bi5")
    dec = datetime(2024, 12, 31, 23, tzinfo=UTC)
    assert "/2024/11/31/23h_ticks.bi5" in _build_url("EURUSD", dec)


def _capture_hours(monkeypatch, start, end):
    seen = {}

    async def fake_range(symbol, hours, config):
        seen["hours"] = list(hours)
        return {}, _DownloadStats(total=len(hours))
    monkeypatch.setattr(duka, "_download_range", fake_range)
    DukascopyDataSource(config=DukascopyConfig()).fetch_ohlcv("EURUSD", start, end)
    return seen["hours"]


@pytest.mark.parametrize("tz", [None, UTC])
def test_hour_list_for_naive_and_utc_inputs(monkeypatch, tz):
    start = datetime(2024, 1, 2, 10, 30, tzinfo=tz)
    end = datetime(2024, 1, 2, 12, 0, tzinfo=tz)
    hours = _capture_hours(monkeypatch, start, end)
    assert hours == [datetime(2024, 1, 2, h, tzinfo=UTC) for h in (10, 11, 12)]
    assert all(h.utcoffset() == timedelta(0) for h in hours)


@pytest.mark.xfail(strict=True, reason="M3: timezone-aware non-UTC start/end are not converted "
                                       "to UTC (planned fix B3c-3a, not approved)")
def test_m3_tz_aware_non_utc_input_should_use_utc_hours(monkeypatch):
    ny = ZoneInfo("America/New_York")
    start = datetime(2024, 3, 10, 0, 0, tzinfo=ny)        # spans the US DST change
    end = datetime(2024, 3, 10, 4, 0, tzinfo=ny)
    hours = _capture_hours(monkeypatch, start, end)
    # 00:00 EST .. 04:00 EDT is 3 hours of real time (the clock skips 02:00), so
    # the correct UTC hour list is 05, 06, 07, 08. Hard-coded on purpose: a
    # same-tzinfo `end - start` would give the 4-hour wall-clock span instead.
    expected = [datetime(2024, 3, 10, h, tzinfo=UTC) for h in (5, 6, 7, 8)]
    assert len(hours) == 4
    assert [h.astimezone(UTC) for h in hours] == expected          # exact UTC hours, 1 h apart
    assert all(h.utcoffset() == timedelta(0) for h in hours)        # and labelled UTC
    assert _build_url("EURUSD", hours[0]).endswith("/2024/02/10/05h_ticks.bi5")
    cache_path = Bi5Cache(DukascopyConfig().cache_dir)._path("EURUSD", hours[0])
    assert cache_path.as_posix().endswith("EURUSD/2024/03/10/05h_ticks.bi5")


# -- F6, F7, ties: ordering and duplicates ------------------------------------

def test_f6_out_of_order_ticks_are_sorted():
    spec = [(0, 1.0), (20, 3.0), (40, 2.0)]
    rows = [(H + timedelta(seconds=s), m, m, 1.0, 1.0) for s, m in spec]
    assert _bars(_ticks(rows)).equals(_bars(_ticks(list(reversed(rows)))))
    assert _bars(_ticks(list(reversed(rows)))).row(0, named=True)["close"] == 2.0


def test_f7_duplicate_ticks_are_kept():
    t = (0, 110050, 110040, 1.0, 1.0)
    df = parse_bi5(_raw(t, t), H, 1e5)
    assert len(df) == 2
    assert _bars(df).row(0, named=True)["volume"] == pytest.approx(4.0)   # counted twice


def test_equal_timestamp_ticks_open_close_not_guaranteed():
    # Same millisecond, different prices: only order-independent fields asserted.
    rows = [(H, 1.0, 1.0, 1.0, 0.0), (H, 2.0, 2.0, 0.0, 1.0), (H, 3.0, 3.0, 1.0, 1.0)]
    bar = _bars(_ticks(rows)).row(0, named=True)
    assert (bar["high"], bar["low"], bar["volume"]) == (3.0, 1.0, 4.0)
    assert bar["open"] in {1.0, 2.0, 3.0} and bar["close"] in {1.0, 2.0, 3.0}
    # Which of the tied ticks becomes open/close is deliberately NOT asserted.


# -- F8, F9: offsets and quote sanity -----------------------------------------

def test_f8_offset_beyond_the_hour_is_accepted():
    df = parse_bi5(_raw((3_600_000, 110050, 110040, 1.0, 1.0)), H, 1e5)
    assert df["timestamp_utc"][0] == H + timedelta(hours=1)        # lands in the next hour
    assert _bars(df, "1h")["timestamp_utc"].to_list() == [H + timedelta(hours=1)]


def test_f9_crossed_zero_and_huge_quotes_are_accepted():
    df = parse_bi5(_raw((0, 110040, 110050, 1.0, 1.0),     # crossed: bid > ask
                        (1000, 0, 0, 1.0, 1.0),            # zero prices
                        (2000, 2**32 - 1, 2**32 - 1, 1.0, 1.0)), H, 1e5)   # huge
    assert len(df) == 3
    assert df["bid"][0] > df["ask"][0] and df["bid"][1] == 0.0
    bars = _bars(df)
    validated = DukascopyDataSource(config=DukascopyConfig()).validate(bars)
    assert len(validated) == len(bars)          # validate_ohlcv only warns; no row dropped here
    assert validated.row(0, named=True)["low"] == 0.0


# -- F14: weekend markers then the Sunday open ---------------------------------

class _Client:
    script: dict = {}

    def __init__(self, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        key = "/".join(url.split("/")[-2:])                         # "DD/HHh_ticks.bi5"
        status, body = type(self).script.get(key, (404, b""))
        return type("R", (), {"status_code": status, "content": body})()


def test_f14_weekend_markers_then_sunday_open(monkeypatch, tmp_path):
    valid = lzma.compress(_raw((0, 110050, 110040, 1.0, 1.0)))
    _Client.script = {"07/22h_ticks.bi5": (200, valid)}               # Sun 2024-01-07 22:00
    monkeypatch.setattr(duka.httpx, "AsyncClient", _Client)
    cfg = DukascopyConfig(cache_dir=tmp_path / "cache", max_retries=1, retry_base_delay=0.0)
    sat = datetime(2024, 1, 6, 12, tzinfo=UTC)
    sun_open = datetime(2024, 1, 7, 22, tzinfo=UTC)
    bars = DukascopyDataSource(config=cfg).fetch_ohlcv("EURUSD", sat, sun_open)
    assert bars["timestamp_utc"].to_list() == [sun_open]
    marker = Bi5Cache(cfg.cache_dir)._path("EURUSD", sat)
    assert marker.exists() and marker.read_bytes() == b""            # 404 -> empty marker


# -- B-05: the fill gate reads the volume column, not the capability ----------

def _ohlcv(volume):
    idx = pd.date_range("2024-01-02", periods=6, freq="1h", tz="UTC")
    p = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    return pd.DataFrame({"open": p, "high": p + 0.5, "low": p - 0.5, "close": p,
                         "volume": volume}, index=idx)


def test_b05_quote_volume_drives_the_fill_gate_despite_capability():
    df = _ohlcv([1.0, 0.0, 1.0, 1.0, 1.0, 1.0])     # positive quote volume, one zero bar
    caps = infer_capabilities(df, source="dukascopy", symbol="EURUSD")
    assert not caps.has(DataField.TRADED_VOLUME)    # declared: no traded volume
    sig = pd.DataFrame({"signal": [1.0] * 6}, index=df.index)
    res = Backtester(BacktestConfig(close_on_end=True)).run(df, sig)
    # Signal at bar 0 close would fill at bar 1 open, but bar 1 has zero volume:
    # the gate (which ignores the capability) delays the entry to bar 2.
    assert pd.Timestamp(res.trades["entry_time"].iloc[0]) == df.index[2]


def test_b05_all_zero_volume_leaves_the_gate_inactive():
    df = _ohlcv([0.0] * 6)
    sig = pd.DataFrame({"signal": [1.0] * 6}, index=df.index)
    res = Backtester(BacktestConfig(close_on_end=True)).run(df, sig)
    assert pd.Timestamp(res.trades["entry_time"].iloc[0]) == df.index[1]   # fills normally
