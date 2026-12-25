"""R7 Batch 3b-2b: failed-hour reporting, CLI exit code 3 and the gap-aware
incremental watermark.

Offline only: a scripted fake HTTP client; cache, lake (ParquetStore) and
watermark file all live under tmp_path. The CLI's raw_dir comes from settings
(``--output-dir`` currently raises a pre-existing TypeError and is not used).

Definitions checked:
- ``DukascopyDataSource.last_fetch_report`` (additive; fetch_ohlcv's signature
  and DataFrame result are unchanged): total, downloaded, cached, empty, failed
  and the sorted list of failed hours.
- ``qp download`` prints "F of T hours failed ..." for a symbol with failed
  hours, still writes the bars it did get, processes every symbol, and then
  exits 3. No failed hours: unchanged output and exit 0. TLS failure: exit 1.
- Incremental mode with failed hours: watermark = min(latest bar,
  first failed hour - 1 minute), never earlier than the previous watermark; the
  next incremental run requests the failed hour again. Non-incremental runs keep
  the existing watermark behaviour (latest bar written).
"""

import lzma
import ssl
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import polars as pl
import pytest

import data.ingestion.cli as cli
import data.ingestion.dukascopy as duka
from config.platform import DukascopyConfig
from data.ingestion.dukascopy import TICK_STRUCT, Bi5Cache, DukascopyDataSource
from data.storage.watermark import get_watermark, set_watermark

DAY = datetime(2024, 1, 2, tzinfo=UTC)
VALID = lzma.compress(TICK_STRUCT.pack(0, 110050, 110040, 1.5, 1.2)
                      + TICK_STRUCT.pack(30_000, 110060, 110050, 2.0, 1.5))
ARGS = ["--source", "dukascopy", "--start", "2024-01-02", "--end", "2024-01-02"]


def hr(h):
    return DAY + timedelta(hours=h)


class _Resp:
    def __init__(self, status_code, content=b""):
        self.status_code = status_code
        self.content = content


class _ScriptedClient:
    """Fake httpx.AsyncClient keyed by "SYMBOL/HH". Unlisted hours answer 404
    (no data); a listed hour that runs out of outcomes fails the test."""

    script: dict = {}
    calls: list = []
    exhausted = False

    def __init__(self, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        parts = url.split("/")
        key = f"{parts[-5]}/{parts[-1][:2]}"
        type(self).calls.append(key)
        if key not in type(self).script:
            return _Resp(404)
        if not type(self).script[key]:
            type(self).exhausted = True
            raise AssertionError(f"unscripted request: {url}")
        outcome = type(self).script[key].pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return _Resp(*outcome) if isinstance(outcome, tuple) else _Resp(outcome)


@pytest.fixture
def env(monkeypatch, tmp_path):
    _ScriptedClient.script, _ScriptedClient.calls, _ScriptedClient.exhausted = {}, [], False
    monkeypatch.setattr(duka.httpx, "AsyncClient", _ScriptedClient)
    raw = tmp_path / "raw"
    cfg = DukascopyConfig(cache_dir=tmp_path / "cache", max_retries=2, retry_base_delay=0.0)
    monkeypatch.setattr(cli, "settings", SimpleNamespace(dukascopy=cfg, raw_dir=raw,
                                                         log_level="WARNING"))
    yield SimpleNamespace(client=_ScriptedClient, raw=raw, cfg=cfg)
    assert not _ScriptedClient.exhausted, "a request was made beyond the script"


def _main(*symbols, extra=()):
    """Run the CLI; return its exit code (0 when it returns normally)."""
    try:
        cli.main(ARGS + ["--symbols", *symbols, *extra])
    except SystemExit as e:
        return e.code
    return 0


def _bars(raw, symbol="EURUSD"):
    files = sorted(raw.glob(f"source=dukascopy/symbol={symbol}/timeframe=1m/**/*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files]) if files else None


def _wm(raw, symbol="EURUSD"):
    return get_watermark("dukascopy", symbol, "1m", raw)


# -- last_fetch_report (Python API) -------------------------------------------

def test_p1_last_fetch_report_mixed_outcomes(env, tmp_path):
    corrupt = Bi5Cache(env.cfg.cache_dir)._path("EURUSD", hr(13))
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"\x00junk")
    env.client.script = {"EURUSD/10": [(200, VALID)], "EURUSD/11": [429, 429],
                         "EURUSD/13": [503, 503]}
    src = DukascopyDataSource(config=env.cfg)
    assert src.last_fetch_report is None
    bars = src.fetch_ohlcv("EURUSD", hr(10), hr(13))
    assert isinstance(bars, pl.DataFrame) and len(bars) > 0      # contract unchanged
    assert src.last_fetch_report == {
        "total": 4, "downloaded": 1, "cached": 0, "empty": 1, "failed": 2,
        "failed_hours": [hr(11), hr(13)],
    }


def test_p2_last_fetch_report_no_failures(env):
    env.client.script = {"EURUSD/10": [(200, VALID)]}
    src = DukascopyDataSource(config=env.cfg)
    src.fetch_ohlcv("EURUSD", hr(10), hr(11))
    assert src.last_fetch_report["failed"] == 0 and src.last_fetch_report["failed_hours"] == []


# -- CLI exit codes, summary and persistence ----------------------------------

def test_c1_partial_failure_writes_bars_prints_summary_and_exits_3(env, capsys):
    env.client.script = {"EURUSD/10": [429, 429], "EURUSD/11": [(200, VALID)]}
    assert _main("EURUSD") == 3
    out = capsys.readouterr().out
    assert "Received" in out
    assert "1 of 24 hours failed" in out and "2024-01-02T10:00:00+00:00" in out
    bars = _bars(env.raw)
    assert bars is not None and bars["timestamp_utc"].min() == hr(11)
    assert _wm(env.raw) == hr(11)          # non-incremental: unchanged behaviour


def test_c2_all_hours_failed_exits_3_without_writing(env, capsys):
    env.client.script = {f"EURUSD/{h:02d}": [503, 503] for h in range(24)}
    assert _main("EURUSD") == 3
    out = capsys.readouterr().out
    assert "No data returned" in out and "24 of 24 hours failed" in out
    assert _bars(env.raw) is None and _wm(env.raw) is None


def test_c3_no_failures_exit_0_and_unchanged_output(env, capsys):
    env.client.script = {"EURUSD/11": [(200, VALID)]}
    assert _main("EURUSD") == 0
    out = capsys.readouterr().out
    assert "hours failed" not in out
    assert "All downloads complete" in out
    assert _bars(env.raw)["timestamp_utc"].min() == hr(11)
    assert _wm(env.raw) == hr(11)


def test_c4_every_symbol_processed_before_exit_3(env, capsys):
    env.client.script = {"EURUSD/10": [429, 429], "EURUSD/11": [(200, VALID)],
                         "GBPUSD/12": [(200, VALID)]}
    assert _main("EURUSD", "GBPUSD") == 3
    assert _bars(env.raw, "EURUSD") is not None
    assert _bars(env.raw, "GBPUSD")["timestamp_utc"].min() == hr(12)
    assert _wm(env.raw, "GBPUSD") == hr(12)
    assert "1 of 24 hours failed" in capsys.readouterr().out


def test_c5_tls_failure_still_exits_1_without_writing(env, capsys):
    err = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    err.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    env.client.script = {"EURUSD/00": [err]}
    assert _main("EURUSD") == 1
    assert "certificate verification failed" in capsys.readouterr().err
    assert _bars(env.raw) is None and _wm(env.raw) is None


# -- gap-aware incremental watermark ------------------------------------------

def test_w1_incremental_watermark_stops_before_first_failed_hour(env):
    env.client.script = {"EURUSD/10": [429, 429], "EURUSD/11": [(200, VALID)],
                         "EURUSD/12": [(200, VALID)]}
    assert _main("EURUSD", extra=["--incremental"]) == 3
    assert _bars(env.raw)["timestamp_utc"].max() == hr(12)          # bars still written
    assert _wm(env.raw) == hr(10) - timedelta(minutes=1)            # not past the gap


def test_w2_next_incremental_run_retries_the_failed_hour(env):
    env.client.script = {"EURUSD/10": [429, 429], "EURUSD/11": [(200, VALID)]}
    assert _main("EURUSD", extra=["--incremental"]) == 3
    env.client.calls.clear()
    env.client.script = {"EURUSD/10": [(200, VALID)]}
    assert _main("EURUSD", extra=["--incremental"]) == 0
    assert "EURUSD/10" in env.client.calls                         # requested again
    assert "EURUSD/11" not in env.client.calls                     # served from cache
    assert _bars(env.raw)["timestamp_utc"].min() == hr(10)
    assert _wm(env.raw) == hr(11)


def test_w3_watermark_never_moves_backwards_in_incremental_mode(env):
    previous = hr(10) + timedelta(minutes=30)       # fetch starts 10:31 -> hour 10 fetched
    set_watermark("dukascopy", "EURUSD", "1m", previous, env.raw)
    env.client.script = {"EURUSD/10": [429, 429], "EURUSD/11": [(200, VALID)]}
    assert _main("EURUSD", extra=["--incremental"]) == 3
    assert _wm(env.raw) == previous                 # max(previous, 09:59) = previous


def test_w4_incremental_without_failures_unchanged(env):
    set_watermark("dukascopy", "EURUSD", "1m", hr(9) + timedelta(minutes=59), env.raw)
    env.client.script = {"EURUSD/11": [(200, VALID)]}
    assert _main("EURUSD", extra=["--incremental"]) == 0
    assert _wm(env.raw) == hr(11)
