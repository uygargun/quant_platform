"""R7 Batch 3b-1: retry exhaustion is a failed download, never an empty hour.

Offline only: the HTTP client is a scripted fake; caches live under tmp_path.

Definition checked: an hour whose every attempt gets a retryable status
(408/429/500/502/503/504), or for which no attempt runs (max_retries=0), is a
failed download: counted in ``stats.failed``, logged as
``dukascopy.download_failed``, and NOT cached, so a later run requests it again.
A genuinely empty hour (404, or 200 with an empty body) keeps its existing
meaning: a 0-byte empty marker is cached and counted in ``stats.empty``.
Existing 0-byte markers are served as before (B3b-1 does not repair them).
"""

import asyncio
import lzma
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from structlog.testing import capture_logs

import data.ingestion.dukascopy as duka
from config.platform import DukascopyConfig
from data.ingestion.dukascopy import (
    TICK_STRUCT,
    Bi5Cache,
    DukascopyDataSource,
    _download_range,
)

H = datetime(2024, 1, 2, 10, tzinfo=UTC)
VALID = lzma.compress(TICK_STRUCT.pack(0, 110050, 110040, 1.5, 1.2)
                      + TICK_STRUCT.pack(30_000, 110060, 110050, 2.0, 1.5))


class _Resp:
    def __init__(self, status_code, content=b""):
        self.status_code = status_code
        self.content = content


class _ScriptedClient:
    """Fake httpx.AsyncClient. ``script`` maps an hour marker ("10h") to a list
    of outcomes consumed one per request; an outcome is a status code, a
    (status, body) pair, or an exception instance to raise."""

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
        type(self).calls.append(url)
        key = url.rsplit("/", 1)[-1].split("_")[0]          # e.g. "10h"
        if not type(self).script.get(key):
            # Strict: a request beyond the script fails the test (checked in the
            # fixture), instead of being swallowed as a counted failure.
            type(self).exhausted = True
            raise AssertionError(f"unscripted request: {url}")
        outcome = type(self).script[key].pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, tuple):
            return _Resp(*outcome)
        return _Resp(outcome)


@pytest.fixture
def client(monkeypatch):
    _ScriptedClient.script = {}
    _ScriptedClient.calls = []
    _ScriptedClient.exhausted = False
    monkeypatch.setattr(duka.httpx, "AsyncClient", _ScriptedClient)
    yield _ScriptedClient
    assert not _ScriptedClient.exhausted, "a request was made beyond the script"


def _cfg(tmp_path, retries=3):
    return DukascopyConfig(cache_dir=tmp_path / "cache", max_retries=retries,
                           retry_base_delay=0.0)


def _cache_file(cfg, hour=H):
    return Bi5Cache(cfg.cache_dir)._path("EURUSD", hour)


def _run(cfg, hours=(H,)):
    return asyncio.run(_download_range("EURUSD", list(hours), cfg))


# -- R1 / R2: retry exhaustion on every retryable status --------------------

@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 408])
def test_r1_r2_retry_exhaustion_is_failed_and_not_cached(client, tmp_path, status):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [status] * cfg.max_retries}
    with capture_logs() as logs:
        results, stats = _run(cfg)
    assert len(client.calls) == cfg.max_retries           # retry count unchanged
    assert stats.retried == cfg.max_retries                # retry accounting unchanged
    assert (stats.failed, stats.empty, stats.downloaded) == (1, 0, 0)
    assert results == {}
    assert not _cache_file(cfg).exists()                   # no empty marker
    failed = [e for e in logs if e["event"] == "dukascopy.download_failed"]
    assert failed and failed[0]["status"] == status and failed[0]["log_level"] == "warning"


# -- R3: mixed connection errors then a retryable status --------------------

def test_r3_mixed_errors_then_retryable_is_failed(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [httpx.ConnectError("refused"), httpx.ConnectError("refused"), 503]}
    results, stats = _run(cfg)
    assert (stats.failed, stats.empty) == (1, 0)
    assert len(client.calls) == 3
    assert not _cache_file(cfg).exists()


# -- R4-R8: existing semantics preserved ------------------------------------

def test_r4_retryable_then_success_is_cached(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [503, (200, VALID)]}
    results, stats = _run(cfg)
    assert (stats.downloaded, stats.failed, stats.empty) == (1, 0, 0)
    assert _cache_file(cfg).read_bytes() == VALID
    assert results[H] == VALID


def test_r5_retryable_then_404_caches_empty_marker(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [503, 404]}
    results, stats = _run(cfg)
    assert (stats.empty, stats.failed) == (1, 0)
    assert _cache_file(cfg).read_bytes() == b""


def test_r6_200_with_empty_body_caches_empty_marker(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [(200, b"")]}
    results, stats = _run(cfg)
    assert (stats.empty, stats.failed) == (1, 0)
    assert _cache_file(cfg).read_bytes() == b""


def test_r7_non_retryable_status_unchanged(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [403]}
    results, stats = _run(cfg)
    assert (stats.failed, stats.empty) == (1, 0)
    assert len(client.calls) == 1
    assert not _cache_file(cfg).exists()


def test_r8_existing_empty_marker_still_served(client, tmp_path):
    cfg = _cfg(tmp_path)
    marker = _cache_file(cfg)
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"")
    client.script = {"10h": [503, 503, 503]}
    results, stats = _run(cfg)
    assert client.calls == []                              # no request made
    assert (stats.cached_hits, stats.failed) == (1, 0)
    assert results == {}


# -- R9: fetch_ohlcv reports the incomplete download ------------------------

def test_r9_fetch_reports_incomplete_and_keeps_good_hour(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [429] * cfg.max_retries, "11h": [(200, VALID)]}
    with capture_logs() as logs:
        bars = DukascopyDataSource(config=cfg).fetch_ohlcv("EURUSD", H, H + timedelta(hours=1))
    assert len(bars) > 0
    assert len(client.calls) == cfg.max_retries + 1               # 3 for 10h, 1 for 11h
    assert bars["timestamp_utc"].min() >= H + timedelta(hours=1)   # only the good hour
    incomplete = [e for e in logs if e["event"] == "dukascopy.incomplete"]
    assert incomplete and incomplete[0]["failed_hours"] == 1
    assert not _cache_file(cfg).exists()
    assert _cache_file(cfg, H + timedelta(hours=1)).read_bytes() == VALID


# -- R10: no attempt at all is a failure, not an empty hour -----------------

def test_r10_zero_retries_is_failed_not_empty(client, tmp_path):
    cfg = _cfg(tmp_path, retries=0)
    results, stats = _run(cfg)
    assert client.calls == []
    assert (stats.failed, stats.empty) == (1, 0)
    assert not _cache_file(cfg).exists()


# -- R11: a later run requests the failed hour again ------------------------

def test_r11_failed_hour_is_retried_on_next_run(client, tmp_path):
    cfg = _cfg(tmp_path)
    client.script = {"10h": [429] * cfg.max_retries}
    _run(cfg)
    client.calls = []
    client.script = {"10h": [(200, VALID)]}
    results, stats = _run(cfg)
    assert len(client.calls) == 1
    assert (stats.downloaded, stats.cached_hits) == (1, 0)
    assert _cache_file(cfg).read_bytes() == VALID


# -- B3b-1 review hardening (B3b-2a) ------------------------------------------

def _seed_cache(cfg, content):
    p = _cache_file(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)


@pytest.mark.parametrize("retries, seed, outcomes", [
    (3, None, [404]),
    (3, None, [(200, VALID)]),
    (3, None, [(200, b"")]),
    (3, None, [(200, b"garbage")]),
    (3, None, [403]),
    (3, None, [429, 429, 429]),
    (3, None, [httpx.ConnectError("x"), 503, (200, VALID)]),
    (3, None, [httpx.ReadTimeout("t")] * 3),
    (3, b"", []),
    (3, VALID, []),
    (0, None, []),
    (-1, None, []),
])
def test_h_a_each_hour_is_counted_exactly_once(client, tmp_path, retries, seed, outcomes):
    """completed == cached_hits + downloaded + empty + failed, and each is 1 hour."""
    cfg = _cfg(tmp_path, retries=retries)
    if seed is not None:
        _seed_cache(cfg, seed)
    client.script = {"10h": list(outcomes)}
    _, stats = _run(cfg)
    assert stats.completed == 1
    assert stats.cached_hits + stats.downloaded + stats.empty + stats.failed == 1


@pytest.mark.parametrize("outcomes, expected", [
    ([503, 503, 503], [1.0, 2.0, 4.0]),     # the sleep after the last attempt is kept
    ([503, (200, VALID)], [1.0]),
    ([httpx.ConnectError("x"), (200, VALID)], [1.0]),
])
def test_h_b_backoff_sequence_unchanged(client, tmp_path, monkeypatch, outcomes, expected):
    delays = []

    async def fake_sleep(d):
        delays.append(d)
    monkeypatch.setattr(duka.asyncio, "sleep", fake_sleep)
    cfg = DukascopyConfig(cache_dir=tmp_path / "cache", max_retries=3, retry_base_delay=1.0)
    client.script = {"10h": list(outcomes)}
    _run(cfg)
    assert delays == expected


def test_h_d_negative_retries_is_failed_not_empty(client, tmp_path):
    cfg = _cfg(tmp_path, retries=-1)
    results, stats = _run(cfg)
    assert client.calls == []
    assert (stats.failed, stats.empty) == (1, 0)
    assert not _cache_file(cfg).exists()
