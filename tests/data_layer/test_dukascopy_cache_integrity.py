"""R7 Batch 3b-2a: Dukascopy .bi5 cache integrity.

Offline only: a scripted fake HTTP client; every cache lives under tmp_path.

Definitions checked:
- Cache writes are atomic: the content goes to a temporary file in the same
  directory and replaces the final path with os.replace. On any error the
  temporary file is removed and the final path is left as it was.
- A non-empty cached entry is valid only if it decompresses and the result is a
  whole number of 20-byte tick records (the rule already used for downloads).
  A corrupt entry is a cache miss: ``dukascopy.cache_corrupt`` is logged, the
  hour is downloaded again, and the entry is replaced only by a payload that
  passes that rule. If the re-download is a failure, a corrupt payload, a 404
  or an empty 200, the corrupt entry is left untouched (no empty marker
  replaces it) and the hour is counted under that outcome.
- 0-byte markers keep their meaning (an empty hour served without a request).
- fetch_ohlcv's safety net: a payload that still fails to decompress or parse
  is logged as ``dukascopy.corrupt_payload``, counted as a failed hour and
  included in the ``dukascopy.incomplete`` warning.
"""

import asyncio
import lzma
import ssl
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
    _DownloadStats,
)

H = datetime(2024, 1, 2, 10, tzinfo=UTC)
VALID = lzma.compress(TICK_STRUCT.pack(0, 110050, 110040, 1.5, 1.2)
                      + TICK_STRUCT.pack(30_000, 110060, 110050, 2.0, 1.5))
CORRUPT = {
    "truncated_lzma": VALID[:-5],
    "random_bytes": b"\x00not-lzma-at-all\xff" * 3,
    "bad_record_length": lzma.compress(b"x" * 13),
}


class _Resp:
    def __init__(self, status_code, content=b""):
        self.status_code = status_code
        self.content = content


class _ScriptedClient:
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
        key = url.rsplit("/", 1)[-1].split("_")[0]
        if not type(self).script.get(key):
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


def _path(cfg, hour=H):
    return Bi5Cache(cfg.cache_dir)._path("EURUSD", hour)


def _seed(cfg, content, hour=H):
    p = _path(cfg, hour)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


def _leftovers(cfg):
    return sorted(str(p) for p in cfg.cache_dir.rglob("*.tmp"))


def _run(cfg, hours=(H,)):
    return asyncio.run(_download_range("EURUSD", list(hours), cfg))


# -- C1-C3: atomic writes -----------------------------------------------------

def test_c1_put_writes_exact_bytes_and_leaves_no_temp(tmp_path):
    cache = Bi5Cache(tmp_path / "cache")
    cache.put("EURUSD", H, VALID)
    assert cache.get("EURUSD", H) == VALID
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_c2_replace_failure_keeps_old_file_and_removes_temp(tmp_path, monkeypatch):
    cache = Bi5Cache(tmp_path / "cache")
    cache.put("EURUSD", H, b"old")

    def boom(src, dst):
        raise OSError("replace failed")
    monkeypatch.setattr(duka.os, "replace", boom)
    with pytest.raises(OSError):
        cache.put("EURUSD", H, VALID)
    assert cache.get("EURUSD", H) == b"old"
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_c3_write_failure_leaves_no_final_file_and_no_temp(tmp_path, monkeypatch):
    cache = Bi5Cache(tmp_path / "cache")
    real_open = open

    class _Failing:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()
            return False

        def write(self, data):
            self.f.write(data[:3])
            raise OSError("disk full")

    monkeypatch.setattr(duka, "open", lambda p, m: _Failing(real_open(p, m)), raising=False)
    with pytest.raises(OSError):
        cache.put("EURUSD", H, VALID)
    assert not cache._path("EURUSD", H).exists()
    assert not list((tmp_path / "cache").rglob("*.tmp"))


def test_c3b_put_respects_umask_like_write_bytes(tmp_path):
    cache = Bi5Cache(tmp_path / "cache")
    cache.put("EURUSD", H, VALID)
    ref = tmp_path / "ref.bin"
    ref.write_bytes(VALID)
    assert (cache._path("EURUSD", H).stat().st_mode & 0o777) == (ref.stat().st_mode & 0o777)


# -- C4-C9: corrupt non-empty cache entries -----------------------------------

@pytest.mark.parametrize("kind", sorted(CORRUPT))
def test_c4_corrupt_entry_is_redownloaded_and_replaced(client, tmp_path, kind):
    cfg = _cfg(tmp_path)
    _seed(cfg, CORRUPT[kind])
    client.script = {"10h": [(200, VALID)]}
    with capture_logs() as logs:
        results, stats = _run(cfg)
    assert [e for e in logs if e["event"] == "dukascopy.cache_corrupt"]
    assert len(client.calls) == 1
    assert (stats.cached_hits, stats.downloaded, stats.failed) == (0, 1, 0)
    assert _path(cfg).read_bytes() == VALID
    assert results[H] == VALID
    assert _leftovers(cfg) == []


@pytest.mark.parametrize("outcomes, counter", [
    ([429, 429, 429], "failed"),                     # retry exhaustion
    ([(200, b"garbage")], "failed"),                 # re-download is corrupt too
    ([403], "failed"),                               # non-retryable status
    ([404], "empty"),                                # server says no data
    ([(200, b"")], "empty"),                         # empty 200
])
def test_c5_failed_or_empty_redownload_leaves_corrupt_entry(client, tmp_path, outcomes, counter):
    cfg = _cfg(tmp_path)
    seeded = CORRUPT["truncated_lzma"]
    _seed(cfg, seeded)
    client.script = {"10h": list(outcomes)}
    results, stats = _run(cfg)
    assert getattr(stats, counter) == 1 and stats.cached_hits == 0
    assert results == {}
    assert _path(cfg).read_bytes() == seeded        # never replaced by a marker or junk
    assert _leftovers(cfg) == []


def test_c6_tls_failure_on_redownload_leaves_corrupt_entry(client, tmp_path):
    cfg = _cfg(tmp_path)
    seeded = CORRUPT["random_bytes"]
    _seed(cfg, seeded)
    err = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED]")
    err.__cause__ = ssl.SSLCertVerificationError(1, "certificate verify failed")
    client.script = {"10h": [err]}
    with pytest.raises(duka.DukascopyTLSError):
        _run(cfg)
    assert _path(cfg).read_bytes() == seeded
    assert len(client.calls) == 1


def test_c7_valid_entry_is_served_without_request(client, tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, VALID)
    with capture_logs() as logs:
        results, stats = _run(cfg)
    assert client.calls == []
    assert (stats.cached_hits, stats.downloaded) == (1, 0)
    assert results[H] == VALID
    assert not [e for e in logs if e["event"] == "dukascopy.cache_corrupt"]


def test_c8_zero_byte_marker_is_still_an_empty_hour(client, tmp_path):
    cfg = _cfg(tmp_path)
    _seed(cfg, b"")
    with capture_logs() as logs:
        results, stats = _run(cfg)
    assert client.calls == []
    assert (stats.cached_hits, stats.failed) == (1, 0)
    assert results == {}
    assert _path(cfg).read_bytes() == b""
    assert not [e for e in logs if e["event"] == "dukascopy.cache_corrupt"]


# -- C9: fetch_ohlcv safety net -----------------------------------------------

def test_c9_fetch_safety_net_counts_corrupt_payload(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)
    h2 = H + timedelta(hours=1)

    async def fake_range(symbol, hours, config):
        stats = _DownloadStats(total=2)
        stats.downloaded = 2
        stats.completed = 2
        return {H: b"\x00corrupt", h2: VALID}, stats

    monkeypatch.setattr(duka, "_download_range", fake_range)
    with capture_logs() as logs:
        bars = DukascopyDataSource(config=cfg).fetch_ohlcv("EURUSD", H, h2)
    assert len(bars) > 0 and bars["timestamp_utc"].min() >= h2
    corrupt = [e for e in logs if e["event"] == "dukascopy.corrupt_payload"]
    assert corrupt and corrupt[0]["log_level"] == "warning"
    incomplete = [e for e in logs if e["event"] == "dukascopy.incomplete"]
    assert incomplete and incomplete[0]["failed_hours"] == 1


def test_c9b_no_incomplete_warning_when_all_payloads_valid(monkeypatch, tmp_path):
    cfg = _cfg(tmp_path)

    async def fake_range(symbol, hours, config):
        stats = _DownloadStats(total=1)
        stats.downloaded = stats.completed = 1
        return {H: VALID}, stats

    monkeypatch.setattr(duka, "_download_range", fake_range)
    with capture_logs() as logs:
        DukascopyDataSource(config=cfg).fetch_ohlcv("EURUSD", H, H)
    flagged = ("dukascopy.incomplete", "dukascopy.corrupt_payload")
    assert not [e for e in logs if e["event"] in flagged]
