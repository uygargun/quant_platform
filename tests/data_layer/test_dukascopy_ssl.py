"""R7 Batch 3a: Dukascopy TLS certificate verification is on by default.

Offline only: the HTTP client is replaced by fakes, so no network is used and
every cache directory lives under ``tmp_path``.

Definition checked: a download either verifies the server certificate, or the
user has explicitly opted out (``--no-ssl-verify`` / ``QD_DUKASCOPY__SSL_VERIFY
=false`` / ``DukascopyConfig(ssl_verify=False)``), which is warned about. A
certificate-verification failure is never retried, never cached, never turned
into an empty result and makes the CLI exit with status 1. There is no
automatic fallback to unverified TLS.

Precedence: explicit CLI flag > QD_DUKASCOPY__SSL_VERIFY (shell or .env) >
default True; for the Python API, an explicit DukascopyConfig > platform
settings > default True.

T1-T10 are below. T11 (existing behaviour unchanged) is the existing suites
test_dukascopy.py, test_pipeline_e2e.py and test_registry.py, run alongside.
T6 builds the httpx -> ssl exception chain by hand; the real httpx/httpcore
wrapping (ConnectError from httpcore.ConnectError from SSLCertVerificationError)
was confirmed separately against a local TLS stack during review.
"""

import asyncio
import ssl
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx
import polars as pl
import pytest
from structlog.testing import capture_logs

import data.ingestion.cli as cli
import data.ingestion.dukascopy as duka
from config.platform import DukascopyConfig, PlatformSettings
from data.ingestion.dukascopy import DukascopyDataSource, _download_range

_HOUR = datetime(2024, 1, 2, 10, tzinfo=UTC)
_CLI_BASE = ["--source", "dukascopy", "--symbols", "EURUSD",
             "--start", "2024-01-02", "--end", "2024-01-02"]


class _RecordingClient:
    """Stands in for httpx.AsyncClient: records its kwargs; ``get`` runs ``behaviour``."""

    instances: list["_RecordingClient"] = []
    behaviour = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls = 0
        _RecordingClient.instances.append(self)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        self.calls += 1
        return type(self).behaviour(url)


@pytest.fixture
def fake_client(monkeypatch):
    _RecordingClient.instances = []
    _RecordingClient.behaviour = None
    monkeypatch.setattr(duka.httpx, "AsyncClient", _RecordingClient)
    return _RecordingClient


def _cert_error(url):
    err = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    err.__cause__ = ssl.SSLCertVerificationError(
        1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate")
    raise err


def _plain_connect_error(url):
    raise httpx.ConnectError("connection refused")


def _config(tmp_path: Path, **kw) -> DukascopyConfig:
    return DukascopyConfig(cache_dir=tmp_path / "cache", max_retries=3,
                           retry_base_delay=0.0, **kw)


# -- T1: secure default ------------------------------------------------------

def test_t1_config_verifies_by_default():
    assert DukascopyConfig().ssl_verify is True


# -- T2: environment ---------------------------------------------------------

@pytest.mark.parametrize("value, expected", [("false", False), ("true", True),
                                             ("0", False), ("1", True)])
def test_t2_env_sets_ssl_verify(monkeypatch, value, expected):
    monkeypatch.setenv("QD_DUKASCOPY__SSL_VERIFY", value)
    assert PlatformSettings().dukascopy.ssl_verify is expected


def test_t2_env_unset_defaults_to_verify(monkeypatch):
    monkeypatch.delenv("QD_DUKASCOPY__SSL_VERIFY", raising=False)
    assert PlatformSettings().dukascopy.ssl_verify is True


# -- T3: CLI precedence ------------------------------------------------------

@pytest.mark.parametrize("base, flags, expected", [
    (True, ["--no-ssl-verify"], False),             # CLI off beats env/default on
    (False, ["--ssl-verify"], True),                # CLI on beats env off
    (True, [], True),                               # no flag: env/default value
    (False, [], False),
    (False, ["--no-ssl-verify", "--ssl-verify"], True),   # last flag wins
    (True, ["--ssl-verify", "--no-ssl-verify"], False),
])
def test_t3_cli_flag_overrides_environment(monkeypatch, base, flags, expected):
    monkeypatch.setattr(cli, "settings",
                        SimpleNamespace(dukascopy=DukascopyConfig(ssl_verify=base)))
    args = cli.parse_args(_CLI_BASE + flags)
    assert cli._build_dukascopy_config(args).ssl_verify is expected


# -- T4: direct constructor --------------------------------------------------

@pytest.mark.parametrize("setting", [True, False])
def test_t4_direct_constructor_uses_platform_settings(monkeypatch, setting):
    monkeypatch.setattr(duka, "platform_settings",
                        SimpleNamespace(dukascopy=DukascopyConfig(ssl_verify=setting)),
                        raising=False)
    assert DukascopyDataSource().config.ssl_verify is setting


def test_t4_explicit_config_wins_over_settings(monkeypatch):
    monkeypatch.setattr(duka, "platform_settings",
                        SimpleNamespace(dukascopy=DukascopyConfig(ssl_verify=True)),
                        raising=False)
    src = DukascopyDataSource(config=DukascopyConfig(ssl_verify=False))
    assert src.config.ssl_verify is False


def test_t4_default_constructor_verifies(monkeypatch):
    # Fresh settings with no override, so a user's shell or .env cannot leak in.
    monkeypatch.delenv("QD_DUKASCOPY__SSL_VERIFY", raising=False)
    monkeypatch.setattr(duka, "platform_settings", PlatformSettings())
    assert DukascopyDataSource().config.ssl_verify is True


# -- T5: the client actually verifies ----------------------------------------

def test_t5_client_gets_verifying_ssl_context(fake_client, tmp_path):
    asyncio.run(_download_range("EURUSD", [], _config(tmp_path)))
    verify = fake_client.instances[0].kwargs["verify"]
    assert isinstance(verify, ssl.SSLContext)
    assert verify.verify_mode == ssl.CERT_REQUIRED
    assert verify.check_hostname is True


def test_t5_explicit_opt_out_disables_verification(fake_client, tmp_path):
    asyncio.run(_download_range("EURUSD", [], _config(tmp_path, ssl_verify=False)))
    assert fake_client.instances[0].kwargs["verify"] is False


# -- T6: certificate failure -------------------------------------------------

def test_t6_cert_failure_raises_without_retry_or_cache(fake_client, tmp_path):
    fake_client.behaviour = staticmethod(_cert_error)
    cfg = _config(tmp_path)
    src = DukascopyDataSource(config=cfg)
    with pytest.raises(duka.DukascopyTLSError) as exc:
        src.fetch_ohlcv("EURUSD", _HOUR, _HOUR)
    msg = str(exc.value)
    assert "certificate verification failed" in msg
    assert "--no-ssl-verify" in msg and "QD_DUKASCOPY__SSL_VERIFY=false" in msg
    assert "INSECURE" in msg
    assert isinstance(exc.value.__cause__, httpx.ConnectError)
    assert fake_client.instances[0].calls == 1          # not retried
    assert not (tmp_path / "cache").exists() or not any((tmp_path / "cache").rglob("*.bi5"))


def test_t6_tls_error_is_not_an_oserror():
    # fetch_ohlcv swallows OSError (and ssl.SSLError is an OSError); the dedicated
    # error must not be one, or it would become an empty result.
    assert not issubclass(duka.DukascopyTLSError, OSError)


# -- T7: other connection errors keep the existing retry behaviour -----------

def test_t7_plain_connect_error_is_retried_and_counted_failed(fake_client, tmp_path):
    fake_client.behaviour = staticmethod(_plain_connect_error)
    cfg = _config(tmp_path)
    df = DukascopyDataSource(config=cfg).fetch_ohlcv("EURUSD", _HOUR, _HOUR)
    assert df.is_empty()
    assert fake_client.instances[0].calls == cfg.max_retries


# -- T8: CLI exit status on a TLS failure ------------------------------------

class _FakeStore:
    writes: list = []

    def __init__(self, base_dir):
        pass

    def write(self, *a, **k):
        _FakeStore.writes.append(a)
        return []


def _patch_cli(monkeypatch, fetch, base_verify=True):
    _FakeStore.writes = []
    watermarks = []
    monkeypatch.setattr(cli, "settings", SimpleNamespace(
        dukascopy=DukascopyConfig(ssl_verify=base_verify), raw_dir=Path("unused"),
        log_level="INFO"))
    monkeypatch.setattr(cli, "get_source", lambda name, dukascopy_config=None:
                        SimpleNamespace(source_name="dukascopy", fetch_ohlcv=fetch))
    monkeypatch.setattr(cli, "ParquetStore", _FakeStore)
    monkeypatch.setattr(cli, "set_watermark", lambda *a, **k: watermarks.append(a))
    return watermarks


def test_t8_cli_exits_1_on_tls_failure(monkeypatch, capsys, tmp_path):
    def fetch(*a, **k):
        raise duka.DukascopyTLSError("TLS certificate verification failed for test")
    watermarks = _patch_cli(monkeypatch, fetch)
    with pytest.raises(SystemExit) as exc:
        cli.main(_CLI_BASE + ["--output-dir", str(tmp_path)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "certificate verification failed" in err
    assert _FakeStore.writes == [] and watermarks == []


# -- T9 / T10: warning whenever verification is off, and only then -----------

def test_t9_download_logs_warning_when_disabled(fake_client, tmp_path):
    with capture_logs() as logs:
        asyncio.run(_download_range("EURUSD", [], _config(tmp_path, ssl_verify=False)))
    events = [e for e in logs if e["event"] == "dukascopy.ssl_verify_disabled"]
    assert events and events[0]["log_level"] == "warning"


@pytest.mark.parametrize("flags, base", [(["--no-ssl-verify"], True), ([], False)])
def test_t9_cli_prints_insecure_warning(monkeypatch, capsys, tmp_path, flags, base):
    _patch_cli(monkeypatch, lambda *a, **k: pl.DataFrame(), base_verify=base)
    cli.main(_CLI_BASE + flags + ["--output-dir", str(tmp_path)])
    err = capsys.readouterr().err
    assert "INSECURE" in err and "verification is DISABLED" in err


def test_t10_no_warning_when_verification_on(fake_client, monkeypatch, capsys, tmp_path):
    with capture_logs() as logs:
        asyncio.run(_download_range("EURUSD", [], _config(tmp_path)))
    assert not [e for e in logs if e["event"] == "dukascopy.ssl_verify_disabled"]
    _patch_cli(monkeypatch, lambda *a, **k: pl.DataFrame(), base_verify=True)
    cli.main(_CLI_BASE + ["--output-dir", str(tmp_path)])
    assert "INSECURE" not in capsys.readouterr().err
