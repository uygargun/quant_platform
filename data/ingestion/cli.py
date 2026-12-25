"""CLI entry point for data ingestion.

Usage:
    python -m quant_data.ingestion.cli \
        --source dukascopy \
        --symbols EURUSD XAUUSD XAGUSD \
        --timeframe 1m \
        --start 2024-01-01 \
        --end 2024-01-31

    # or via installed entry point:
    qd-download --source dukascopy --symbols EURUSD --start 2024-01-01 --end 2024-01-31

    # with tuning:
    qd-download --source dukascopy --symbols EURUSD --start 2020-01-01 --end 2024-12-31 \
        --concurrency 20 --timeout 60 --retries 5
"""

import argparse
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

from config.platform import DukascopyConfig, platform_settings as settings
from data.ingestion.dukascopy import DukascopyTLSError
from data.ingestion.registry import get_source
from utils.logger import get_logger, setup_logging
from data.storage.parquet import ParquetStore
from data.storage.watermark import get_watermark, set_watermark

log = get_logger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download historical market data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  qd-download --source dukascopy --symbols EURUSD XAUUSD \\
    --timeframe 1m --start 2024-01-01 --end 2024-01-31
  qd-download --source dukascopy --symbols XAGUSD \\
    --start 2023-06-01 --end 2023-06-30 --concurrency 20
        """,
    )
    parser.add_argument(
        "--source",
        required=True,
        choices=[
            "dukascopy", "twelve_data", "alpha_vantage",
            "oanda_practice", "yfinance_debug",
        ],
        help="Data provider to use",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        required=True,
        help="Canonical symbol(s) to download (e.g. EURUSD XAUUSD)",
    )
    parser.add_argument(
        "--timeframe",
        default="1m",
        choices=["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
        help="Bar timeframe (default: 1m)",
    )
    parser.add_argument(
        "--start", required=True, help="Start date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end", required=True, help="End date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Output directory (default: data/raw)",
    )

    # Provider tuning
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help="Max concurrent downloads (default: 10)",
    )
    parser.add_argument(
        "--timeout", type=float, default=None,
        help="HTTP timeout in seconds (default: 30)",
    )
    parser.add_argument(
        "--retries", type=int, default=None,
        help="Max retries per request (default: 3)",
    )
    parser.add_argument(
        "--cache-dir", default=None,
        help="Bi5 cache directory (default: data/cache/dukascopy)",
    )
    parser.add_argument(
        "--ssl-verify", action=argparse.BooleanOptionalAction, default=None,
        help="Verify the Dukascopy TLS certificate (default: on, or "
             "QD_DUKASCOPY__SSL_VERIFY). --no-ssl-verify is INSECURE: "
             "downloaded data could be altered in transit without detection",
    )
    parser.add_argument(
        "--incremental", action="store_true",
        help="Only fetch data after the last imported timestamp (watermark)",
    )

    return parser.parse_args(argv)


def _build_dukascopy_config(args: argparse.Namespace) -> DukascopyConfig:
    """Build DukascopyConfig from CLI args, falling back to settings."""
    base = settings.dukascopy
    return DukascopyConfig(
        concurrency=args.concurrency or base.concurrency,
        timeout=args.timeout or base.timeout,
        max_retries=args.retries or base.max_retries,
        retry_base_delay=base.retry_base_delay,
        cache_dir=Path(args.cache_dir) if args.cache_dir else base.cache_dir,
        # An explicit --ssl-verify / --no-ssl-verify wins over the settings.
        ssl_verify=base.ssl_verify if args.ssl_verify is None else args.ssl_verify,
    )


def _failed_summary(report: dict) -> str:
    hours = report["failed_hours"]
    return (f"  {len(hours)} of {report['total']} hours failed (not cached; re-run to "
            f"retry): {hours[0].isoformat()} .. {hours[-1].isoformat()}")


def main(argv: list[str] | None = None) -> None:
    setup_logging(settings.log_level)
    args = parse_args(argv)

    start = datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=UTC)
    end = datetime.strptime(args.end, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=UTC
    )

    # Build provider config from CLI args
    duka_config = _build_dukascopy_config(args) if args.source == "dukascopy" else None
    if duka_config is not None and not duka_config.ssl_verify:
        print("WARNING: TLS certificate verification is DISABLED for Dukascopy "
              "downloads (INSECURE): downloaded data could be altered in transit "
              "without detection.", file=sys.stderr)

    try:
        source = get_source(args.source, dukascopy_config=duka_config)
    except (ValueError, RuntimeError) as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)

    output_dir = args.output_dir or settings.raw_dir
    store = ParquetStore(base_dir=output_dir)

    any_failed = False
    for symbol in args.symbols:
        fetch_start = start
        fetch_end = end
        wm = None

        # Incremental mode: advance start to watermark + 1 minute
        if args.incremental:
            wm = get_watermark(
                source.source_name, symbol, args.timeframe, Path(str(output_dir))
            )
            if wm is not None:
                fetch_start = wm + timedelta(minutes=1)
                if fetch_start >= fetch_end:
                    print(f"\n  {symbol}: already up to date (watermark: {wm.isoformat()})")
                    continue

        print(f"\n{'='*60}")
        print(f"Downloading {symbol} from {args.source}")
        print(f"  Period: {fetch_start.date()} to {fetch_end.date()}")
        if args.incremental:
            print("  Mode: incremental")
        print(f"  Timeframe: {args.timeframe}")
        if args.source == "dukascopy" and duka_config:
            print(f"  Concurrency: {duka_config.concurrency}")
            print(f"  Cache: {duka_config.cache_dir}")
        print(f"{'='*60}")

        try:
            df = source.fetch_ohlcv(symbol, fetch_start, fetch_end, args.timeframe)
        except DukascopyTLSError as e:
            # Never retried, never written: stop with a nonzero exit status.
            print(f"\nError: {e}", file=sys.stderr)
            log.error("cli.tls_verification_failed", symbol=symbol)
            sys.exit(1)
        except Exception as e:
            err_msg = str(e) or f"{type(e).__name__} (no details)"
            print(f"\nFailed to fetch {symbol}: {err_msg}", file=sys.stderr)
            log.error("cli.fetch_failed", symbol=symbol, error=err_msg)
            continue

        # Hours that failed (not cached; a re-run requests them again).
        report = getattr(source, "last_fetch_report", None) or {}
        failed_hours = report.get("failed_hours") or []
        if failed_hours:
            any_failed = True

        if df.is_empty():
            print(f"  No data returned for {symbol}")
            if failed_hours:
                print(_failed_summary(report))
            continue

        print(f"  Received {len(df)} bars")

        written = store.write(df, source.source_name, symbol, args.timeframe)
        for path in written:
            print(f"  Saved: {path}")

        if failed_hours:
            print(_failed_summary(report))

        # Update watermark to the latest timestamp we just wrote. Incremental
        # mode never moves it past the first failed hour (so the next incremental
        # run requests that hour again) and never before the previous watermark.
        latest_ts = df["timestamp_utc"].max()
        if latest_ts is not None:
            new_wm = latest_ts
            if args.incremental and failed_hours:
                new_wm = min(latest_ts, failed_hours[0] - timedelta(minutes=1))
                if wm is not None:
                    new_wm = max(new_wm, wm)
            set_watermark(
                source.source_name, symbol, args.timeframe,
                new_wm, Path(str(output_dir)),
            )

        print(f"  Done: {symbol}")

    print(f"\nAll downloads complete. Data saved to: {output_dir}")
    if any_failed:
        print("Completed with failed hours (see above); exit status 3.", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
