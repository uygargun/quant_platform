# Quickstart

## 1. What this platform is

A research and backtesting platform. It has no broker connection, no order
execution and no live trading. APPROVED / REVIEW / REJECTED verdicts are
**uncalibrated research indicators**, not validated statistical decisions (C-07).

## 2. Install (Python 3.11 or later)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
qp --help
```

Run `qp` from the repository root: the default `data/...` paths below are
relative to the current directory, and saved runs record CSV paths as you typed
them (so `qp reproduce` must also run from the same directory). Saved-run
storage is always under the repository's `storage/` unless overridden.

## 3. Where data and runs are stored

| What | Default location | Override |
|---|---|---|
| Market data | `data/raw`, `data/silver`, `data/gold` | `QD_RAW_DIR`, `QD_SILVER_DIR`, `QD_GOLD_DIR` (set each one; `QD_DATA_DIR` does not move them) |
| Data catalog | `data/catalog.db` | `QD_CATALOG_DB` |
| Saved runs | `storage/runs.db`, with Parquet artifacts in `storage/artifacts/` | `BACKTEST_RUNS_DB` (artifacts go in an `artifacts/` directory next to it) |

- Overrides can be set in your shell or in `.env`.
- `qp run`, `montecarlo`, `optimize` and `research` save every run
  automatically. Use `qp --no-persist <command> …` to skip saving
  (`--no-persist` must come before the command).
- Dukascopy is the only implemented download source; the other `--source`
  choices listed by `qp download --help` are not implemented. Read the
  data-provider limitations in section 9 before relying on it.

## 4. Import and validate data

Validate a CSV without writing anything:

```bash
qp import-csv --source sample --symbol BTCUSD --timeframe 1h \
  --input data/sample.csv --ts-column Date \
  --col-open Open --col-high High --col-low Low --col-close Close --col-volume Volume \
  --dry-run
```

- Timestamp and OHLC column names must match exactly, including case (the
  defaults are lowercase `timestamp`, `open`, `high`, `low`, `close`). If the
  volume column is not found, volume is silently set to 0.
- `--ts-format` (default `%Y-%m-%d %H:%M:%S`) and `--ts-tz` (default `UTC`)
  describe the timestamps.
- The dry run validates and reports the row count. It still ends with
  "Done. Imported N rows.", but nothing is written.
- Without `--dry-run`, the import writes partitioned Parquet files and import
  metadata under `data/raw` (or `--output-dir`). It does **not** register them in
  the catalog: `qp validate-catalog` will not list them, and the CLI offers no
  way to obtain a catalog generation ID for `DatasetRef`.
- Imported data at a timeframe other than 1m currently cannot be backtested via
  `lake://source/symbol/timeframe` (the loader builds other timeframes from 1m
  data). Backtest the CSV file directly instead.
- To inspect the lake: `qp lake-summary`, `qp gap-report`, `qp lake-audit` and
  `qp validate-catalog` (each has `--help`).
- A CSV can also be backtested directly without importing. Such runs have no
  catalog lineage (the `--validate` report lists "Dataset lineage" as missing
  evidence), which is fine for exploration. They can still be **Reproducible**:
  the file's hash is saved and re-checked by `qp reproduce`.

## 5. Run a backtest

```bash
qp list
qp run sma_cross data/btc_daily_2025.csv
qp run sma_cross data/btc_daily_2025.csv --param fast=10 --param slow=30 --validate
qp run sma_cross data/btc_daily_2025.csv --json
```

- `data/btc_daily_2025.csv` holds 364 daily BTC bars (2025). `sma_cross`
  (defaults `fast=20`, `slow=50`) needs `slow - 1` warm-up bars before its
  first signal, so very short files produce no trades.
- `--commission` and `--slippage` are percent of notional: `0.05` means 0.05%
  (5 bps). The defaults are 0.05 and 0.02.
- `--validate` prints an approval verdict together with the C-07 notice.

## 6. Saved runs

- **`qp history`** lists the newest **Reproducible** saved runs (default 20;
  `--limit`, `--type`, `--strategy`).
- **`qp history --all`** also lists runs marked **Saved, not reproducible** and
  **Legacy**, with the status label in a `Status` column. The table does **not**
  show the reasons; use `qp history --all --json` (field `status_reasons`) or
  open the run in the dashboard.
- **Hidden counts** are printed to stderr. History scans at most the newest
  5,000 saved runs and prints "Older runs may not have been scanned." when it
  reaches that limit.
- **Legacy** runs were saved before reproducibility manifests. They may come
  from older code or from past test runs, and they cannot be reproduced.
- **In the dashboard:** *History & Compare → Browse History*, choose *Saved
  Runs* and tick **Show non-reproducible and legacy runs**. The selected run's
  detail view lists the reasons. *Compare Runs* uses only the current
  session's runs.

## 7. Reproduce a saved run

```bash
qp reproduce <run_id>
qp reproduce <run_id> --json
```

**What "Reproducible" means:** the saved manifest contains what is needed to
**rebuild** the run (complete configuration, deterministic settings, a recorded
data identity). It is not by itself a guarantee that the result will match.
When you run `qp reproduce`:

- the **data is re-verified** first; a changed or missing data file means the
  run is **refused**;
- the run is **re-executed on the code currently in your working tree**. The
  code state is not compared, so if the code changed since the original run the
  results may legitimately differ. Reproduction is not bit-for-bit across code
  versions;
- the result is compared **exactly** with the original (configuration hash,
  data identity, metrics, run-specific results, and the equity curve and
  trades when the original saved them).

| Result | Exit code | Meaning |
|---|---|---|
| IDENTICAL | 0 | every applicable item was compared and is exactly equal |
| DIFFERENT | 1 | at least one item differs; the differences are listed |
| ERROR | 2 | usage error, persistence disabled, or unknown run ID |
| REFUSED | 3 | legacy or not-reproducible run, or the source data changed or is missing |
| INCOMPLETE | 4 | something could not be compared; never reported as identical |
| FAILED | 5 | the rebuild, execution or comparison step failed; the step and error are shown |

- The reproduction is saved as a **new** run; the original is never modified.
- Runs with random elements are reproducible only when seeded:
  `qp montecarlo … --seed N`, `qp research … --seed N`.

## 8. Other workflows

```bash
qp optimize sma_cross data/btc_daily_2025.csv --grid fast=5,10,20 --grid slow=30,50
qp montecarlo sma_cross data/btc_daily_2025.csv --paths 1000 --seed 7
qp research data/btc_daily_2025.csv --trials 20 --seed 7
qp dashboard              # http://localhost:8501
qp api --port 8000        # interactive docs at http://localhost:8000/docs
```

Bayesian optimisation is available in the dashboard and the API
(`POST /optimize/bayesian`). Walk-forward and portfolio optimisation are
available **in the dashboard only**.

## 9. Limitations

Items marked *unverified* have not been checked against an independent
reference; the others are confirmed from the code.

### Data provider (Dukascopy)

- Dukascopy is the only implemented download provider. Twelve Data, Alpha
  Vantage and OANDA raise "not yet implemented" even with an API key.
- TLS certificate verification is **on by default** for Dukascopy downloads
  (certifi CA bundle; the server name is checked). If a certificate fails
  verification, the download stops with exit code 1: the failing hour is not
  retried and not cached, there is no automatic fallback to unverified
  downloads, and no data or watermark is written for the symbol being
  downloaded. Hours that were already downloaded and verified may remain in the
  cache. Symbols completed before the failure keep their data and watermarks
  (which may include cached or previously written data of unknown verification
  status).
- Opting out is explicit and **insecure** (downloaded data could then be
  altered in transit without detection): `qp download --no-ssl-verify`, or
  `QD_DUKASCOPY__SSL_VERIFY=false` in your shell or `.env`. When verification is
  off, `qp download` prints an INSECURE warning to stderr; the Python API logs a warning
  (`dukascopy.ssl_verify_disabled`) through structlog, which is printed to
  stdout by default unless structlog is configured to filter out warnings. Precedence for `qp download`: an
  explicit `--ssl-verify` / `--no-ssl-verify` (the last one given wins)
  overrides `QD_DUKASCOPY__SSL_VERIFY` set in the shell, which overrides a value
  in the `.env` found by python-dotenv (normally the repository root; in
  interactive sessions, the nearest one at or above the current directory),
  which overrides the default (on). In Python, an
  explicitly supplied `DukascopyConfig` is used as-is (its `ssl_verify` defaults
  to on and the environment variable is not read); otherwise
  `DukascopyDataSource()` uses `platform_settings.dukascopy`, which reads the
  environment settings when the platform settings are first loaded: the shell
  first, then the `.env` found by python-dotenv (normally the repository root; in
  interactive sessions, the nearest one at or above the current directory).
- Downloaded `.bi5` files are cached (`data/cache/dukascopy`) and reused without
  contacting the server. Downloads made **before** verification became the
  default left two kinds of data whose TLS verification status is **unknown**:
  the cached `.bi5` files in `data/cache/dukascopy`, and the bars already
  written to `data/raw`. Neither is **re-verified automatically**. Cached hours
  are served as they are even when verification is now on, and existing
  `data/raw` files are not re-checked. The same applies to anything downloaded
  with verification turned off (`--no-ssl-verify` or
  `QD_DUKASCOPY__SSL_VERIFY=false`): it goes to the same cache and `data/raw`,
  and later downloads, even with verification on, reuse those cached files
  without re-verifying them.
- Bars are built from the bid/ask midpoint. Tick-to-bar aggregation, the
  bid/ask choice and DST handling are *unverified*: the offline check against
  known `.bi5` files (G-04) has not been done. Treat downloaded data as
  research data, not as verified or production-grade data.

### Data loading and lineage

- Imported or downloaded data at a timeframe other than 1m cannot currently be
  loaded through `lake://` (other timeframes are built from 1m data). Use 1m
  data. For an import, you can backtest the original CSV directly instead; a
  directly loaded CSV needs a `date` column and `open`, `high`, `low`, `close`,
  `volume` columns (any case), because the importer's `--ts-column` / `--col-*`
  mappings do not apply. Downloaded non-1m data currently has no supported load
  path.
- Imports and downloads do not register catalog generations, so they have no
  catalog lineage. There are no point-in-time data or immutable-lineage
  guarantees.

### Methodology

- Approval and robustness verdicts are uncalibrated (C-07); calibration of the
  statistical verdicts is incomplete.
- Walk-forward supports an embargo gap (default 0 bars) but no purging (E-03).
- Research mode's candidate correlation screen sees the walk-forward
  out-of-sample fold prices (not the locked holdout); a fix is pending (N-14).
- RSI uses pandas exponential smoothing (`ewm(alpha=1/period)`), not Wilder's
  SMA-seeded smoothing; values differ mainly in the first bars (B-12).
- Daily bars built by the platform (resampling, Dukascopy aggregation) cut at
  UTC midnight. For FX this creates a short Sunday bar each week instead of
  the usual 17:00 New York roll (B-13).
- Corporate actions (splits, dividends) are not handled. Equity data must be
  adjusted before loading (D-06).
- Fidelity of OTT, AlphaTrend and the related TradingView-derived indicators to
  their original definitions has not been independently established (G-01).

### Interfaces and configuration

- The CLI and API set only capital, commission and slippage for single runs.
  Cost models, risk controls and most other engine settings (including
  `periods_per_year`, so annualised metrics use the inferred bar frequency) are
  available in the dashboard and the Python API only (E-01, E-02); financing
  rates, the rebalance band and `max_gross_leverage` are Python API only.
  Exception:
  optimize grids and Bayesian spaces (CLI `--grid`, API `param_grid` /
  `param_space`) treat the keys `stop_loss_pct`, `take_profit_pct` and
  `position_mode` as engine settings to search, not as strategy parameters.
- Python API: an explicit `BacktestConfig.cost_model` replaces `commission_pct`
  / `slippage_pct`, which are then ignored. Dashboard: the spread, volatility
  slippage and square-root impact models charge the entered commission and
  replace only the slippage.
- Multi-asset backtests are **Python API only** (`Backtester.run_multi(prices,
  signals)` with dicts of DataFrames sharing one index). They are not available
  in the CLI, dashboard or API, and are not saved.
- There is no CLI walk-forward command.
- Single-asset runs reject a `RiskManager` whose `max_leverage` is below its
  `max_position_weight` (N-12).

### Reproducibility

- Runs saved before reproducibility manifests are Legacy.
- Runs on `lake://` data (or a directory) do not record a data hash, so they
  are saved as **Saved, not reproducible** and `qp reproduce` refuses them
  (exit 3).
- A CSV run can be reproduced only while the original file is unchanged and
  still at the recorded path; the path is stored as typed, so run
  `qp reproduce` from the same directory.
- Code state is not compared: reproduction re-runs on the current working
  tree (see section 7).

## 10. Testing safely

**Never run `pytest` directly in this repository.** Always use the isolated
runner (macOS):

```bash
python .claude/skills/quant-verify/scripts/safe_pytest.py -q                      # full suite
python .claude/skills/quant-verify/scripts/safe_pytest.py tests/test_backtest.py -q
python .claude/skills/quant-verify/scripts/safe_pytest.py --run path/to/script.py
ruff check .
```

- **On macOS** the runner uses the kernel sandbox (`/usr/bin/sandbox-exec`) to
  block every write under `data/` and `storage/`, for the tests and every
  process they start. It also redirects the catalog, lake and run store to a
  temporary directory, then checks that nothing protected changed.
- **Exit codes:** the test result if isolation held; **3** if protected state
  changed or a real path was used (stop and investigate); **4** if it refused
  to run.
- **Without the macOS sandbox** (for example on Linux) it refuses with exit 4.
  `--allow-unsandboxed` runs anyway with **only** redirection and
  after-the-fact detection, **with no write blocking**. That is **not
  equivalent protection**; use it only as a deliberate, informed decision.
