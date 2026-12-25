# Quant Research & Backtesting Platform

A quantitative research and backtesting platform for market-data ingestion,
strategy research, backtesting, optimisation, statistical validation and
experiment persistence. **It is under active development.** It is research
infrastructure, not a live trading system, and its results are research
indicators, not investment advice.

Start with the [Quickstart](docs/quickstart.md). The full, maintained list of
limitations is in [Quickstart section 9](docs/quickstart.md#9-limitations).

## Vision and current status

The long-term goal is an **autonomous quant research assistant** that can
analyse market data, generate research hypotheses, develop and evaluate trading
strategies, run backtests, perform risk and statistical validation, suggest new
research directions, and produce reproducible, auditable research outputs.

**That assistant does not exist yet.** What exists today is the foundation it
would build on:

| Capability | Status |
|---|---|
| Data ingestion (CSV/HistData import, Dukascopy download) and a local data lake | Implemented |
| Single-asset backtesting with costs, stops and risk controls | Implemented |
| Grid and Bayesian optimisation, walk-forward, Monte Carlo | Implemented |
| Automated candidate-strategy research pipeline (indicator combinations) | Implemented; statistical verdicts uncalibrated |
| Statistical validation (deflated Sharpe, permutation tests, cost sensitivity, regimes) | Implemented; calibration incomplete |
| Saved runs with reproducibility manifests | Implemented, with limits |
| Hypothesis generation, autonomous research planning, research suggestions | **Not implemented** (long-term vision) |

## Architecture

```text
quant_platform/
+-- cli.py             # `qp` entry point (data commands + launchers; backtest commands from main.py)
+-- main.py            # Backtest subcommands: run, montecarlo, optimize, research, list, history, reproduce
+-- streamlit_app.py   # Dashboard launcher (UI lives in ui/)
+-- config/            # BacktestConfig, PositionMode, platform settings (QD_ env vars)
+-- data/              # Ingestion, lake storage, catalog, cleaning, query, research features
+-- engine/            # Backtester, Numba kernel, costs, risk, metrics, optimisers, walk-forward,
|                      #   Monte Carlo, validation, regimes, approval, portfolio optimisation
+-- indicators/        # Trend, momentum, mean-reversion, volatility and OTT-family indicators
+-- strategy/          # SMACross, RSI, DonchianBreakout, ZScoreMeanReversion, IndicatorCombo
+-- research/          # Candidate strategy generation and research pipeline
+-- models/            # Contract models (DatasetRef, manifests, data requirements)
+-- services/          # Typed request/response services; the only Polars -> pandas bridge
+-- storage/           # SQLite experiment store, manifests, run status, artifacts
+-- api/               # FastAPI layer over the services
+-- ui/                # Streamlit dashboard (10 tabs)
+-- docs/              # MkDocs documentation
+-- utils/             # Logging helpers
+-- tests/             # Test suite (run only through the isolated runner; see Testing)
```

- **Data layer (Polars).** A local lake with raw / silver / gold layers stored as
  Hive-partitioned Parquet with atomic writes and file locking. Gold holds
  derived data such as resampled timeframes. A SQLite catalog provides lineage
  and snapshot tooling, but it is currently populated only by the gold resample
  cache; imports and downloads are **not** catalogued.
- **Bridge.** `services/data_service.py` converts lake data to pandas for the
  engine (`lake://source/symbol/timeframe` URIs, CSV or Parquet files).
- **Backtest layer (pandas + Numba).** A holdings-based, bar-by-bar engine with a
  Numba kernel and a Python path that are kept behaviourally identical.
- **Services, CLI, API, dashboard.** CLI -> service -> engine; the FastAPI API
  and the Streamlit dashboard use the same services.
- **Experiment store.** Runs from the CLI, dashboard and API are saved
  automatically to SQLite with metrics, trades, equity artifacts and a
  reproducibility manifest (`qp --no-persist ...` skips saving).
- **Verification tooling.** An isolated test runner and invariant, causality and
  null-calibration check scripts live under `.claude/skills/quant-verify/`.

## Data sources and data integrity

**Supported inputs**

- **CSV import** (`qp import-csv`) and **HistData** CSV/ZIP import
  (`qp import-histdata`), plus `qp bulk-import`.
- **Dukascopy download** (`qp download`): the only implemented download
  provider. Twelve Data, Alpha Vantage and OANDA are stubs that raise "not yet
  implemented".
- **Direct files** for backtests: CSV with a `date` column and `open`, `high`,
  `low`, `close`, `volume`, or Parquet.
- Inspection: `qp lake-summary`, `qp gap-report`, `qp lake-audit`, and the
  dashboard's Data Explorer.

**Dukascopy**

- Downloads use Dukascopy's **hourly** tick endpoint (one `.bi5` file per hour),
  cache the files locally, and aggregate ticks into bars from the bid/ask
  midpoint. Daily per-file tick sources are **not** supported; their
  integration is a separate, unfinished validation workstream.
- TLS certificate verification is **on by default**. Opting out
  (`--no-ssl-verify` or `QD_DUKASCOPY__SSL_VERIFY=false`) is explicit and
  insecure. Downloads made before TLS certificate verification became the
  default left cached `.bi5` files (`data/cache/dukascopy`) and bars in `data/raw` whose TLS verification status
  is unknown; neither is re-verified automatically. The same applies to
  anything downloaded with verification turned off; later downloads reuse such
  cached files without re-verification.
- Hours whose download fails after retries are reported, are not cached, and
  make `qp download` finish with **exit status 3**; with `--incremental`, the
  watermark never moves past the first failed hour, so a re-run requests it
  again. Cache writes are atomic, and corrupt cached files are detected and
  re-downloaded.
- Tick-to-bar aggregation, the bid/ask choice and DST handling are **not yet
  verified against independent reference data** (G-04). Offline
  characterisation tests pin the current behaviour, but they use synthetic
  data. Treat downloaded data as research data.

**Timestamps**

- Timestamps are UTC. Bars are labelled at their **window start**.
- Daily bars built by the platform cut at UTC midnight; for FX this creates a
  short Sunday bar each week instead of the usual 17:00 New York roll (B-13).
- Known defect: in the Python API, timezone-aware non-UTC start/end times for
  Dukascopy downloads are not converted to UTC (the CLI is unaffected).

**Volume in FX**

- FX sources provide **no traded volume**. HistData volume is zero-filled;
  Dukascopy "volume" is quoted bid/ask liquidity, not traded volume. The
  platform's data-capability check records this, but the volume-based fill
  gate still reads a positive Dukascopy volume column, so volume limits on FX
  data should not be interpreted as liquidity constraints.

**Data quality and lineage**

- Imports enforce a schema, clean and de-duplicate rows; `qp lake-audit` and
  `qp gap-report` check stored data.
- Data imported or downloaded at timeframes other than 1m cannot be loaded
  through `lake://`. There are **no point-in-time or immutable-lineage
  guarantees**. Corporate actions are not handled (D-06).

**Catalogued data loading**

`load_bundle(dataset_ref=DatasetRef(...))` loads data by catalog generation and
reports `bundle.lineage_status` and `bundle.dataset_lineage`. The CLI does not
create catalog generations: imports and downloads write uncatalogued Parquet.
The only code path that registers one is the gold resample cache written by the
Python function `data.research.generate_timeframe()` from 1m raw data; that path
is not yet documented or verified as a user workflow. A `DatasetRef` without a
matching catalog generation fails with "DatasetRef: no catalog ...". For now,
backtest CSV files directly (see the
[Quickstart](docs/quickstart.md#4-import-and-validate-data)).

Legacy `data_path` workflows still work for demos and notebooks, but are marked as
`unsafe_legacy_path` and should not be treated as institutionally approved research.

## Backtesting methodology

- **Timing:** a signal at the close of bar N is filled at the open of bar N+1;
  there is no same-bar execution.
- **Stops:** stop-loss and take-profit are checked intrabar. A gap through a
  level exits at the open; a triggered stop becomes a pending exit at the next
  open. See [Parameters](docs/parameters.md) for the exact rules and the
  same-side re-entry block.
- **Accounting:** holdings-based (cash plus positions marked to market), with
  `pyramiding` and `one_position_only` position modes and continuous or binary
  signal modes.
- **Costs:** zero, flat (bps), half-spread, volatility-adjusted slippage and
  square-root market impact models. Requests, CLI, API and dashboard take
  commission and slippage as **percent of notional** (0.05 = 0.05% = 5 bps).
- **Risk controls:** volatility targeting, position and leverage limits,
  drawdown-based exposure reduction, Kelly sizing; optional volume limits and
  financing (Python API).
- **Benchmark:** a single-asset backtest also runs, by default, a buy-and-hold
  benchmark through the same engine, timing and costs (without the risk
  manager, stops or rebalancing), and reports alpha, beta, information ratio
  and tracking error against it.
- **Reports:** the Backtest, Optimization, Bayesian Opt and Walk-Forward
  dashboard tabs export standalone HTML reports.
- **Multi-asset:** `Backtester.run_multi` in the Python API only; not saved.
- **Optimisation:** grid search and Bayesian (Optuna TPE) search over strategy
  parameters, with parallel jobs; grids can also search stop-loss, take-profit
  and position mode. See the [API reference](docs/api-reference.md) for the
  request fields.

These behaviours are covered by tests, including engine-invariant checks, but
financial correctness is **not certified** and the platform is not production
trading software.

## Statistical validation

**Implemented**

- Sharpe standard errors, probabilistic and **deflated Sharpe** ratios with
  trial accounting.
- **Permutation tests**, cost-sensitivity analysis, in-sample vs out-of-sample
  degradation and parameter stability.
- **Walk-forward** optimisation with an optional embargo gap.
- **Monte Carlo** block bootstrap and circular-shift simulations.
- **Regime** classification, per-regime metrics and a robustness score.
- An **approval** report (`StrategyValidator`) that combines this evidence.

**Known limitations**

- Approval and robustness verdicts are **uncalibrated** (C-07): treat them as
  research indicators, not decisions.
- Walk-forward has **no purging**; the embargo defaults to 0 bars (E-03). In
  `ValidationConfig` (walk-forward parameters and embargo settings, default 0
  bars), the `method` default is named `purged_walkforward`, but no purging is
  implemented (E-03).
- In research mode the candidate correlation screen sees out-of-sample fold
  prices; a fix is pending (N-14).
- RSI uses exponential rather than Wilder's SMA-seeded smoothing (B-12); the
  fidelity of the TradingView-derived indicators (OTT family) is not
  established (G-01).

**Planned**

- Calibration of the approval verdicts, walk-forward and pipeline calibration,
  multiple-testing corrections and purging.

## Testing and reliability

**Never run bare `pytest` in this repository.** The suite would write to the
real run store and catalog. Always use the isolated runner, which on macOS
kernel-blocks writes to `data/` and `storage/`, redirects the catalog, lake and
run store to a temporary directory, and verifies that nothing protected
changed:

```bash
python .claude/skills/quant-verify/scripts/safe_pytest.py -q                  # full suite
python .claude/skills/quant-verify/scripts/safe_pytest.py tests/test_backtest.py -q
ruff check .
```

The runner refuses to run (exit 4) where the macOS sandbox is unavailable; see
[Quickstart section 10](docs/quickstart.md#10-testing-safely). The most recent
full-suite result recorded in the repository is in
[RELEASE_NOTES.md](RELEASE_NOTES.md); the suite has grown since then.

## Installation and usage

Requires Python 3.11 or later.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run a sample backtest, an optimisation and a Monte Carlo simulation on the
bundled sample data:

```bash
qp run sma_cross data/btc_daily_2025.csv --validate
qp optimize sma_cross data/btc_daily_2025.csv --grid fast=5,10,20 --grid slow=30,50,80
qp montecarlo sma_cross data/btc_daily_2025.csv --paths 1000
```

Launch the dashboard or the API:

```bash
qp dashboard
qp api --port 8000
```

Download Dukascopy data (TLS verified by default):

```bash
qp download --source dukascopy --symbols EURUSD --start 2024-01-01 --end 2024-03-31
```

See `qp --help`, the [Quickstart](docs/quickstart.md) for data import, saved
runs and reproduction, and [Parameters](docs/parameters.md) for configuration.

### Python example

```python
from config import BacktestConfig
from engine import Backtester
from engine.costs import SqrtImpactCost
from engine.risk import RiskManager
from services.data_service import load_file
from strategy import SMACross

prices = load_file("data/btc_daily_2025.csv")
signals = SMACross({"fast": 10, "slow": 30})(prices)

result = Backtester(BacktestConfig(
    commission_pct=0.05,
    slippage_pct=0.02,
    position_mode="one_position_only",
    stop_loss_pct=0.03,
    take_profit_pct=0.05,
    # An explicit cost_model replaces commission_pct/slippage_pct (they are
    # then ignored); use SqrtImpactCost(commission_bps=...) for a commission.
    # stop_loss_pct/take_profit_pct are fractions (0.03 = 3%), unlike
    # commission_pct (0.05 = 0.05%).
    cost_model=SqrtImpactCost(sigma=0.05),
    risk_manager=RiskManager(
        vol_target=0.15,
        max_leverage=2.0,
        dd_thresholds=[(0.20, 0.5), (0.30, 0.0)],
    ),
    close_on_end=True,
)).run(prices, signals)
print(result.summary())
```

### Interfaces at a glance

| Workflow | CLI | Dashboard | API | Python |
|---|---|---|---|---|
| Import / download data | yes | – | – | yes |
| Single-asset backtest | yes | yes | yes | yes |
| Grid optimisation | yes | yes | yes | yes |
| Bayesian optimisation | – | yes | yes | yes |
| Walk-forward | – | yes | – | yes |
| Monte Carlo | yes | yes | yes | yes |
| Research pipeline | yes | yes | yes | yes |
| Saved runs / reproduce | yes | yes (history) | yes (history) | yes |

For single runs the CLI and API expose only capital, commission and slippage;
cost models and risk controls need the dashboard or Python (optimize grids can
also search stop-loss, take-profit and position mode).

### Dashboard tabs

`qp dashboard` opens a Streamlit app with 10 tabs:

- **Backtest** – single run with equity, benchmark, drawdown, trade log,
  regimes, approval report and HTML export.
- **Compare** – run several strategies on the same data side by side.
- **Data Explorer** – candlesticks, returns, volatility, drawdown, seasonality
  and data-quality views.
- **Research** – the auto-research pipeline with correlation filtering and
  holdout validation.
- **Optimization** – grid search.
- **Bayesian Opt** – Optuna TPE search.
- **Monte Carlo** – bootstrap simulation with a configurable ruin threshold.
- **Walk-Forward** – rolling train/test optimisation.
- **Portfolio Opt** – multi-asset weight allocation; weights and statistics are
  in-sample (estimated and evaluated on the same window).
- **History & Compare** – browse persisted experiment runs (Saved Runs) and
  compare current-session runs with overlaid equity/drawdown charts.

## Reproducibility

Saved runs record a manifest. `qp reproduce` re-runs a CSV run only while the
original file is unchanged at the recorded path; `lake://` runs are saved as
not reproducible. Code state is not compared, so results are not guaranteed
bit-for-bit across code versions.

## Roadmap

Nothing below is complete unless marked.

- **Platform usability:** clearer CLI coverage of cost and risk settings; a CLI
  walk-forward command; documentation kept in step with behaviour.
- **Data ingestion and validation:** independent verification of Dukascopy
  tick-to-bar aggregation (G-04); evaluation of Dukascopy daily tick files as
  an additional source; catalogued imports and point-in-time lineage; UTC
  handling of non-UTC Python API inputs; additional providers.
- **Backtesting reliability:** continued engine-invariant and parity checks;
  FX-appropriate daily session boundaries (B-13).
- **Statistical validation:** calibrated approval verdicts (C-07), purged
  walk-forward (E-03), the N-14 fix, multiple-testing corrections.
- **Autonomous research assistant:** hypothesis generation, automated research
  planning and suggestions, and auditable research reports, built on the
  layers above.

## Data and artifacts

Local data-lake outputs, SQLite databases, run artifacts, caches and virtual
environments are ignored by Git (`data/raw/`, `data/silver/`, `data/gold/`,
`data/cache/`, `data/downloads/`, `data/catalog.db`, `storage/runs.db*`,
`storage/artifacts/`, `.env`). Only small sample CSVs are committed. Market
data obtained from providers should be kept outside the repository and used
within the provider's terms.

## License

No license has been added yet. Add one before inviting external contributors or
publishing this as open source.
