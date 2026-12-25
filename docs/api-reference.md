# API Reference

## REST API

Launch the FastAPI server:

```bash
qp api --port 8000
```

Interactive docs at `http://localhost:8000/docs`.

The run endpoints accept only capital, commission and slippage as cost and risk
settings (percent of notional: `0.05` = 5 bps). Cost models, risk controls and
most other engine settings are available in the dashboard and the Python API
only (financing rates, the rebalance band and `max_gross_leverage`: Python API
only). Exception: in `/optimize` `param_grid` and `/optimize/bayesian`
`param_space`, the keys `stop_loss_pct`, `take_profit_pct` and `position_mode`
are searched as engine settings, not strategy parameters. Unknown fields in a
request body are ignored, not rejected, so check the spelling of every field.
See the [Quickstart limitations](quickstart.md#9-limitations).

### Endpoints

#### `GET /strategies`

List available strategies with descriptions.

#### `POST /backtest`

Run a single backtest.

```json
{
  "strategy_name": "sma_cross",
  "data_path": "data/btc_daily_2025.csv",
  "params": {"fast": 10, "slow": 30},
  "capital": 10000,
  "commission": 0.05,
  "slippage": 0.02
}
```

#### `POST /optimize`

Grid-search parameter optimization.

```json
{
  "strategy_name": "sma_cross",
  "data_path": "data/btc_daily_2025.csv",
  "param_grid": {
    "fast": [5, 10, 15, 20],
    "slow": [30, 40, 50, 60]
  },
  "target": "sharpe",
  "n_jobs": 4,
  "top": 10
}
```

#### `POST /optimize/bayesian`

Bayesian optimization using Optuna TPE.

```json
{
  "strategy_name": "sma_cross",
  "data_path": "data/btc_daily_2025.csv",
  "param_space": {
    "fast": [5, 10, 15, 20, 25, 30],
    "slow": [20, 30, 40, 50, 60, 70, 80]
  },
  "n_trials": 100,
  "timeout": 300,
  "pruning": true,
  "seed": 42
}
```

Parameter space format: in JSON every list is a set of discrete choices
(categorical). `[5, 30]` means "5 or 30", not the range 5..30, so list the
values to search explicitly, as above. Ranges are Python tuples, which JSON
cannot express; they are available only through the dashboard's Bayesian page
or the Python API (`engine.bayesian_optimizer.BayesianOptimizer`):

- `(low, high)` -- integer range (inclusive)
- `(low, high, step)` -- integer range with step
- `(low, high, "float")` -- float range
- `(low, high, step, "float")` -- float range with step
- `[v1, v2, ...]` -- categorical (the only form available in JSON)

`"pruning"` is accepted for compatibility but has no effect: backtests report
no intermediate values, so the pruner never stops a trial early. Failed or
non-finite trials are recorded as pruned and still counted as attempted.

#### `POST /montecarlo`

Monte Carlo simulation. Like the other run endpoints, `data_path` is optional
(default `""`) when a `dataset_ref` is given.

```json
{
  "strategy_name": "sma_cross",
  "data_path": "data/btc_daily_2025.csv",
  "n_paths": 1000,
  "method": "block",
  "block_size": 20,
  "ruin_threshold": 0.5
}
```

#### `POST /research`

Automated strategy research pipeline.

```json
{
  "data_path": "data/btc_daily_2025.csv",
  "trials": 100,
  "top_k": 5,
  "holdout": 30,
  "min_indicators": 2,
  "max_indicators": 5
}
```

#### Execution model: `execution_model`

`/backtest`, `/optimize`, `/optimize/bayesian`, `/montecarlo` and `/research`
accept an optional `execution_model` object, `{"name": str, "params": {}}`.
The engine implements next-open fills only, so the only accepted value is the
default `{"name": "next_open", "params": {}}`; omitting the field is
equivalent. Any other `name`, or non-empty `params`, returns HTTP 422 with a
`detail` that starts `execution_model '<name>' is not supported`. The request
is rejected before the dataset is loaded or any backtest runs, so nothing is
saved. Over the API, transaction costs are set with `commission` and
`slippage`, not through `execution_model`.

#### Limitation notices: `validation_report.research_notices`

`POST /backtest` (only when validation ran, i.e. `"validate": true`) and
`POST /research` add the key `validation_report.research_notices`, a list of
`{"id": str, "text": str}` objects that describe known limitations. The
notices are informational only. They never change `decision`, `reasons`,
`confidence`, robustness or any other value. On `/research`, if the pipeline
returned no `validation_report`, the field holds a dict with only this key.
`/backtest` without validation adds nothing. The texts are defined in
`engine/notices.py`, and the response schemas and the OpenAPI document are
unchanged.

| id | Endpoints | Meaning |
|----|-----------|---------|
| `C-07` | `/backtest` (validated), `/research` | APPROVED/REVIEW/REJECTED and robustness verdicts are uncalibrated research indicators, not validated statistical decisions. |
| `E-03` | `/research` | Walk-forward has no purging. Only an embargo gap is applied (default 0 bars). |
| `N-14` | `/research` | Research mode: the candidate correlation screen sees prices from the out-of-sample folds. A fix is pending (R4). |

The CLI (`run --validate`, `research`) and the UI (backtest approval details,
research results, walk-forward results) show the same notices as text, and the
interactive chart's approval badge carries the marker `uncalibrated (C-07)`.

#### `GET /history`

List persisted runs.

Query parameters: `run_type`, `strategy`, `limit` (default 50). Returns an
empty list when persistence is disabled.

#### `GET /history/{run_id}`

Get a single persisted run with metrics and metadata.

- 404 `Run <run_id> not found`: no stored run has this id. The id is looked
  up as given; there is no format check.
- 503 `Persistence disabled`: the run store is not available.

#### `DELETE /history/{run_id}`

Delete a persisted run and its artifacts. Returns `{"deleted": "<run_id>"}`.

- 404 `Run <run_id> not found`: no run was deleted. This includes any id that
  is not the format `save()` creates (16 lowercase hex characters): such an
  id is refused without touching the database or any file, even if a row
  with that id exists.
- 503 `Persistence disabled`: the run store is not available.

Only the run's own artifact files (`<run_id>_equity` and `<run_id>_trades`,
`.parquet` or `.csv`, directly in the artifact directory) are removed; an
artifact that is a symlink loses only the link, never its target.

## CLI Commands

### Backtesting

```bash
# Single backtest (cost and risk options: --capital, --commission, --slippage only)
qp run <strategy> <data_path> [--validate]

# Grid-search optimization
qp optimize <strategy> <data_path> --grid param=val1,val2,val3

# Monte Carlo
qp montecarlo <strategy> <data_path> --paths 1000

# Research pipeline
qp research <data_path> --trials 100 --top-k 5
```

### Data Management

```bash
# Download market data (Dukascopy only; TLS certificate verification on by default;
# --no-ssl-verify or QD_DUKASCOPY__SSL_VERIFY=false disables it (INSECURE);
# a certificate failure exits 1; see the Quickstart limitations)
qp download --source dukascopy --symbols EURUSD --start 2024-01-01 --end 2024-01-31

# Import data files (not registered in the catalog; add --dry-run to validate only)
qp import-csv --source <name> --symbol <SYMBOL> --input <file.csv> [--timeframe 1m]
qp import-histdata --symbol <SYMBOL> --input <file.csv|file.zip|directory>
qp bulk-import --input <directory> --symbol <SYMBOL>
qp bulk-import --manifest <manifest.json>

# Inspect data lake and catalog
qp lake-summary
qp gap-report --source <name> --symbol <SYMBOL> [--timeframe 1m]
qp lake-audit
qp catalog
qp lineage --generation-id <id>        # or: --latest <SOURCE> <SYMBOL> <TIMEFRAME>
qp snapshots
qp validate-catalog
```

### Launchers

```bash
# Dashboard
qp dashboard [--port 8501]

# API server
qp api [--host 127.0.0.1] [--port 8000] [--reload]
```

### Other

```bash
# List strategies
qp list

# Browse run history
qp history

# Disable persistence for a run
qp --no-persist run sma_cross data/btc_daily_2025.csv
```


### Data sources (A-30)

Every run endpoint takes either `data_path` or `dataset_ref` (with an explicit
`layer`). `data_path` must be a `lake://` URI or a `.csv` / `.parquet` file
that resolves (symlinks followed) inside an allowed data root:
`QD_API_DATA_ROOTS` (a JSON list of directories), default `data/` relative
to the server's working directory at start-up (logged at start-up). Paths
outside the roots get 403; an empty source, a directory, a NUL byte or
another file type gets 422; a missing file gets 404.
