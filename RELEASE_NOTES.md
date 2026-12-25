# Release Notes

## Unreleased

### Changed

- Dukascopy downloads now verify the TLS certificate by default (certifi CA
  bundle; the server name is checked). Opting out is explicit and insecure:
  `qp download --no-ssl-verify` or `QD_DUKASCOPY__SSL_VERIFY=false`. `qp download` prints
  a warning whenever verification is off; the Python API logs one. An explicit CLI flag overrides
  the environment variable, which overrides the default. If a certificate fails
  verification, the download stops with exit code 1; the failing hour is not
  retried or cached, no data or watermark is written for that symbol, and there
  is no fallback to unverified downloads. Hours already downloaded and verified
  may remain in the cache. Earlier symbols keep their data and watermarks (which
  may include cached or previously written data of unknown verification
  status).
- Verification (PR #13 head `38290cc`, isolated runner, macOS): 2,605 passed,
  1 skipped, 1 xfailed; `ruff check .` clean. The xfail is strict and
  documents open defect M3: in a Dukascopy downloader test
  (`tests/data_layer/test_dukascopy_parsing.py`), timezone-aware, non-UTC
  start/end values are not converted to UTC when the downloader builds its
  hour range. The API contract changed relative to `main`; see Security and
  "Changed relative to `main`" below.

### Security

- API data paths (A-30): before a run starts, the run endpoints check that a
  `data_path` resolves, symlinks followed, inside `QD_API_DATA_ROOTS` (a JSON
  list; default `data/`, relative to the server's working directory at
  start-up) and is a `.csv` or `.parquet` file. Otherwise they return 403
  (outside the roots) or 422 (another file type, a directory, a NUL byte, or
  neither `data_path` nor `dataset_ref`). `lake://` URIs are resolved inside
  the lake. `main` had no such check.
- The containment test in `api/app.py` now uses a realpath plus
  separator-terminated prefix comparison instead of `os.path.commonpath`, the
  form CodeQL recognises as a path-injection sanitiser. On POSIX, accepted and
  rejected paths, status codes, messages and validation order are unchanged.
- Run store artifacts (`storage/store.py`): every place the run store builds
  an artifact file path from a `run_id` (loading equity or trades, saving,
  deleting) first requires the format `save()` creates (16 lowercase hex
  characters). Loading returns nothing for any other id, and refuses a file
  whose resolved path lies outside the artifact directory when it is
  checked; a symlink in that directory that points to another run's artifact
  inside it is still followed, and hard links cannot be detected from paths.
  Saving raises if the target path resolves outside the artifact directory.
- `DELETE /history/{run_id}` (`RunStore.delete`) refuses an id that does not
  match `save()`'s format: it returns 404 without touching the database or
  any file, even if a (tampered) row with that id exists. For a valid id it
  removes the run's own artifact entries; an artifact that is a symlink loses
  only the link, never its target. `GET /history/{run_id}` (`RunStore.get`)
  does not check the format: it looks the id up in the database as given and
  returns 404 only if no stored run has that id. It reads no artifact files.
- Not addressed: all of these checks are check-then-use. The API validates the
  resolved path, but the services later open the original path string, and
  the run store checks an artifact path before it opens, writes or unlinks
  it. Someone who can replace entries inside an API data root or the
  artifact directory between the check and the use is not stopped. When a
  CSV lacks the expected columns, the 422 error lists its first line as the
  column names.
- These changes were verified on POSIX only (macOS locally, Linux in CI).
  Windows and real concurrent races were not tested.

### Changed relative to `main`

- API `commission` and `slippage` are percent of notional (0.05 = 5 bps),
  with defaults 0.05 and 0.02 and a maximum of 5. On `main` the defaults were
  5.0 and 2.0, labelled bps but applied as percent (5% and 2%), so default
  API costs are now 100x lower.
- API requests: `dataset_ref.layer` is required (no `"silver"` default);
  `validation_config` was removed from the request models; `data_path` may be
  omitted when `dataset_ref` is given.
- `BacktestConfig.rebalance_band` (new, default 0.05; see
  [Parameters](docs/parameters.md)) holds an existing position until its
  weight drifts by more than 5% of equity, so results for continuously
  varying signals differ from `main`. `rebalance_band=0.0` rebalances every bar.

### Deprecated

- `engine.NextOpenExecution`, `engine.SpreadExecution`,
  `engine.VolumeParticipationExecution` and `engine.ImpactExecution` are
  deprecated and emit a `DeprecationWarning` when constructed. They never
  changed how fills are simulated. `engine.ExecutionModel` (also importable
  from `engine.execution`) is now the same class as
  `models.institutional.ExecutionModel`, the type that requests accept.
  `NextOpenExecution()` is accepted wherever an execution model is; the other
  three are rejected like any unsupported execution model (below).

### Clarified

- Requests whose `execution_model` is not the default next-open model (any
  other `name`, or non-empty `params`) are rejected with `ValueError` before
  the dataset is loaded or any backtest runs, so nothing is saved; the API
  returns HTTP 422. On `main` before this change (`92fc651`, whose package
  version is also 0.1.0), such values were accepted and silently ignored.

### Still applies

- Downloads made before this change left cached `.bi5` files
  (`data/cache/dukascopy`) and bars in `data/raw` whose TLS verification status
  is unknown. Neither is re-verified automatically. The same applies to
  anything downloaded with verification turned off (`--no-ssl-verify` or
  `QD_DUKASCOPY__SSL_VERIFY=false`); later downloads reuse such cached files
  without re-verification.
- Tick-to-bar aggregation, the bid/ask choice and DST handling remain
  unverified (G-04). Download-robustness fixes and offline G-04 verification
  are not part of this change.
- The 0.1.0 notes below describe a release prepared locally on 2026-12-24.
  It was not published on `main`: `main` (`92fc651`) has neither these notes
  nor several features they describe (for example `qp reproduce`), and its
  package version string is already 0.1.0. Their statement that SSL
  verification is off by default applied to that release. Their test counts
  and "API contract unchanged" refer to that local baseline, not to `main`.

## 0.1.0 — First usable research release (2026-12-24)

This is the first usable release of a **research and backtesting platform**.
It is **not a production trading system**: live trading, broker connectivity
and order execution are **not included**. Statistical approval verdicts are
research indicators and remain subject to calibration limitations (C-07).

Start with the [Quickstart](docs/quickstart.md); the full, maintained list of
limitations is in [Quickstart section 9](docs/quickstart.md#9-limitations).

### Supported workflows

| Workflow | CLI | Dashboard | API | Python |
|---|---|---|---|---|
| Import CSV / HistData (`import-csv`, `import-histdata`, `bulk-import`) | yes | – | – | yes |
| Download market data (Dukascopy only, `qp download`) | yes | – | – | yes |
| Inspect data (`lake-summary`, `gap-report`, `lake-audit`; Data Explorer) | yes | yes | – | yes |
| Single-asset backtest | yes | yes | yes | yes |
| Grid optimisation | yes | yes | yes | yes |
| Bayesian optimisation | – | yes | yes | yes |
| Walk-forward | – | yes | – | yes |
| Portfolio optimisation (in-sample) | – | yes | – | yes |
| Monte Carlo | yes | yes | yes | yes |
| Research pipeline | yes | yes | yes | yes |
| Multi-asset backtest (`Backtester.run_multi`; not saved) | – | – | – | yes |
| Saved runs and history (`qp history`) | yes | yes | yes | yes |
| Reproduce a saved run (`qp reproduce`) | yes | – | – | yes |

Runs from the CLI, dashboard and API are saved automatically
(`qp --no-persist …` skips saving).

### Verification

- Full test suite, run in the isolated sandbox runner: **2,640 passed,
  1 skipped, 0 failed**. Protected data and run storage were unchanged.
- `ruff check .`: clean.
- API contract (OpenAPI): unchanged from the approved baseline.
- Quickstart smoke test: every Quickstart CLI example was executed once in the
  sandbox, including a reproduction reported IDENTICAL and a reproduction
  refused after the source data was changed. Documented Python examples in the
  README, Getting Started, Strategies and Parameters pages, and
  `docs/portfolio.md` blocks 0–2, ran successfully.
- Accepted gaps in that smoke test (verification limitations, not confirmed
  application defects):
  - the outcome of `qp run … --json` was not captured (an earlier verification
    run of the same command succeeded);
  - the N-14 notice line of the research example was not captured in that run
    (an earlier verification run showed it);
  - **not every portfolio example was verified**: `docs/portfolio.md` block 3
    failed because the synthetic test data made its long-only target
    infeasible, and blocks 4–7 were not run.
- No confirmed Critical or High finding is open in data loading, execution,
  costs, persistence or reproduction.

### Known limitations (summary)

See [Quickstart section 9](docs/quickstart.md#9-limitations) for details.

- **Data:** Dukascopy is the only implemented provider. Its SSL certificate
  verification is off by default, so transport integrity is not guaranteed.
  Tick-to-bar aggregation, the bid/ask choice and DST handling are unverified
  (G-04). Data imported or downloaded at timeframes other than 1m cannot be
  loaded through `lake://`. Imports and downloads are not catalogued. There are
  no point-in-time or immutable-lineage guarantees.
- **Methodology:** approval and robustness verdicts are uncalibrated (C-07).
  Walk-forward has no purging and the embargo defaults to 0 bars (E-03). The
  research-mode candidate screen sees out-of-sample fold prices (N-14, fix
  pending). RSI smoothing differs from Wilder's (B-12). FX daily bars cut at
  UTC midnight (B-13). Corporate actions are not handled (D-06). Fidelity of the
  TradingView-derived indicators is not established (G-01).
- **Interfaces:** for single runs the CLI and API set only capital, commission
  and slippage; cost models, risk controls and stops need the dashboard or
  Python. Optimize grids and Bayesian spaces can also search `stop_loss_pct`,
  `take_profit_pct` and `position_mode`. Cost-model behaviour differs between
  the Python API and the dashboard.
- **Reproducibility:** "Reproducible" means the saved manifest permits a
  rebuild; the data is re-verified when reproducing; code state is not
  compared, so results are not guaranteed bit-for-bit across code versions.
  `lake://` and directory runs cannot be reproduced. CSV runs need the original
  file, unchanged, at the recorded path.

### Not included in this release

- Live trading, broker connectivity and order execution.
- Calibrated statistical approval decisions.
- A CLI walk-forward command; multi-asset backtests in the CLI, dashboard or
  API; full cost/risk configuration through the CLI and API.
- Data providers other than Dukascopy; catalogued imports and point-in-time
  lineage; corporate-action handling.
- Deferred work, not part of this release: data-provider trust work (G-04
  verification, SSL decision), usability fixes, the N-14 fix (R4), and the
  statistical-validation programme (calibration, walk-forward/pipeline
  calibration, multiple-testing corrections, purging).
