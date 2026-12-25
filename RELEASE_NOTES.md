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
- Verification: full isolated test suite 2,666 passed, 1 skipped, 0 failed;
  `ruff check .` clean; API contract (OpenAPI) unchanged.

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
  returns HTTP 422. Versions before 0.1.0 accepted and silently ignored such
  values. 0.1.0 already rejected them, but its notes did not say so.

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
- The 0.1.0 notes below describe that release as shipped; their statement that
  SSL verification is off by default applied to 0.1.0.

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
