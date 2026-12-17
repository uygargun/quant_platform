# Previously recorded defect classes in this codebase

## How to use this file (read first)

- **Everything below is PREVIOUSLY RECORDED, not current evidence.** Each item was reproduced against the working tree on the date shown. Code changes after that may have fixed it or moved it.
- **Never cite these numbers as if you had just measured them.** In reports, label an item:
  - **"previously recorded — not re-verified"** until you have reproduced it yourself in the current session;
  - **"re-verified <date>"** once you have, with your own numbers.
- Before relying on an item, re-check the *current* code with a numerical example run through `scripts/safe_pytest.py --run`.
- When an item is fixed, mark it here with the date and the regression test name, or delete it.
- **Sources:** the independent audit of 2026-12-17 (IDs A-xx … G-xx; the report was written outside the repo as `../quant_platform_audit_2026-12-17.md`, ask the user if it is missing), and the Skills validation of 2026-12-17 (items marked **[validation]**).

## Recorded items

| Area | Defect class (ID) | Where to look | Recorded evidence (date) |
|---|---|---|---|
| Statistics | DSR / PSR / `sharpe_pvalue` feed an annualized SR with n = bars, so σ̂ is too small by about √P (A-02) | `engine/validation.py` (`sharpe_se`, `deflated_sharpe`) and its callers in the optimizers and `research/pipeline.py` | **2026-12-17 [validation]:** see first table below |
| Monte Carlo | Ruin-threshold sign mismatch (A-01). The service "median" indexes an unsorted array (A-07). | `services/requests.py`, `api/schemas.py`, `ui/pages/montecarlo.py`, `main.py`, `services/montecarlo_service.py`, `engine/montecarlo.py` | 2026-12-17: `prob_ruin == 1.0` with worst drawdown 0.0 |
| Data | The resampler splits windows across intra-window gaps, producing duplicate timestamps; `_validate` silently keeps the last fragment (A-03) | `data/research/multi_timeframe.py:resample_market_aware`, `services/data_service.py:_validate` | 2026-12-17: 2024 EURUSD 1d had 53 of 354 duplicate rows |
| Execution | Stops and take-profits fill at the trigger level even when the bar gaps through it (A-04). Re-entry on the next bar after a stop (B-01). | `engine/backtest.py:_intrabar_exit_price`, `_run_python`, `run_multi` | **2026-12-17 [validation]:** the minimal repro exit is 95 when the bar range is [78, 81]. Random-data scan: 2 of 438 exits outside the bar range, both short stop-loss gaps (same root cause). |
| Execution | Target-weight rebalancing every bar; trade rows are rebalance slices (B-02) | `engine/backtest.py`, `_numba_core.py`, `_apply_fill` case C | 2026-12-17: a constant 0.5 signal gave 238 trade rows over 500 bars |
| Engine parity | The Numba path reports no open positions (A-14). `run_multi` ignores `close_on_end` (A-13). | `engine/backtest.py` | **2026-12-17 [validation]:** open-position rows: Numba 0, Python 1 |
| Walk-forward | Test-window signals are computed on the test slice only, so every fold starts in warm-up (C-01). The test config is rebuilt by hand and drops or duplicates fields (A-05, A-16). | `engine/walkforward.py:_run_folds`; same pattern in the `research/pipeline.py` holdout and `engine/validation.py:cost_sensitivity` | 2026-12-17: SMA 50 on a 63-bar fold → 49 flat bars. `stop_loss_pct` in the grid → TypeError. |
| Research | Bayesian tuple spaces passed to the grid optimizer (A-06). No deflation across candidates; the holdout is reused for selection (C-02). | `research/generator.py`, `research/pipeline.py` | 2026-12-17: `"float"` appears as a parameter value |
| Lineage | One catalog generation per monthly partition (A-11). Generations point to mutable files (D-01). Imports never register lineage (D-02). | `data/storage/parquet.py`, `data/bootstrap/base.py`, `data/catalog/db.py`, `services/data_service.py` | 2026-12-17: the `latest` snapshot is one month |
| Look-ahead | Full-sample `mean()` fills used where rolling ATR or std is 0, plus a ROTT window that depends on `len(df)` (D-05, upgraded from latent) | `indicators/ott_family.py` (`AlphaTrend.generate`, `Firsatci.generate`, `ROTT.generate`) | **2026-12-17 [validation]:** see second table below |
| Strategies | Binary combo maps 0 → −1, so it is short during warm-up (A-08). The Donchian channel includes the current bar, so binary never fires (A-09). Z-score `exit_z` is a no-op (A-10). Volatility indicators are summed as directional votes (B-03). | `strategy/indicator_combo.py`, `strategy/donchian.py`, `strategy/zscore.py`, `indicators/volatility.py`, `indicators/pool.py` | 2026-12-17 |
| Risk | Kelly is applied after the clamps, so `adjust` returns up to 2× the cap (A-12). **This is a contract conflict, not a definitional bug:** the cap's documentation says "Max absolute weight per asset", but `RiskManager.adjust`'s own docstring orders Kelly last. Resolve the intended spec with the user before fixing. The risk manager also ignores the `periods_per_year` override (B-06). | `engine/risk.py` | **2026-12-17 [validation]:** `check_engine_invariants.py` C1 → 2.0 vs cap 1.0 (single asset and gross) |
| Metrics | Sortino uses the std of negative returns only (C-03). `infer_periods` is ~20% low for FX intraday and returns 252 for crypto (B-06). The benchmark starts one bar early and pays no costs (B-07). | `engine/metrics.py`, `engine/backtest.py` | **2026-12-17 [validation]:** an independent reviewer reproduced the Sortino defect (0.707 vs 0.447 on a 4-return example) and refuted a wrong-mechanism variant (ddof) |
| Governance | An untested cost sensitivity scores 100 (A-20). An in-sample backtest flags OOS evidence as present (A-21). Manifests miss the config (A-22). | `engine/regime.py:robustness_score`, `services/backtest_service.py`, `storage/store.py` | 2026-12-17 |
| Test isolation | The suite writes to the production `data/catalog.db` (A-23) **and to the production experiment store `storage/runs.db` plus `storage/artifacts/`** [validation] | No `tests/conftest.py` isolation. `RunStore` default path is hard-coded (`storage/store.py`, no env override). `storage.integration.reset_store()` re-enables persistence even with `BACKTEST_NO_PERSIST=1`. `test_cli.py` runs `main.py` in subprocesses. | **2026-12-17 [validation]:** one unprotected full run added 75 runs and 137 artifacts; 3,510 of 3,738 stored runs point at test data. Under `safe_pytest.py`, the same 75 runs and 137 artifacts landed in the sandbox and real state was unchanged. |
| Config | The nested `platform_settings.dukascopy.cache_dir` has no env override (no `env_nested_delimiter`) [validation] | `config/platform.py` | 2026-12-17: `safe_pytest` markers showed it pointing at real `data/cache/dukascopy` until it was patched in the sandbox |
| Tests | Tests assert the buggy DSR scale and the ruin default | `tests/test_validation.py::TestDeflatedSharpe`, `tests/test_services.py:45` | 2026-12-17 |
| Data facts | HistData EURUSD has `volume == 0` on every row, so volume-based features silently degrade (B-05). It also has zero-range runs, which make AlphaTrend's zero-ATR fill reachable. | `data/raw/source=histdata/...` | 2026-12-17 |

DSR null calibration (A-02), from `check_null_calibration.py --final`: 200 runs, zero-mean null, 16 trials.

| Arm | DSR > 0.95 | 95% CI |
|---|---|---|
| Platform | 76/200 = **38.0%** | 31.2–45.1% |
| Independent reference DSR (positive control, same data) | 5/200 = **2.5%** | 0.8–5.7% |

Ground truth for σ̂: across 4,000 samples the actual SD of the annualized SR is 0.5045. The platform's `sharpe_se` gives 0.0347; the unit-corrected formula gives 0.5024.

Look-ahead from full-sample fills (D-05), from `check_causality.py`:

| Indicator | When it leaks | Evidence |
|---|---|---|
| AlphaTrend | **FIXED 2026-12-17 (OTT-1).** The fill is now the causal `atr.expanding().mean()` at `ott_family.py:89-93`. Regression tests: `tests/test_ott_indicators.py::TestAlphaTrendCausality`. | Before the fix, the leak occurred whenever rolling ATR = 0 after warm-up. On 2018–2026 EURUSD 1m the branch fired on 705 / 308 / 74 bars (period 10 / 14 / 21), but **0 output values changed** (diff = 0 at every trigger), so lake results are unchanged by the fix. With the RSI path or non-zero volume, 196 / 157 bars changed; the new values equal the old algorithm run on the prefix, up to about 2e-16. |
| Firsatci | **At default parameters**, on data with flat runs | Previously missed by the old single-cut check |
| ROTT | Only with a window shorter than its documented 500/1000-bar range, on a short series | At documented parameters the warm-up masks it on synthetic data |

## Recurring root-cause patterns (check for them in new code)

1. **Hand-rebuilt configs.** `BacktestConfig(field=..., ...)` instead of `dataclasses.replace(cfg, ...)` silently drops fields when the config grows.
2. **Unit and sign conventions changing at a boundary.** Annualized vs per-period; positive vs negative thresholds; percent vs bps. Every boundary needs a contract test.
3. **Silent fallbacks.** Dedup with keep="last", `except Exception: pass` around catalog registration, `fillna(full-sample mean)`, zero volume → zero cost.
4. **Duplicated loops diverging.** The Python, Numba and multi-asset paths. Every behaviour change needs a parity test across all three.
5. **Statistics validated only by "looks like the paper"**, never by null calibration with a positive control.
6. **Hard-coded paths without an override.** `RunStore` default and the nested settings make isolation impossible without interception.
