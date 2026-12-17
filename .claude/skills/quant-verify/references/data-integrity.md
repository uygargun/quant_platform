# Data integrity, look-ahead and point-in-time reproducibility

## Look-ahead taxonomy (check each class)

1. **Signal look-ahead.** A value at *t* depends on data after *t*: `shift(-k)`, centered windows, `bfill`, full-sample `mean/std/median/max` used in a per-bar formula, or window sizes that depend on `len(df)`.
   - Mechanical test: compute on `df[:k]` and on `df`, then compare the first k values. They must be identical. `scripts/check_causality.py` does this, with adversarial flat (zero-range) bars that trigger fallback branches.
2. **Execution look-ahead.** A decision at *t* uses an open, high, low, volume or fill price from *t+1* or later.
3. **Normalization look-ahead.** Scalers, thresholds, reference volatility or regime medians fitted on the full sample.
   - Acceptable only for labelling and reporting after the fact.
   - Never acceptable for anything that sizes, trades or costs.
4. **Selection look-ahead.** Choosing indicators, parameters or assets using data that includes the evaluation period. This includes correlation filters run on the full sample.
5. **Data-revision look-ahead.** Today's corrected or re-imported history used as if it had been known then. See point-in-time below.
6. **Survivorship and corporate actions.** Universes built from today's constituents; split or dividend adjustment that is unknown or mixed. Every equity dataset must carry an explicit adjusted/unadjusted flag.

## Resampling OHLCV (bars from finer bars)

Per target window [s, s+Δ):
- open = first, high = max, low = min, close = last, volume = sum, over **all** source bars in the window.
- **Exactly one row per window timestamp.**
- Intra-window gaps must not split a bar into fragments that share a timestamp.
- Windows with no data are absent. Partial windows should carry a coverage count, so thin bars can be filtered deliberately.
- **Session anchors:** FX days conventionally roll at 17:00 New York, while crypto uses UTC. UTC-midnight FX days create Sunday stub bars. The anchor must be explicit per asset class.
- **Label convention:** left-labelled bars (timestamp = window start) are fine only if every consumer treats the close as known at window *end*.
- **Validation:** after resampling, assert unique timestamps and `low ≤ min(open, close) ≤ max(open, close) ≤ high`. Then cross-check one window against a manual aggregation of the source rows.

## Timestamps and timezones

- Store UTC, tz-aware. Convert vendor local time with the vendor's *actual* convention. For example, HistData ASCII uses fixed EST (UTC−5, no DST); Dukascopy uses UTC.
- Treat naive timestamps as an error, or document an explicit assumption per source.
- A date-only `end` filter (`<= 2024-06-30`) drops the rest of that day for intraday data. Use an exclusive next-day bound.
- Duplicate timestamps must **fail** at the engine boundary. Silently keeping the last row hides upstream bugs.

## Validation at ingestion and at the engine boundary

| Check | Action on failure |
|---|---|
| OHLC consistency, prices > 0 | Reject (research mode) or quarantine |
| Monotonic, unique index | Reject |
| NaN in OHLC | Reject |
| Zero or absent volume | Allowed for FX, but any volume-dependent feature (volume limit, impact cost, MFI) must refuse to run |
| Stale bars, gaps, coverage | Report |

## Point-in-time lineage

- A dataset **version** (generation or snapshot) must pin immutable bytes: versioned paths or content hashes, never a mutable file path.
- **Verify on load:** recompute the hash of what was actually read and compare it with the catalog. A lineage dict looked up independently of the bytes loaded is not verification.
- **Granularity:** one generation per logical write or import job. All partitions are registered under it, with `parent_generation_id` across raw → silver → gold.
- "Latest" is a moving target. Research-grade runs must resolve it to a concrete generation id at run time and record that id.
- Tests must never write to the production catalog or lake. Point the settings at a tmp dir and assert the production files are unchanged.

## Reproducibility manifest (minimum for any persisted experiment)

- **Code:** git SHA and a dirty flag (or the diff hash).
- **Environment:** package versions, numba version.
- **Data:** generation id(s) and content hashes; the date range actually loaded.
- **Config:** the full `BacktestConfig`, including cost-model and risk-manager parameters, position mode, stops, `periods_per_year` and volume limit.
- **Strategy:** class and params; for optimizers, the grid or search space, seed and trial accounting.
- **Round-trip test:** re-run from the manifest and get identical equity.
