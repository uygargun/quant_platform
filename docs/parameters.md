# Parameters Reference

## BacktestConfig

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `initial_capital` | float | 10,000 | Starting portfolio capital |
| `commission_pct` | float | None | Per-trade commission as percentage (e.g., 0.05 = 0.05%) |
| `slippage_pct` | float | None | Per-trade slippage as percentage |
| `risk_free_rate` | float | 0.0 | Risk-free rate for Sharpe calculation |
| `cost_model` | CostModel | FlatCost | Transaction cost model instance |
| `risk_manager` | RiskManager | None | Risk management layer |
| `volume_limit` | float | None | Max fraction of bar volume per fill |
| `compute_regimes` | bool | True | Enable market regime detection |
| `close_on_end` | bool | False | Force liquidation at backtest end |
| `periods_per_year` | int | 0 | Override auto-inferred bar frequency (0 = auto) |
| `position_mode` | str | "pyramiding" | Position management mode |
| `stop_loss_pct` | float | None | Intrabar stop-loss threshold (e.g., 0.03 = 3%) |
| `take_profit_pct` | float | None | Intrabar take-profit threshold (e.g., 0.05 = 5%) |
| `rebalance_band` | float | 0.05 | Rebalance band: an existing position is traded toward its target only when its weight drifts from the target by more than this fraction of equity; entries, exits and flips always trade. 0 = rebalance every bar; must be ≥ 0. Applies to single- and multi-asset runs; Python API only |

## Position Modes

| Mode | Behaviour |
|------|-----------|
| `pyramiding` | Default. Signals set target weight each bar; engine adjusts position to match. |
| `one_position_only` | Once a position is open, same-direction signals are ignored. Only opposite or zero signals cause trades. |

## Zero-Volume Bars

When a series has usable volume (some positive volume and no NaN, inf or
negative values), a bar with zero volume produces **no fill**: no rebalance,
no `volume_limit` partial fill, no stop-loss/take-profit exit and no
`close_on_end` liquidation. An all-zero series (e.g. HistData FX) carries no
volume information and trades as before.

- **Rebalances are superseded, not queued.** There is no order book: the next
  bar with volume fills toward the target of the latest signal.
- **A triggered SL/TP becomes a pending exit**, filled at the next open with
  volume whatever the signal does meanwhile. The stop re-entry block starts
  when that exit fills: a signal that went to 0 and back while the exit was
  pending does not lift it.
- **Cost and `volume_limit`** use the last positive volume at or before the
  reference bar (the signal bar for a fill at the next open). With no
  positive volume yet, the fill waits.
- **`close_on_end`** on a zero-volume last bar leaves the position open,
  marked at the last close and reported in `open_positions`.
- The fill bar's own volume is used only to decide whether a fill can
  happen, never for sizing, cost or signals.
- **Known limitation:** whether the rule is on is decided from the whole
  series. A series whose first bars have zero volume and later bars do not
  blocks those first bars; the same leading bars run on their own (e.g. a
  walk-forward slice with no positive volume) would trade. Prices are never
  read ahead; only this on/off switch depends on later volume.

## Cost Models

### FlatCost (default)

Flat basis-point cost on trade notional.

```python
from engine.costs import FlatCost
cost_model = FlatCost(bps=7.0)  # 7 bps total
```

Formula: `cost = notional * bps / 10,000`

### SpreadCost

Bid-ask spread crossing model. Pays half the spread on each trade.

```python
from engine.costs import SpreadCost
cost_model = SpreadCost(spread_bps=5.0)
```

Formula: `cost = notional * spread_bps / 10,000 / 2`

### VolSlippageCost

Volatility-proportional slippage plus flat commission.

```python
from engine.costs import VolSlippageCost
cost_model = VolSlippageCost(
    base_slippage_bps=5.0,   # slippage at reference vol
    commission_bps=5.0,       # flat commission
    lookback=20,              # vol estimation window
)
```

Slippage scales with realised volatility relative to a reference level.

### SqrtImpactCost

Square-root market impact model for institutional-size orders.

```python
from engine.costs import SqrtImpactCost
cost_model = SqrtImpactCost(sigma=0.05)
```

Formula: `cost = sigma * sqrt(notional / ADV) * notional`

### ZeroCost

No transaction costs. Useful for benchmarking.

```python
from engine.costs import ZeroCost
cost_model = ZeroCost()
```

## Risk Manager

The risk manager adjusts raw strategy signals bar-by-bar before execution.

```python
from engine.risk import RiskManager

rm = RiskManager(
    vol_target=0.15,           # target 15% annual vol
    vol_lookback=20,           # 20-bar vol estimation window
    max_position_weight=1.0,   # max |weight| per asset
    max_leverage=2.0,          # max sum(|weights|), multi-asset runs only (N-12)
    dd_thresholds=[            # drawdown control breakpoints
        (0.20, 0.5),           # 20% DD -> 50% exposure
        (0.30, 0.0),           # 30% DD -> flat
    ],
    vol_balance=False,         # cross-asset vol equalisation
    kelly_fraction=0.5,        # half-Kelly position sizing
    kelly_lookback=252,        # trailing bars for Kelly estimation
    vol_target_mode="asset",   # "asset" (default) or "portfolio"
)
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `vol_target` | float | None | Annualised target volatility (e.g., 0.15). None = disabled. |
| `vol_lookback` | int | 20 | Rolling window for vol estimation (bars) |
| `max_position_weight` | float | 1.0 | Max absolute weight per asset |
| `max_leverage` | float | 2.0 | Max sum of absolute weights (multi-asset runs only). Single-asset runs do not apply it and raise `ValueError` if it is below `max_position_weight` (N-12); use `BacktestConfig.max_gross_leverage` there |
| `dd_thresholds` | list | [] | Drawdown control breakpoints |
| `vol_balance` | bool | False | Inverse-vol cross-asset balancing |
| `kelly_fraction` | float | 0.0 | Kelly sizing fraction (0 = disabled, 0.5 = half-Kelly) |
| `kelly_lookback` | int | 252 | Trailing bars for Kelly return estimation |
| `vol_target_mode` | str | "asset" | "asset": per-asset vol scaling; "portfolio": covariance-based w'Σw scaling (see below) |

### Financing and Leverage Limit (engine-only; `BacktestConfig`)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `debit_rate` | float | 0.0 | Annual interest on negative cash |
| `credit_rate` | float | 0.0 | Annual interest on positive cash (short proceeds included: full rebate) |
| `short_borrow_rate` | float | 0.0 | Annual fee on short notional (marked at the bar's close) |
| `max_gross_leverage` | float or None | None | Targets scaled so that sum of abs(weights) stays within it |

Bars are labelled at their open, so the cash held from open i to open i+1 is
charged for exactly that time (365.25-day year), before the fill at open i+1;
the last bar's open-to-close stub is not charged. Financing is reported as
`Result.financing_paid` and is not part of trade P&L. FX swap/rollover points
are not modelled. These fields are not yet exposed through services, API, CLI
or UI.

### Adjustment Order

Single-asset: vol target -> Kelly -> position clamp -> drawdown control

Multi-asset: stop-out block -> vol target / vol balance -> Kelly -> position clamp -> leverage cap -> drawdown control

`max_position_weight` (all runs) and `max_leverage` (multi-asset runs only; see N-12 above) are hard limits on the final weight:
Kelly can size up only to the caps, and drawdown control (which only reduces
exposure) is applied last.

### Leverage Caps in Multi-Asset Runs (N-07)

`max_leverage` (risk manager) and `max_gross_leverage` (config) cap the
**actual** gross exposure after each open's rebalance, measured at the fill
price against the equity the targets are sized from:

- An asset blocked after a stop-out (no same-side re-entry) is set to 0
  before the caps, so it reserves no budget and the others may use it.
- Holdings that cannot change at the next open (zero-volume fill bar, a
  one-position-only or rebalance-band skip) count at their current exposure,
  valued at that open; only the other assets are scaled.
- A position that `volume_limit` lets reduce only partly counts at the
  exposure it can actually reach.
- Exception: if holdings that cannot trade already exceed the cap on their
  own (price moves), the tradable assets are set to 0 and gross stays above
  the cap until those holdings can trade.
- Within one open, sells execute before buys, so a new short may fill before
  a short cover; the gross after the open is within the cap, but the
  intermediate state inside the open can briefly exceed it.

### Volatility Targeting (B-08)

Two explicitly selectable modes (`vol_target_mode`), both using close-to-close
returns over the last `vol_lookback` bars (no scaling before that), capped at
5x to prevent blow-up in low-vol regimes:

- **asset** (default, unchanged behaviour): each asset's weight is multiplied
  by `vol_target / asset_vol`. This hits the target only for a weight of 1,
  ignores correlation, and the `max_position_weight` clamp caps any scale-up
  (with the default 1.0 it can only de-lever).
- **portfolio**: the whole weight vector is scaled by
  `vol_target / sqrt(w' Σ w · P)`, Σ the rolling covariance of the assets'
  returns. A single asset uses `w² σ²`, so the position's own volatility hits
  the target whatever the signal's magnitude (its sign is kept). With
  `vol_balance`, balancing is applied before the covariance scaling; a
  stopped-out asset is zeroed first, so the others are scaled to the target.
  Portfolio mode runs on the Python engine path.

### Drawdown Control

Piecewise-linear exposure reduction based on peak-to-trough drawdown. Interpolates between breakpoints:

- (0%, 100% exposure) -> (20% DD, 50% exposure) -> (30% DD, 0% exposure)

### Kelly Criterion (B-09)

Scales signals by the Kelly-optimal fraction estimated from the strategy's
**unscaled** returns: `r_t = w_pre[t-1] · ret_t`, where `w_pre` is the
pre-Kelly weight (signal × vol targeting × vol balance) and `ret_t` the
asset's close-to-close return, before costs (multi-asset: summed over
assets). It does not use the strategy's own (Kelly-scaled) equity, so its
sizing cannot feed back into the estimate. Stop-out blocks and leverage-cap
locks are not part of the estimate (it depends on signals and prices only);
the backtester passes the signal series to `prepare()`, and Kelly raises if it
was not given one.

Formula: `f* = mean(r) / var(r)` over the last `kelly_lookback` returns.

- Warm-up (fewer than `kelly_lookback` returns): scale 1.0.
- Zero variance: 2.0 if the mean is positive (Kelly is unbounded), else 0.
- After a flat stretch of at least `kelly_lookback` bars every return is 0,
  so the first entry bar gets scale 0; the scale can then swing between 0
  and 2 on a few returns until the window fills.

The `kelly_fraction` parameter acts as a damping factor:

- `0.0` -- Disabled (no effect)
- `0.5` -- Half-Kelly (recommended for practical use)
- `1.0` -- Full Kelly (theoretically optimal but aggressive)

The Kelly scale is capped at 2.0 for safety.

## Benchmark

Every backtest reports a buy-and-hold benchmark (`Result.benchmark_equity`),
which alpha, beta, information ratio and tracking error are measured against.
It is simulated by the same engine as the strategy, so the two curves are
comparable net of costs (B-07, user decisions 2026-12-19 and 2026-12-20):

- **Exposure:** fully invested from the first possible fill, `open[1]`
  (signal 1 on every bar), and never rebalanced afterwards. Multi-asset runs
  use an equal-weight portfolio: weight 1/N per asset, bought at `open[1]`
  and held.
- **Inherited from the strategy's config:** the cost model, `volume_limit`,
  financing rates and `close_on_end`, plus the zero-volume rule.
- **Not inherited:** the risk manager, `max_gross_leverage`, stop-loss /
  take-profit, position mode and the rebalance band. The benchmark always
  stays fully invested, whatever leverage cap or risk settings the strategy
  uses.
- A bar with a non-positive open raises in the benchmark run even if the
  strategy itself would not trade on it (bad data).

## Metrics Output

Every backtest produces these metrics:

| Metric | Description |
|--------|-------------|
| `total_return` | Total portfolio return |
| `cagr` | Compound annual growth rate |
| `sharpe` | Annualised Sharpe ratio |
| `sortino` | Annualised Sortino ratio |
| `max_drawdown` | Maximum peak-to-trough drawdown |
| `volatility` | Annualised portfolio volatility |
| `win_rate` | Fraction of profitable trades |
| `profit_factor` | Gross profit / gross loss |
| `avg_trade` | Average trade PnL |
| `total_trades` | Number of completed trades |
| `alpha` | Jensen's alpha vs buy-and-hold |
| `beta` | Beta vs buy-and-hold |
| `information_ratio` | Information ratio vs buy-and-hold |
| `tracking_error` | Tracking error vs buy-and-hold |

## Robustness Score and Approval Evidence (B8)

- **Untested components are excluded** (user decision 2026-12-20): a
  component that was not tested (no DSR, no permutation test, no OOS ratio,
  cost sensitivity not run, fewer than 2 regimes, or regime CV undefined)
  scores None, and the total is the weighted mean of the tested components
  with the weights renormalised. The total is None when nothing was tested.
  A single tested component is therefore the whole total (DSR 0.99 alone
  gives 99, grade A). In approval the DSR also counts twice: once in its own
  check and once through the robustness total.
- **Cost sensitivity:** `breakeven_bps` None (or NaN) = not tested; `inf` =
  tested and never crosses zero. Use
  `CostSensitivityResult.evidence_breakeven_bps` to pass a sweep's result
  (0 if the metric is already <= 0 at the lowest cost; the highest swept cost,
  a lower bound, if it never crosses within the sweep).
- **Effective cost:** the margin is breakeven / the cost actually paid
  (`Result.effective_cost_bps` = costs paid / traded notional). With no
  fills or zero cost the margin check is skipped. For convex costs
  (sqrt impact) this is the run's *average* cost per unit traded, not a
  marginal cost, while the breakeven sweep is in flat bps.
- **Regime Sharpe CV** = std / |mean| of the per-regime Sharpes, undefined
  when |unweighted mean| < 0.1 (annualized); the regime stability score uses
  the same rule. A strategy whose regime Sharpes have opposite signs and a
  near-zero mean can then no longer be rejected on regime grounds; only the
  "profitable regimes" caution applies. Threshold recalibration on null
  strategies is deferred.
- **Per-regime Sharpe / volatility** use the full annualization factor P
  (G-02); they are standard statistics of each regime's own returns.

## Research Pipeline Selection (C-02)

- Each candidate's Sharpe is deflated twice: `deflated_sharpe` over its own
  search (N = 1 + grid size for walk-forward, 1 + attempted Bayesian trials
  otherwise), and `pipeline_deflated_sharpe` over the whole run (N = all
  trials of all candidates, failed candidates counting 1, plus manual
  reruns; dispersion = std of all candidates' trial Sharpes pooled).
  Approval, robustness and ranking use the pipeline DSR. N is a raw upper
  bound (correlated and duplicate trials counted); effective-N clustering is
  an open limitation. Uncomputable DSRs are null and earn no rank credit.
- Selection uses training (in-sample) or walk-forward evidence only. The
  holdout (`holdout`, or `validation_config.locked_final_holdout`, in
  [0, 1)) is locked: it is evaluated once, only for the finally selected
  strategies, and reported as `holdout_metrics` / `holdout_sharpe`. An
  aborted run does not evaluate it.

## Date Ranges and Dataset References (D-03)

- **Range ends** (every lake load: `lake://` URIs, `load_symbol`,
  `load_timeframe`, `load_range`, and DatasetRefs; user decision
  2026-12-21): a date-only end, `"YYYY-MM-DD"` or `"YYYYMMDD"` or a
  `datetime.date`, includes that whole day (`< next day 00:00 UTC`). An end
  with a time (an ISO datetime string, or a `datetime` / `pd.Timestamp`
  object, even at midnight) is inclusive as given. Naive values are UTC.
  `start` is inclusive. Other end values raise.
- **DatasetRef loads** load exactly the referenced catalog generation, in
  research and non-research mode alike. The load fails (`DatasetRefError`,
  HTTP 422 via the API) if the generation or any file does not match the
  ref's source, symbol, timeframe and layer, if a listed file is missing,
  if a file's bytes no longer match the registered hash, or if the files
  cannot be combined. A ref is never served from another layer.
- **Layer is required** (B9c, user decision 2026-12-21): every DatasetRef
  (Python `DatasetRef`, API `dataset_ref`) must name its layer, one of
  `raw`, `bronze`, `silver`, `gold`; there is no default and the layer is
  never inferred from the timeframe. A missing or unknown layer raises
  (HTTP 422 via the API). Today only the gold cache registers generations
  (imports do not, D-02); an error for a layer without generations lists
  the layers that exist.
- **Snapshots load only through a DatasetRef.** `load_timeframe` and
  `load_symbol` have no `snapshot` argument any more (it inferred the layer
  and skipped the hash checks).
- **Known limitation (A-11, open):** a generation is one monthly partition
  and is not immutable. `snapshot="latest"` loads the latest-written month,
  and rewriting a month moves its file to a new generation, so older
  generation ids and tagged snapshots then fail to load (by design: their
  bytes no longer exist).

## Dashboard: Bayesian Search-Space Syntax (N-10)

The Bayesian page's text boxes follow its caption (user decision 2026-12-21):

| Input | Meaning |
|---|---|
| `low,high` | range: int if both bounds are ints, float if either has decimals or **float** is ticked |
| `low,high,float` | float range |
| `low,high,step=S` (optionally `,float`) | stepped range |
| `v` or `v1,v2,v3,...` | discrete choices (never low / high / step) |

Rejected with an error: empty input, non-finite numbers (`nan`, `inf`),
`low >= high`, a step that is not positive or does not divide `high - low`
exactly (Optuna would otherwise silently lower the upper bound), duplicate
choices (they skew sampling), and `float` / `step=` with anything other
than two bounds. Stop-loss and take-profit boxes take the same syntax in
**percent** (values > 0) and always produce fractions as float ranges or
float choices (e.g. `1,10` -> 1 %..10 %; `1,2,3` -> choices 1 %, 2 %, 3 %;
`5` -> the single choice 5 %).

The API's JSON `param_space` format (`docs/api-reference.md`) is a separate
contract and is unchanged.

## Dashboard: Presets (N-09)

Presets can be saved and exported, but **loading is disabled** until it can
apply all fifteen preset fields to the sidebar (user decision 2026-12-21).
