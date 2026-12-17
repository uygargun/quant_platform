# Execution simulation and portfolio accounting: definitions and checks

## Timing contract

- A signal computed from data up to and including bar *t* (its close) can trade no earlier than bar *t+1*'s open.
- Sizing at *t* may use the equity marked at close *t*. The fill price is open *t+1*.
- Anything computed from bar *t+1* (or later) data and used for a decision at *t* is look-ahead. This includes high/low, volume, close, and rolling statistics that include *t+1*.
- Volume-based limits and costs for a fill at open *t+1* may use volume up to bar *t* only.
- A benchmark is comparable only if it has the same exposure timing: first exposure at open *t+1*, the same cost basis, the same calendar.

## Holdings accounting (single asset)

State: `cash`, `holdings` (signed shares), average entry `avg`, accumulated costs.

| Event | Update |
|---|---|
| Fill of Δ shares at price p with cost c | `cash -= Δ·p + c` |
| Mark at close C | `equity = cash + holdings·C` |
| Increase (same side) | `avg' = (avg·|h| + p·|Δ|)/(|h|+|Δ|)` |
| Reduce `q` shares (same side) | realized gross `= side·(p − avg)·q` |
| Flip | close the full position at p, then open the remainder at p. Split the fill cost by notional between the two legs. |

**Invariants (must hold for any input):**
1. `final_equity − initial_capital = Σ realized_pnl + unrealized_pnl` (net of all costs).
2. Per trade: `pnl = gross_pnl − cost`.
3. When flat at the end: `Σ trade.pnl = final_equity − initial_capital`.
4. `Σ trade.cost + open-position accumulated cost = Σ all charged costs`.
5. Every fill price lies within that bar's [low, high]. A violation means the engine traded at a price that never existed.
6. The Numba and Python paths give identical equity, trades and open positions for the same config.

### Worked example (zero cost)

Capital 10,000. Signal = 1 at bar 0. Bars (O, C): b1 (100, 110), b2 (120, 120).
- Fill at b1 open 100 → 100 shares, cash 0.
- Equity: b0 10,000; b1 11,000; b2 12,000.
- If the engine keeps targeting weight 1, at b1 the target is `11,000/120 = 91.67` shares, so it sells 8.33 shares at 120. That is a *rebalancing* trade.
- Decide explicitly whether that is intended. Trade statistics should report round trips, not rebalance slices.

## Stops and take-profits (intrabar, OHLC only)

- The trigger level is defined from a reference price. Document which one: entry, average entry or trailing.
- **Gap rule:**
  - Long stop at S: if `open ≤ S` the fill is the open (or worse), else S when `low ≤ S`.
  - Long take-profit at T: if `open ≥ T` the fill is the open, else T when `high ≥ T`.
  - Shorts are symmetric.
- If both stop and take-profit fall inside one bar and the order is unknown, assume the stop fires first (conservative) and document it.
- **After a stop-out**, define the re-entry policy: wait for a signal reset, apply a cooldown, or re-enter immediately. Immediate re-entry on a persistent signal makes the stop mostly cosmetic. Verify the policy matches what the user intends.
- **Worked example:** long 100 shares @100, stop 5% → S = 95. The next bar is O 80 / H 81 / L 78 / C 80.
  - Expected exit 80, PnL −2,000.
  - Exit 95 (PnL −500) is wrong, because 95 is outside [78, 81].

## Position modes

- **Target-weight (pyramiding)** rebalances to `equity·w/price` every bar. Expect turnover even for a constant w. Check whether a rebalance threshold exists and what it costs.
- **One-position-only**: same-direction signals are ignored while the position is open. A zero or opposite signal closes or flips it. Check what happens to sizing drift and to signals after a stop.

## Costs

- Cost is charged on **traded notional** `|Δ|·p`, never on unchanged holdings.
- A flip trades `|h| + |h'|` notional.
- Commission, spread and slippage add up. A "more realistic" model must not silently drop commission.
- Square-root impact: `cost ≈ k·σ·√(Q/V)·notional`, where V is **average daily volume** (not a single intraday bar's volume) and σ is daily vol. Zero or missing volume must raise or fall back explicitly. Silently returning zero cost is wrong.
- Volatility-scaled slippage must use trailing volatility only. A full-sample normalizer is look-ahead.
- Leverage or shorting without financing understates costs. Check for interest on negative cash, borrow fees and FX swap/rollover.

## Risk sizing

- **Vol targeting.** A scalar `σ_target/σ̂` gives target *strategy* vol only if σ̂ is the strategy's (or portfolio's) vol. Asset vol works only when |w| = 1. Portfolio vol is `√(wᵀΣw)` and includes correlations.
- **Clamps and leverage caps** must be the *last* transformation. Assert `|w_i| ≤ max_weight` and `Σ|w_i| ≤ max_leverage` after every scaling step (Kelly, vol target, drawdown).
- **Kelly (continuous):** `f* = μ/σ²` of the *unscaled* strategy excess returns, in per-period units. Estimating it from already-scaled equity creates a feedback loop. Degenerate variance should give 0 or conservative sizing, not 1.
- **Drawdown control:** `dd = (peak − equity)/peak` using equity known at decision time.
- The annualization used in risk sizing must match the asset calendar, and should honour a configured `periods_per_year`.

## Multi-asset

- The calendars must align. A NaN price for one asset must raise or be handled explicitly, never propagate into equity.
- Single-asset results must equal multi-asset results run with one asset, for every config flag (close-on-end, stops, costs, open-position report).
