# Performance and risk metrics: definitions, units, worked numbers

Notation: per-period simple returns `r_t = E_t/E_{t−1} − 1`; P = periods per year; per-period risk-free `rf_p`.

## Annualization (verify first; errors propagate everywhere)

- P is a property of the **asset calendar**, not of a median time delta. The table gives *approximate* values to sanity-check against; confirm the actual P from `bars / years elapsed` in the data and flag a material mismatch (for example more than about 10%).

  | Bars | Approximate P |
  |---|---|
  | US equities daily | ≈ 252 |
  | FX daily (5-day week) | ≈ 260 |
  | Crypto daily | 365 |
  | FX hourly (24×5) | ≈ 24·5·52 ≈ 6,200 |
  | Crypto hourly | 8,760 |

- Sharpe and vol scale with √P, so a 20% error in P is a ≈ 10% error in Sharpe and vol.

## Formulas

| Metric | Definition | Common bugs |
|---|---|---|
| Total return | `E_T/E_0 − 1` | Using the wrong `E_0` (it must be initial capital, before any trade) |
| CAGR | `(E_T/E_0)^(1/years) − 1`, years = calendar span / 365.25 | Using bar counts instead of time |
| Volatility | `std(r, ddof=1)·√P` | — |
| Sharpe | `mean(r − rf_p)/std(r − rf_p)·√P` (arithmetic) | Geometric return ÷ vol; annual rf not de-annualized |
| Sortino | `mean(r − MAR)/DD·√P` with `DD = sqrt(mean(min(r − MAR, 0)²))` over **all** observations | `std(negative returns)`, which subtracts the negatives' own mean and drops the zeros |
| Max drawdown | `min_t(E_t/max_{s≤t}E_s − 1)` with the path **starting at initial capital** | Peak starting after the first return |
| Calmar | `CAGR/|MDD|` | — |
| Beta | `cov(r_s, r_b)/var(r_b)` | — |
| Jensen alpha | `(mean(r_s − rf_p) − β·mean(r_b − rf_p))·P` | — |
| Tracking error | `std(r_s − r_b)·√P` | — |
| Information ratio | `mean(r_s − r_b)/std(r_s − r_b)·√P` | — |

The benchmark must use the same timestamps, exposure timing and cost basis as the strategy.

## Worked examples (use them as regression tests)

**Sortino.** r = [0.03, −0.01, 0.01, −0.02, 0.02], MAR = 0, P = 252.
- mean = 0.006.
- Squared downside terms: [0, 1e-4, 0, 4e-4, 0] → mean = 1e-4 → DD = 0.01.
- Sortino = 0.006/0.01·√252 = **9.525**.
- The wrong `std(negatives)` = std([−0.01, −0.02]) = 0.00707, which gives 13.47.

**Max drawdown with initial capital.** Capital 100, r = [−0.10, +0.05].
- Equity path [100, 90, 94.5] → MDD = **−10%**.
- If the path omits the initial 100, it starts at 90 → MDD = 0 (wrong).

**Sharpe annualization.** Daily mean 0.0004, std 0.01, P = 252 → SR = 0.04·15.875 = **0.635**. With P = 365 → 0.764.

## Trade statistics

- A **trade** is a round trip, from entry to flat (or flip), possibly built from several fills. Counting partial rebalance slices as trades inflates the count and distorts win rate and profit factor.
- Win rate = winning round trips / round trips.
- Profit factor = Σ gains / |Σ losses|. It is inf when there are no losses. Make sure an inf value does not break optimizer ranking or JSON.
- Open positions at the end must be either reported (unrealized) or force-closed. They must never be silently ignored.

## Edge cases every metric must handle

- Zero variance → defined value (0 or NaN, documented), no crash.
- Fewer than 2 observations.
- Negative or zero equity: CAGR, log returns and drawdown are undefined. The code must say so.
- NaN returns from a missing benchmark.
- The first `pct_change` NaN: decide whether to drop it or fill it with 0, and use the same choice everywhere (it changes the mean, std and n).
