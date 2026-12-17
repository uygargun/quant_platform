# Statistical validation, optimization and Monte Carlo

## Probabilistic and Deflated Sharpe (Bailey & López de Prado 2012/2014)

Work in **per-period (non-annualized)** units, with n = number of return observations:

```
σ̂(SR) = sqrt( (1 − γ3·SR + (γ4 − 1)/4 · SR²) / (n − 1) )   # γ3 skew, γ4 raw kurtosis
       = sqrt( (1 + ½SR² − γ3·SR + (κ/4)·SR²) / (n − 1) )   # κ = γ4 − 3 = excess kurtosis
PSR(SR*) = Φ( (SR − SR*) / σ̂(SR) )
DSR = PSR(SR0),  SR0 = sqrt(V[SR_k]) · ( (1−γ)·Φ⁻¹(1 − 1/N) + γ·Φ⁻¹(1 − 1/(N·e)) )
```

Here γ ≈ 0.5772 (Euler–Mascheroni), N = effective number of independent trials, and V[SR_k] = variance across trials of the **per-period** Sharpe estimates.

**Unit trap.** Feeding an annualized SR with n = bar count understates σ̂ by ≈ √P. DSR then saturates at 0 or 1, and noise "passes".
- Worked check: daily SR_ann = 1.0 over n = 1,000. Per-period SR = 1/√252 = 0.063 → σ̂ ≈ √(1.002/999) = 0.0317 per period ≈ **0.50 annualized**.
- An implementation returning ≈ 0.039 has the unit bug.

**Calibration test (required).**
1. Run the full optimizer on M independent random walks; the target is ≥ 40 for a quick check, ≥ 200 before claiming calibration.
2. Fraction with DSR > 0.95 should be ≤ ~5%. With M = 40, expect ≤ about 4 hits.
3. The per-run outcome is binary, so the estimate is noisy: report the hit count and a binomial confidence interval.

`scripts/check_null_calibration.py` does this.

**Trial accounting.**
- N must count *everything* tried on the same data: grid points, Bayesian trials (including failed or pruned ones), strategy candidates, manual reruns.
- Correlated trials reduce the effective N. Estimate it, for example by clustering trial return series.
- Selecting the best of K candidates, each with its own DSR, without deflating across K is a multiple-testing error.

## Permutation and randomization tests

- p-value = `(1 + #{null ≥ observed}) / (1 + n_perm)`. It is never 0.
- The null must preserve what is not under test. A circular shift of the signal preserves autocorrelation and turnover. Block or IID shuffles raise turnover, so under costs the null pays more and the test becomes anti-conservative.
- Failed null runs: exclude them and report how many. Do not count them as "null lost".

## Walk-forward / OOS

- Parameters come only from the train window.
- **Signals in the test window must be computed with history**: `strategy(df[:test_end]).iloc[test_start:test_end]`. Causal indicators need the past, not the future.
  - Recomputing on the test slice alone forces a warm-up inside every fold.
  - Example: SMA 50 on a 63-bar fold leaves about 49 flat bars.
  - This biases OOS toward 0 and favours short lookbacks.
- Test windows must not overlap (`step ≥ test_len`), and the stitched OOS index must be unique and monotonic.
- **Embargo** removes bars between train and test. **Purging** (López de Prado) removes training observations whose *label horizon* overlaps the test window. It applies only when labels span multiple bars. Do not call a method "purged" without that.
- The train config and test config must be identical except for capital and liquidation. Build both with `dataclasses.replace(base_cfg, ...)`, never by re-listing fields.
- IS→OOS ratio: undefined when IS ≤ 0, and the sign flips mislead. Prefer the difference OOS − IS, rank stability, or the probability of backtest overfitting (CSCV/PBO).
- Parameter stability: numeric parameters → CV or dispersion. Categorical → mode frequency. `None` must be handled.
- **Holdout:** touched once, for the finally selected strategy. Evaluating every candidate on the holdout and then ranking on it turns the holdout into a training set.

## Monte Carlo on strategy returns

- Bootstrap paths must start at the initial capital (prepend it). Otherwise drawdowns from the first bar are lost.
- The block bootstrap preserves short-range dependence. Prefer the circular or stationary variant (Politis–Romano) to avoid edge under-sampling. Block length should be on the order of the autocorrelation horizon.
- Ruin needs one sign convention end to end:
  - drawdown-ruin: `min(E/peak − 1) ≤ −x`
  - capital-ruin: `min(E/E_0 − 1) ≤ −x`
  
  Test that a zero-drawdown curve gives `prob_ruin = 0` through every interface.
- Medians and percentiles come from `np.median` / `np.percentile`, never from indexing an unsorted array.
- **Interpretation:** resampling realized returns gives dispersion *conditional on the backtest being representative*. It does not include parameter-selection uncertainty and is not a calibrated forecast. Say so in outputs.

## Approval and robustness scores

- Missing evidence is "missing". It must not get the best score, for example an untested cost sensitivity treated as "never breaks even".
- Evidence flags (OOS present, trial accounting present) must reflect what actually ran.
- Calibrate thresholds by running the approval pipeline on null strategies. The false-approval rate should be near the intended α.
