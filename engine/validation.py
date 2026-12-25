"""
Statistical validation toolkit for backtest results.

Provides overfitting detection and robustness analysis:
  - Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014)
  - Sharpe ratio standard error and p-value (Lo, 2002)
  - Permutation test for strategy significance
  - In-sample vs out-of-sample degradation analysis
  - Parameter stability across walk-forward folds
  - Cost sensitivity sweep (breakeven analysis)

All functions are pure: they take data in and return results out.
No engine coupling beyond importing Backtester for permutation/cost sweep.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from math import exp, sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm

_EULER_GAMMA = 0.5772156649015329  # Euler-Mascheroni constant



# ================================================================== #
#  Sharpe ratio inference                                              #
# ================================================================== #

def sharpe_se(sharpe: float, n: int, skew: float = 0.0, kurt: float = 0.0, *,
              periods_per_year: int) -> float:
    """Standard error of an annualized Sharpe ratio (Lo, 2002; Mertens, 2002).

    The higher-moment formula holds for the PER-PERIOD Sharpe (A-02), so the
    annualized input is converted first:
      SR_p = SR / sqrt(P)
      SE_p = sqrt( (1 - skew*SR_p + (kurt + 2)/4 * SR_p^2) / (n - 1) )
      SE   = SE_p * sqrt(P)
    ((kurt + 2)/4 = 1/2 + kurt/4 is Mertens' term with excess kurtosis.)

    Args:
        sharpe: Observed annualized Sharpe ratio.
        n:      Number of per-period return observations.
        skew:   Sample skewness of per-period returns.
        kurt:   Sample excess kurtosis of per-period returns (normal = 0).
        periods_per_year: The P the Sharpe was annualized with. Required:
            the statistics never infer units.

    Returns:
        Standard error on the same (annualized) scale as ``sharpe``.
    """
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")
    if n <= 1:
        return float("inf")
    root_p = sqrt(periods_per_year)
    sr_p = sharpe / root_p
    v = (1 - skew * sr_p + (kurt + 2) / 4 * sr_p ** 2) / (n - 1)
    return sqrt(max(v, 0.0)) * root_p


def sharpe_pvalue(sharpe: float, n: int, skew: float = 0.0,
                  kurt: float = 0.0, *, periods_per_year: int) -> float:
    """One-sided p-value: P(true Sharpe <= 0 | observed), annualized input.

    Tests H0: true Sharpe <= 0 vs H1: true Sharpe > 0.
    """
    se = sharpe_se(sharpe, n, skew, kurt, periods_per_year=periods_per_year)
    if se <= 0 or se == float("inf"):
        return 1.0
    return float(1.0 - norm.cdf(sharpe / se))


def deflated_sharpe(
    observed_sharpe: float,
    n_bars: int,
    n_trials: int,
    skew: float = 0.0,
    kurt: float = 0.0,
    *,
    sharpe_std: float,
    periods_per_year: int,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Probability that the observed Sharpe exceeds the expected maximum Sharpe
    of n_trials strategies on pure noise, after adjusting for non-normal
    returns. Computed in per-period units (A-02):
      SR_p  = observed / sqrt(P),  std_p = sharpe_std / sqrt(P)
      SR0   = std_p * ((1 - gamma) Phi^-1(1 - 1/N) + gamma Phi^-1(1 - 1/(N e)))
      DSR   = Phi( (SR_p - SR0) / SE_p ),  SE_p as in sharpe_se (n - 1)

    Args:
        observed_sharpe: Best annualized Sharpe from the search.
        n_bars:          Number of per-period return observations.
        n_trials:        Number of parameter combinations (or strategies) tested.
        skew:            Sample skewness of per-period returns.
        kurt:            Sample excess kurtosis of per-period returns.
        sharpe_std:      Cross-trial std of the trials' annualized Sharpes
                         (same P). Required: there is no neutral default. If it
                         is not finite with n_trials > 1, DSR is NaN.
        periods_per_year: The P the Sharpes were annualized with. Required.

    Returns:
        DSR in [0, 1]. Values > 0.95 suggest the Sharpe is unlikely to be
        pure noise. Values < 0.95 are suspect.
    """
    if periods_per_year <= 0:
        raise ValueError(f"periods_per_year must be positive, got {periods_per_year}")
    if sharpe_std < 0:
        raise ValueError(f"sharpe_std must be non-negative, got {sharpe_std}")
    if n_trials <= 0 or n_bars <= 1:
        return 0.0

    root_p = sqrt(periods_per_year)
    sr_p = observed_sharpe / root_p

    # Expected maximum per-period Sharpe under the null (Euler-Mascheroni approx.)
    if n_trials == 1:
        e_max = 0.0
    elif not np.isfinite(sharpe_std):
        return float("nan")
    else:
        e_max = (sharpe_std / root_p) * (
            (1 - _EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials)
            + _EULER_GAMMA * norm.ppf(1.0 - 1.0 / (n_trials * exp(1)))
        )

    se_p = sharpe_se(observed_sharpe, n_bars, skew, kurt,
                     periods_per_year=periods_per_year) / root_p
    if se_p <= 0 or se_p == float("inf"):
        return 0.0
    return float(norm.cdf((sr_p - e_max) / se_p))


# ================================================================== #
#  Permutation test                                                    #
# ================================================================== #

@dataclass
class PermutationResult:
    """Permutation test report (A-26, C-05)."""
    p_value: float           # (n_beating + 1) / (n_valid + 1)
    n_beating: int           # valid null paths with metric >= the real one
    n_valid: int             # null paths that ran
    n_failed: int            # null paths that raised (excluded, reported)
    method: str
    real_metric: float
    real_turnover: float     # annualized turnover of the real strategy
    null_turnover_mean: float  # mean turnover of the valid null paths


def permutation_test(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    cfg,
    n_perms: int = 1000,
    metric: str = "sharpe",
    seed: int | None = None,
    method: str = "circular_shift",
    block_size: int = 20,
    min_shift: int | None = None,
) -> PermutationResult:
    """Permutation test: is the strategy better than re-timed signals?

    Each null path re-times the real signal (default: a random circular
    shift, which keeps its turnover and so its trading costs, C-05; "block"
    and "iid" add signal changes at the joins, so the null pays more costs)
    and re-runs the backtest. p = (k + 1) / (n_valid + 1), k = null paths
    whose metric >= the real one, n_valid = null paths that ran; a null path
    that raises or returns a non-finite metric is excluded and counted in
    ``n_failed`` (A-26). Raises if no null path ran.

    Circular shifts are drawn from [min_shift, n - min_shift] (default
    max(block_size, n // 10)): a shift close to 0 or n makes a signal built
    from past prices line up with returns it was computed from (the wrap
    leaks the future). Set ``min_shift`` to at least the strategy's longest
    lookback. p is at least 1 / (n_valid + 1), so p <= 0.01 needs >= 99
    permutations.
    """
    from engine.backtest import Backtester

    real_result = Backtester(cfg).run(df, signals)
    real_val = real_result.metrics[metric]
    if not np.isfinite(real_val):
        raise ValueError(f"real strategy's {metric} is not finite ({real_val})")

    rng = np.random.default_rng(seed)
    sig_values = signals["signal"].values.copy()
    n_beating = n_failed = 0
    null_turnover: list[float] = []

    for _ in range(n_perms):
        perm_values = _resample_signal_null(sig_values, rng, method, block_size,
                                            min_shift=min_shift)
        perm_signals = pd.DataFrame({"signal": perm_values}, index=signals.index)
        try:
            perm_result = Backtester(cfg).run(df, perm_signals)
        except ValueError:
            n_failed += 1
            continue
        if not np.isfinite(perm_result.metrics[metric]):
            n_failed += 1          # a non-finite null metric is a failed path
            continue
        null_turnover.append(perm_result.metrics.get("turnover", float("nan")))
        if perm_result.metrics[metric] >= real_val:
            n_beating += 1

    n_valid = n_perms - n_failed
    if n_valid == 0:
        raise ValueError(f"no permutation ran: all {n_perms} null paths raised")
    return PermutationResult(
        p_value=(n_beating + 1) / (n_valid + 1),
        n_beating=n_beating, n_valid=n_valid, n_failed=n_failed, method=method,
        real_metric=float(real_val),
        real_turnover=float(real_result.metrics.get("turnover", float("nan"))),
        null_turnover_mean=float(np.nanmean(null_turnover)) if null_turnover else float("nan"),
    )


def permutation_pvalue(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    cfg,
    n_perms: int = 1000,
    metric: str = "sharpe",
    seed: int | None = None,
    method: str = "circular_shift",
    block_size: int = 20,
    min_shift: int | None = None,
) -> float:
    """p-value of ``permutation_test`` (see there): (k + 1) / (n_valid + 1),
    never 0; p < 0.05 -> significant at 95%."""
    return permutation_test(df, signals, cfg, n_perms=n_perms, metric=metric, seed=seed,
                            method=method, block_size=block_size,
                            min_shift=min_shift).p_value


def _resample_signal_null(
    values: np.ndarray,
    rng: np.random.Generator,
    method: str,
    block_size: int,
    min_shift: int | None = None,
) -> np.ndarray:
    """Generate a null signal path while preserving more structure than IID shuffle."""
    n = len(values)
    if n == 0:
        return values.copy()
    if method == "circular_shift":
        m = max(block_size, n // 10) if min_shift is None else int(min_shift)
        if n - 2 * m < 1:
            raise ValueError(f"circular_shift needs n > 2 * min_shift (n={n}, min_shift={m})")
        shift = int(rng.integers(m, n - m + 1))
        return np.roll(values, shift)
    if method == "block":
        block_size = max(1, min(block_size, n))
        n_blocks = int(np.ceil(n / block_size))
        starts = rng.integers(0, n - block_size + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
        return values[idx]
    if method == "iid":
        out = values.copy()
        rng.shuffle(out)
        return out
    raise ValueError("method must be 'block', 'circular_shift', or 'iid'")


# ================================================================== #
#  Cost sensitivity                                                    #
# ================================================================== #

@dataclass
class CostSensitivityResult:
    """Output of a cost sensitivity sweep."""
    sweep: pd.DataFrame          # columns: cost_bps, metric_value
    metric: str                  # which metric was swept
    breakeven_bps: float | None  # cost at which metric crosses zero (None if never)

    @property
    def evidence_breakeven_bps(self) -> float:
        """Breakeven for ``ValidationEvidence.breakeven_bps`` (None there
        means "not tested", so this never returns None):

        - the interpolated breakeven when the metric crosses zero;
        - 0.0 when the metric is already <= 0 at the lowest swept cost;
        - otherwise the highest swept cost, a lower bound (the metric stays
          positive over the whole sweep; never inf, which would claim
          immunity to any cost).
        """
        if self.breakeven_bps is not None:
            return float(self.breakeven_bps)
        sweep = self.sweep.sort_values("cost_bps")
        if not len(sweep) or not (sweep[self.metric].iloc[0] > 0):
            return 0.0
        return float(sweep["cost_bps"].iloc[-1])

    def summary(self) -> str:
        lines = ["--- Cost Sensitivity ---"]
        for _, row in self.sweep.iterrows():
            val = row[self.metric]
            lines.append(f"  {row['cost_bps']:6.1f} bps → {self.metric} = {val:+.4f}")
        if self.breakeven_bps is not None:
            lines.append(f"  Breakeven: {self.breakeven_bps:.1f} bps")
        else:
            lines.append("  Breakeven: metric never crosses zero")
        lines.append("-" * 38)
        return "\n".join(lines)


def cost_sensitivity(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    cfg,
    cost_range_bps: list[float] | None = None,
    metric: str = "sharpe",
) -> CostSensitivityResult:
    """Sweep transaction costs and track metric degradation.

    Runs the same backtest at multiple cost levels to find the breakeven
    point where the metric crosses zero.

    Args:
        df:             OHLCV price DataFrame.
        signals:        DataFrame with 'signal' column.
        cfg:            BacktestConfig (used as template). Every field is kept
                        except cost_model, which is replaced by FlatCost(bps)
                        at each level: a non-flat caller model is discarded,
                        and the sweep and breakeven are in flat bps per fill.
        cost_range_bps: List of cost levels in basis points. Defaults to
                        [0, 2, 5, 7, 10, 15, 20, 30, 50].
        metric:         Metric to track (default "sharpe").

    Returns:
        CostSensitivityResult with sweep DataFrame and breakeven cost.
    """
    from engine.backtest import Backtester
    from engine.costs import FlatCost

    if cost_range_bps is None:
        cost_range_bps = [0, 2, 5, 7, 10, 15, 20, 30, 50]

    rows = []
    for bps in sorted(cost_range_bps):
        # Same strategy and config; only the cost model changes (A-17).
        sweep_cfg = dataclasses.replace(cfg, cost_model=FlatCost(bps=bps))
        result = Backtester(sweep_cfg).run(df, signals)
        rows.append({"cost_bps": bps, metric: result.metrics[metric]})

    sweep = pd.DataFrame(rows)

    # Linear interpolation to find breakeven
    breakeven = None
    vals = sweep[metric].values
    bps_arr = sweep["cost_bps"].values
    for i in range(len(vals) - 1):
        if vals[i] > 0 >= vals[i + 1]:
            # Linear interpolation between i and i+1
            frac = vals[i] / (vals[i] - vals[i + 1])
            breakeven = float(bps_arr[i] + frac * (bps_arr[i + 1] - bps_arr[i]))
            break

    return CostSensitivityResult(sweep=sweep, metric=metric, breakeven_bps=breakeven)


# ================================================================== #
#  Walk-forward diagnostics                                            #
# ================================================================== #

# Targets where test/train is not a retention ratio (lower is better or the
# value is <= 0 by construction): the ratio is reported as not applicable.
_NOT_RATIO_TARGETS = frozenset({"max_drawdown", "volatility"})


def is_oos_degradation(windows, target: str = "sharpe", maximize: bool = True) -> dict:
    """Compute in-sample vs out-of-sample degradation across walk-forward folds.

    Args:
        windows: List[WalkForwardWindow] from WalkForwardResult.windows.
        target:  Metric name to compare (must match the optimization target).

    Returns:
        dict with:
          - ratios:     list of test_metric / train_metric per fold; a fold
                        with train_metric <= 0 counts as 0 (automatic
                        failure). A tiny positive train metric still gives
                        a large ratio. NaN ("not applicable") when the
                        target is minimized or is not ratio-scale
                        (max_drawdown, volatility).
          - median_ratio: median of ratios (>0.8 robust, <0.5 likely overfit)
          - mean_ratio: mean of ratios
    """
    if not maximize or target in _NOT_RATIO_TARGETS:
        # A retention ratio needs a higher-is-better, positive-scale target.
        return {"ratios": [], "median_ratio": float("nan"), "mean_ratio": float("nan")}
    ratios = []
    for w in windows:
        train_val = w.best_train_metric
        test_val = w.test_metrics.get(target, 0.0)
        # C-04: an in-sample metric <= 0 cannot "degrade"; the fold fails
        # (ratio 0) instead of a sign-inverted ratio.
        ratios.append(test_val / train_val if train_val > 1e-10 else 0.0)

    if not ratios:
        return {"ratios": [], "median_ratio": float("nan"), "mean_ratio": float("nan")}

    return {
        "ratios": ratios,
        "median_ratio": float(np.median(ratios)),
        "mean_ratio": float(np.mean(ratios)),
    }


def _is_numeric_param(v) -> bool:
    """Ratio-scale numbers only; bools are nominal flags, None means "off"."""
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_))


def _hashable(v) -> bool:
    try:
        hash(v)
    except TypeError:
        return False
    return True


def param_stability(windows) -> dict:
    """Measure parameter consistency across walk-forward folds.

    Args:
        windows: List[WalkForwardWindow] from WalkForwardResult.windows.

    Returns:
        dict mapping param_name → one of
          numeric:     {kind="numeric", mean, std, cv, values}
                       cv (coefficient of variation) > 0.5 → unstable, likely overfit.
          categorical: {kind="categorical", mode, mode_share, n_distinct, values}
                       for params with a non-numeric, bool or None value in
                       any fold (CV is undefined there). mode is the most frequent value
                       (ties: first seen), mode_share its fraction of folds.
    """
    if not windows:
        return {}

    all_params = [w.best_params for w in windows]
    keys = list(all_params[0].keys())
    result = {}

    for key in keys:
        raw = [p[key] for p in all_params]
        if not all(_is_numeric_param(v) for v in raw):
            # Count by (type, value) so 1 and True stay distinct; unhashable
            # values (lists, dicts) are keyed by repr. First seen wins ties.
            counts: dict = {}
            first: dict = {}
            for v in raw:
                k = (type(v), v if _hashable(v) else repr(v))
                counts[k] = counts.get(k, 0) + 1
                first.setdefault(k, v)
            mode_key = max(counts, key=counts.get)
            result[key] = {
                "kind": "categorical",
                "mode": first[mode_key],
                "mode_share": counts[mode_key] / len(raw),
                "n_distinct": len(counts),
                "values": raw,
            }
            continue
        vals = [float(v) for v in raw]
        mu = np.mean(vals)
        sigma = np.std(vals)
        cv = sigma / abs(mu) if abs(mu) > 1e-10 else float("inf")
        result[key] = {
            "kind": "numeric",
            "mean": float(mu),
            "std": float(sigma),
            "cv": float(cv),
            "values": vals,
        }

    return result
