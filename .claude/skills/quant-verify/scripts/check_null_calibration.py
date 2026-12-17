"""Null calibration of the optimizer's Deflated Sharpe Ratio, with a positive control.

Experiment: run GridOptimizer (target=sharpe, 16 SMA combos) on independent
random walks with EXACTLY zero expected per-bar return (arithmetic walk,
r ~ N(0, 1%) and close_t = close_{t-1}*(1+r_t)), so every strategy's true
Sharpe is ~0. Under this null, P(DSR > threshold) should be ≲ 1 - threshold.

Two arms are scored on the SAME optimizer outputs (identical data, trials, best
equity curve):
  * platform  — OptimizationResult.deflated_sharpe (the implementation under test)
  * reference — an independent implementation of Bailey & López de Prado (2014),
                written here without importing engine.validation, in per-period
                units: SR_pp = SR_ann/sqrt(P), sigma(SR) from skew/excess kurtosis
                with n-1, SR0 from the cross-trial variance of per-period Sharpes,
                N = number of grid trials (conservative for correlated trials).
The reference arm is a POSITIVE CONTROL: if it also fails, the test itself
(null generator, trial definition, threshold) is suspect, not the platform.

Modes:
  default  : SMOKE test, 40 runs. Detects only gross miscalibration. Not a
             statistically meaningful validation.
  --final  : 200 runs (minimum for a conclusion). Use before claiming a DSR fix works.

Exit codes: 0 pass; 1 platform DSR significantly anti-conservative;
            2 test invalid (reference control failed or too few valid runs);
            5 API changed.
Read-only (all in memory). Run from repo root through the isolated runner:
    python .claude/skills/quant-verify/scripts/safe_pytest.py --run \
        .claude/skills/quant-verify/scripts/check_null_calibration.py [--final]
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

P = 252  # periods/year used by BOTH the platform config and the reference arm
EULER_GAMMA = 0.5772156649015329
FINAL_MIN_RUNS = 200


def random_walk(n: int, seed: int, kind: str) -> pd.DataFrame:
    r = np.random.default_rng(seed).normal(0.0, 0.01, n)
    if kind == "arith":      # E[r_t] = 0 exactly
        c = 100 * np.cumprod(1 + r)
    else:                    # "lognormal": E[r_t] = exp(σ²/2) - 1 ≈ +5e-5 per bar (small drift)
        c = 100 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2010-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002,
                         "low": np.minimum(o, c) * 0.998, "close": c, "volume": 1e6}, index=idx)


def reference_dsr(sr_ann_best: float, sr_ann_trials: np.ndarray, rets: np.ndarray,
                  n_trials: int) -> float:
    """Independent DSR (Bailey & López de Prado 2014), per-period units."""
    from scipy.stats import norm
    sr = sr_ann_best / math.sqrt(P)
    sr_trials = np.asarray(sr_ann_trials, float) / math.sqrt(P)
    sr_trials = sr_trials[np.isfinite(sr_trials)]
    n = len(rets)
    if n < 3 or len(sr_trials) < 2:
        return float("nan")
    s = pd.Series(rets)
    g3, k_ex = float(s.skew()), float(s.kurt())          # skew, EXCESS kurtosis
    var_term = 1.0 - g3 * sr + (k_ex + 2.0) / 4.0 * sr ** 2  # (γ4-1)/4 with γ4 = k_ex + 3
    if not np.isfinite(var_term) or var_term <= 0:
        return float("nan")
    se = math.sqrt(var_term / (n - 1))
    v = float(np.var(sr_trials, ddof=1))
    N = max(int(n_trials), 2)
    sr0 = math.sqrt(v) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / N)
                          + EULER_GAMMA * norm.ppf(1 - 1 / (N * math.e)))
    return float(norm.cdf((sr - sr0) / se))


def summarize(name: str, d: np.ndarray, thr: float, nominal: float):
    from scipy.stats import binomtest
    valid = d[np.isfinite(d)]
    n_nan = int(len(d) - len(valid))
    hits = int((valid > thr).sum())
    nv = len(valid)
    if nv == 0:
        print(f"  {name:<10s} no valid runs (NaN={n_nan})")
        return None
    p_one = binomtest(hits, nv, nominal, alternative="greater").pvalue
    ci = binomtest(hits, nv).proportion_ci(confidence_level=0.95)
    print(f"  {name:<10s} DSR>{thr}: {hits}/{nv} valid = {hits / nv:6.1%}  "
          f"(95% CI {ci.low:.1%}–{ci.high:.1%}; one-sided p vs {nominal:.0%} = {p_one:.4f}; "
          f"NaN runs = {n_nan}; median DSR = {np.median(valid):.3f})")
    return {"hits": hits, "valid": nv, "nan": n_nan, "p": p_one}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--final", action="store_true", help=f"{FINAL_MIN_RUNS} runs, conclusive mode")
    ap.add_argument("--bars", type=int, default=1000)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--null", choices=["arith", "lognormal"], default="arith")
    args = ap.parse_args()
    runs = args.runs or (FINAL_MIN_RUNS if args.final else 40)
    final = runs >= FINAL_MIN_RUNS

    try:
        from config import BacktestConfig
        from engine.optimizer import GridOptimizer
        from strategy.sma_cross import SMACross
    except ImportError as exc:
        print(f"API CHANGED: {exc}")
        return 5

    grid = {"fast": [5, 10, 15, 20], "slow": [30, 50, 80, 120]}
    n_grid = len(grid["fast"]) * len(grid["slow"])
    cfg = BacktestConfig(compute_regimes=False, periods_per_year=P)
    plat, ref, best = [], [], []
    for k in range(runs):
        res = GridOptimizer(SMACross, grid, random_walk(args.bars, args.seed + k, args.null),
                            cfg=cfg).run(target="sharpe")
        for attr in ("deflated_sharpe", "best_metric", "all_runs", "best_result"):
            if not hasattr(res, attr):
                print(f"API CHANGED: OptimizationResult.{attr} missing")
                return 5
        rets = res.best_result.equity_curve.pct_change().fillna(0.0).to_numpy()
        plat.append(float(res.deflated_sharpe))
        ref.append(reference_dsr(float(res.best_metric), res.all_runs["sharpe"].to_numpy(),
                                 rets, n_grid))
        best.append(float(res.best_metric))

    nominal = 1 - args.threshold
    mode = "FINAL" if final else "SMOKE"
    print(f"[{mode}] DSR null calibration: {runs} runs × {n_grid} grid trials, {args.bars} bars, "
          f"null={args.null} (zero-mean arithmetic walk)" if args.null == "arith" else
          f"[{mode}] DSR null calibration: {runs} runs × {n_grid} grid trials, {args.bars} bars, "
          f"null=lognormal (small positive drift ≈ +5e-5/bar)")
    print(f"  seeds {args.seed}..{args.seed + runs - 1}; best annualized Sharpe on noise: "
          f"median {np.median(best):.2f}, max {np.max(best):.2f}")
    sp = summarize("platform", np.array(plat), args.threshold, nominal)
    sr = summarize("reference", np.array(ref), args.threshold, nominal)

    min_valid = 0.9 * runs
    if sr is None or sr["valid"] < min_valid or (sp is not None and sp["valid"] < min_valid):
        print("RESULT: TEST INVALID — too many NaN outcomes to interpret.")
        return 2
    if sr["p"] < 0.05:
        print("RESULT: TEST INVALID — the independent reference DSR is also anti-conservative "
              "on this null; the test setup, not the platform, must be examined first.")
        return 2
    if not final:
        print("NOTE: SMOKE mode detects only gross miscalibration; it is not a statistically "
              f"meaningful validation. Use --final ({FINAL_MIN_RUNS} runs) before any conclusion.")
    if sp["p"] < 0.05:
        print(f"RESULT: FAIL ({mode}) — platform DSR false-positive rate is significantly above "
              f"{nominal:.0%} while the reference control passes on the same data.")
        return 1
    print(f"RESULT: PASS ({mode}) — platform DSR not significantly above nominal; reference "
          "control passes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
