"""Look-ahead (causality) check for every pooled indicator and registered strategy.

A signal is causal iff its value at bar t is identical whether or not bars > t
exist. For each (component, parameter set, seed, series length) we compute the
signal once on the full series and once per cut point on df[:cut], and compare
the overlapping prefix.

Coverage:
  * seeds          : --seeds independent synthetic series (default 2)
  * cut points     : --cuts fractions of the series (default 0.35,0.6,0.85)
  * parameters     : defaults + --param-samples random draws from each indicator's
                     param_space + one "shrunk" set (integer windows scaled down) so
                     long-warm-up indicators are exercised beyond their warm-up
  * series lengths : --bars (default 1200) and a short series (--short-bars, default
                     150) to expose window sizes that depend on len(df)
  * adversarial data: flat (zero-range) runs placed before each cut, a zero-volume
                     stretch and a price gap, to trigger fallback branches
Registered strategies have no param schema; STRATEGY_PARAM_SAMPLES lists samples
for known names. A registered strategy missing there is still tested on defaults
and reported as COVERAGE-GAP so new strategies are not silently under-tested.

Limits (false negatives remain possible): look-ahead that is masked by clipping or
thresholding of the final output on this data; dependence on future data only
under conditions this synthetic data never produces. PASS is evidence, not proof.

Read-only. Run from repo root through the isolated runner:
    python .claude/skills/quant-verify/scripts/safe_pytest.py --run \
        .claude/skills/quant-verify/scripts/check_causality.py [--quick]
Exit: 0 pass; 1 look-ahead found or evaluation error; 5 API changed.
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

STRATEGY_PARAM_SAMPLES: dict[str, list[dict]] = {
    "sma_cross": [{"fast": 5, "slow": 20}, {"fast": 20, "slow": 50}],
    "rsi": [{"period": 7, "oversold": 25, "overbought": 75}, {"period": 21}],
    "donchian": [{"period": 10}, {"period": 55}],
    "zscore": [{"lookback": 10, "entry_z": 1.5, "exit_z": 0.3}, {"lookback": 50}],
}


def synthetic_ohlcv(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    v = rng.uniform(1e3, 1e4, n)
    run = max(3, min(25, n // 12))
    for frac in (0.3, 0.55, 0.8):                       # flat runs before each default cut
        s = max(1, int(n * frac))
        o[s:s + run] = h[s:s + run] = lo[s:s + run] = c[s:s + run] = c[s - 1]
    for k in range(n // 5, n, 97):                      # isolated flat bars
        o[k] = h[k] = lo[k] = c[k] = c[k - 1]
    v[int(n * 0.4):int(n * 0.45)] = 0.0                 # zero-volume stretch
    g = int(n * 0.5)
    o[g:] *= 1.03; h[g:] *= 1.03; lo[g:] *= 1.03; c[g:] *= 1.03   # price gap
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=idx)


def param_sets(space: dict, k: int, rng: random.Random) -> list[tuple[str, dict]]:
    out = [("defaults", {})]
    for i in range(k):
        out.append((f"sample{i}", {p: rng.choice(list(vals)) for p, vals in space.items()}))
    shrunk = {}
    for p, vals in space.items():
        ints = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
        if ints and min(ints) >= 4:
            shrunk[p] = max(2, int(min(ints) * 0.1))
    if shrunk:
        out.append(("shrunk", shrunk))
    return out


class Checker:
    def __init__(self, tol: float):
        self.tol, self.fails, self.errors, self.ok, self.gaps = tol, [], [], 0, []

    def compare(self, label: str, fn, df: pd.DataFrame, cuts: list[float]) -> None:
        try:
            full = np.asarray(fn(df), dtype=float)
        except Exception as exc:
            self.errors.append(f"{label}: full-series {type(exc).__name__}: {exc}")
            return
        for frac in cuts:
            cut = int(len(df) * frac)
            if cut < 5:
                continue
            try:
                part = np.asarray(fn(df.iloc[:cut]), dtype=float)
            except Exception as exc:
                self.errors.append(f"{label} cut={cut}: {type(exc).__name__}: {exc}")
                continue
            a = full[:cut]
            bad = np.where(~(np.isnan(a) & np.isnan(part)) & ~(np.abs(a - part) <= self.tol))[0]
            if len(bad):
                b0 = bad[0]
                self.fails.append(f"{label} cut={cut}/{len(df)}: {len(bad)} bars differ, "
                                  f"first at bar {b0} (full={a[b0]:.6g}, "
                                  f"truncated={part[b0]:.6g})")
                return
        self.ok += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bars", type=int, default=1200)
    ap.add_argument("--short-bars", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--cuts", default="0.35,0.6,0.85")
    ap.add_argument("--param-samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--quick", action="store_true", help="1 seed, defaults only, one cut")
    args = ap.parse_args()
    cuts = [float(x) for x in args.cuts.split(",")]
    seeds, k = args.seeds, args.param_samples
    if args.quick:
        seeds, k, cuts = 1, 0, [0.75]

    try:
        from indicators import build_pool
        from services import STRATEGIES
        from strategy.indicator_combo import IndicatorComboStrategy
    except ImportError as exc:
        print(f"API CHANGED: cannot import indicator pool / strategy registry: {exc}")
        return 5

    rng = random.Random(args.seed)
    t0 = time.time()
    chk = Checker(args.tol)
    lengths = [args.bars, args.short_bars]
    pool = build_pool()
    datasets = [(n, s, synthetic_ohlcv(n, args.seed + s)) for n in lengths for s in range(seeds)]
    print(f"Causality check: lengths={lengths}, seeds={seeds}, cuts={cuts}, "
          f"param samples={k} (+defaults, +shrunk), tol={args.tol}")

    for ind in pool:
        psets = param_sets(getattr(ind, "param_space", {}) or {}, k, rng)
        for pname, params in psets:
            for n, s, df in datasets:
                chk.compare(f"indicator:{ind.name}[{pname}={params}] n={n} seed={s}",
                            lambda d, ind=ind, p=params: ind.generate(d, **p), df, cuts)

    names = list(STRATEGIES.list_strategies()["strategies"])
    for name in names:
        cls = STRATEGIES.resolve(name)
        samples = STRATEGY_PARAM_SAMPLES.get(name)
        if samples is None:
            chk.gaps.append(f"strategy '{name}' has no param samples; tested on defaults only")
            samples = []
        for params in [{}] + samples:
            for mode in ("continuous", "binary"):
                p = {**params, "signal_mode": mode}
                for n, s, df in datasets:
                    chk.compare(f"strategy:{name}[{p}] n={n} seed={s}",
                                lambda d, cls=cls, p=p: cls(p)(d)["signal"], df, cuts)

    for i in range(0, len(pool), 3):
        combo_inds = pool[i:i + 3]
        combo = IndicatorComboStrategy.bind(combo_inds)
        for mode in ("continuous", "binary"):
            for n, s, df in datasets:
                chk.compare(f"indicator_combo[{','.join(x.name for x in combo_inds)}|{mode}] "
                            f"n={n} seed={s}",
                            lambda d, c=combo, m=mode: c({"signal_mode": m})(d)["signal"],
                            df, cuts)

    for f in chk.fails:
        print("FAIL  ", f)
    for e in chk.errors:
        print("ERROR ", e)
    for g in chk.gaps:
        print("COVERAGE-GAP", g)
    print(f"\nRESULT: {'FAIL' if chk.fails or chk.errors else 'PASS'} — "
          f"{chk.ok} causal, {len(chk.fails)} look-ahead, {len(chk.errors)} errors, "
          f"{len(chk.gaps)} coverage gaps ({time.time() - t0:.0f}s)")
    print("Note: PASS means no dependence on future bars for these data/params; it does not "
          "prove the signal is financially sensible, and masked look-ahead can still exist.")
    return 1 if chk.fails or chk.errors else 0


if __name__ == "__main__":
    sys.exit(main())
