"""Engine invariant checks with independently derived expectations.

Result classes:
  FAIL     : a DEFINITIONAL invariant is violated (an identity, physical price bound,
             or two engine paths disagreeing). Independent of any design choice.
  CONTRACT : the code violates an ASSUMED contract (documented intent that the code
             or its own docstrings may contradict). Printed with the assumption and
             its source. Resolve the spec with the user before "fixing".
  WARN     : methodology flag for a human look.
Checks that test the same invariant share an invariant id; the summary counts
DISTINCT violated invariants, so one root cause is not double-counted.

Invariants:
  I1 accounting identity      final_equity - capital == realized + unrealized PnL
  I2 engine-path parity       Numba and Python paths give equal equity and open positions
  I3 fill inside bar range    every fill price within that bar's [low, high]
                              (3a: minimal gap-through reproduction, hand-derived;
                               3b: aggregate scan over random data with SL/TP, by type)
  C1 risk caps (CONTRACT)     |w| <= max_position_weight, gross <= max_leverage after all scaling
  W1 constant signal          round trips for one constant target weight

Read-only. Run from repo root through the isolated runner:
    python .claude/skills/quant-verify/scripts/safe_pytest.py --run \
        .claude/skills/quant-verify/scripts/check_engine_invariants.py
Exit: 0 all definitional invariants hold and no contract violations;
      1 at least one FAIL; 2 only CONTRACT violations; 5 API changed.
"""
from __future__ import annotations

import logging
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

RESULTS: list[tuple[str, str, str, str]] = []  # (status, invariant, name, detail)


def record(status: str, inv: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, inv, name, detail))
    print(f"{status:<8s} [{inv}] {name}" + (f" — {detail}" if detail else ""))


def frame(o, h, lo, c, vol=1e6, freq="D"):
    idx = pd.date_range("2024-01-01", periods=len(o), freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": vol},
                        index=idx, dtype=float)


def sig(df, values):
    return pd.DataFrame({"signal": np.asarray(values, dtype=float)}, index=df.index)


def random_market(n=500, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.004, n))  # overnight gaps
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n)))
    return frame(o, h, lo, c), rng


def python_path(bt):
    if not hasattr(bt, "_can_use_numba"):
        raise AttributeError("Backtester._can_use_numba no longer exists — update this script")
    bt._can_use_numba = lambda: False
    return bt


def main() -> int:
    try:
        from config import BacktestConfig
        from engine.backtest import Backtester
        from engine.costs import ZeroCost
        from engine.risk import RiskManager
    except ImportError as exc:
        print(f"API CHANGED: {exc}")
        return 5

    df, rng = random_market()
    signals = sig(df, np.clip(rng.normal(0, 0.7, len(df)), -1, 1))
    base = BacktestConfig(compute_regimes=False)

    # I1 accounting identity (python path reports open positions)
    r = python_path(Backtester(base)).run(df, signals)
    realized = float(r.trades["pnl"].sum()) if len(r.trades) else 0.0
    op = r.open_positions
    unreal = float(op["unrealized_pnl"].sum()) if op is not None and len(op) else 0.0
    gap = abs((r.equity_curve.iloc[-1] - base.initial_capital) - (realized + unreal))
    record("PASS" if gap < 1e-6 else "FAIL", "I1", "accounting identity", f"|Δ| = {gap:.2e}")

    # I2 engine-path parity
    bt_fast = Backtester(base)
    if getattr(bt_fast, "_can_use_numba", lambda: False)():
        rf = bt_fast.run(df, signals)
        d = float(np.max(np.abs(rf.equity_curve.values - r.equity_curve.values)))
        record("PASS" if d < 1e-6 else "FAIL", "I2", "numba vs python equity",
               f"max |Δ| = {d:.2e}")
        n_f = 0 if rf.open_positions is None else len(rf.open_positions)
        n_p = 0 if op is None else len(op)
        record("PASS" if n_f == n_p else "FAIL", "I2", "numba vs python open_positions",
               f"numba rows={n_f}, python rows={n_p}")
    else:
        record("WARN", "I2", "engine-path parity", "numba path not used; parity not tested")

    # I3a minimal gap-through reproduction. Hand derivation: long 100 sh @100, stop 5% -> 95;
    # next bar O=80 H=81 L=78. 95 never traded; any valid fill lies in [78, 81]
    # (gap convention: fill at the open, 80 -> PnL -2000).
    g = frame([100, 100, 80, 80, 80], [101, 101, 81, 81, 81],
              [99, 99, 78, 78, 78], [100, 100, 80, 80, 80])
    cfg = BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05, compute_regimes=False,
                         position_mode="one_position_only")
    rg = Backtester(cfg).run(g, sig(g, [1, 1, 0, 0, 0]))
    if len(rg.trades):
        px = float(rg.trades.iloc[0]["exit_price"])
        record("PASS" if 78 <= px <= 81 else "FAIL", "I3", "gap-through stop (minimal repro)",
               f"exit={px} (bar range [78, 81]; gap convention expects 80)")
    else:
        record("FAIL", "I3", "gap-through stop (minimal repro)", "no trade recorded")

    # I3b aggregate scan, classified by exit type (same invariant as I3a)
    sl, tp = 0.01, 0.015
    rs = Backtester(BacktestConfig(stop_loss_pct=sl, take_profit_pct=tp,
                                   compute_regimes=False)).run(df, signals)
    kinds: dict[str, int] = {}
    for _, t in rs.trades.iterrows():
        bar = df.loc[t["exit_time"]]
        if bar["low"] - 1e-9 <= t["exit_price"] <= bar["high"] + 1e-9:
            continue
        long_ = t["side"] == "long"
        lvl = {"stop-loss gap": t["avg_entry"] * ((1 - sl) if long_ else (1 + sl)),
               "take-profit gap": t["avg_entry"] * ((1 + tp) if long_ else (1 - tp))}
        k = next((name for name, v in lvl.items() if abs(t["exit_price"] - v) < 1e-9), "other")
        kinds[f"{t['side']} {k}"] = kinds.get(f"{t['side']} {k}", 0) + 1
    n_bad = sum(kinds.values())
    record("PASS" if n_bad == 0 else "FAIL", "I3", "aggregate: exits inside bar range",
           f"{n_bad}/{len(rs.trades)} outside; by type: {kinds or '-'} "
           "(same invariant as the minimal repro; not a separate defect)")

    # C1 risk caps — CONTRACT
    assumption = ("ASSUMPTION: max_position_weight / max_leverage are hard caps on the FINAL "
                  "weight (README 'Position Constraints'; RiskManager docstring 'Max absolute "
                  "weight per asset'). CONFLICT: RiskManager.adjust docstring orders Kelly "
                  "LAST ('vol target → position clamp → drawdown control → Kelly'), so >cap may "
                  "be intended. Resolve the spec before fixing.")
    eq = 10000 * np.cumprod(np.r_[1, 1.002 + rng.normal(0, 0.0005, 60)])
    rm = RiskManager(max_position_weight=1.0, max_leverage=1.0,
                     kelly_fraction=1.0, kelly_lookback=20)
    w1 = abs(rm.adjust(60, 1.0, eq[-1], eq.max(), equity_curve=eq))
    record("PASS" if w1 <= 1.0 + 1e-12 else "CONTRACT", "C1",
           "single-asset |w| <= max_position_weight", f"|w| = {w1:.3f}")
    try:
        wm = rm.adjust_multi(60, {"A": 1.0, "B": 1.0}, eq[-1], eq.max(), equity_curve=eq)
        gross = sum(abs(v) for v in wm.values())
        record("PASS" if gross <= 1.0 + 1e-12 else "CONTRACT", "C1",
               "multi-asset gross <= max_leverage", f"gross = {gross:.3f}")
    except Exception as exc:
        record("FAIL", "C1", "adjust_multi raised", f"{type(exc).__name__}: {exc}")
    if any(s == "CONTRACT" for s, i, *_ in RESULTS if i == "C1"):
        print("         " + assumption)

    # W1 constant signal -> expect 1 round trip (methodology flag)
    rc = Backtester(BacktestConfig(compute_regimes=False, close_on_end=True)).run(
        df, sig(df, np.full(len(df), 0.5)))
    n = int(rc.metrics.get("total_trades", len(rc.trades)))
    record("PASS" if n <= 1 else "WARN", "W1", "constant signal round trips",
           f"{n} trade rows for one constant 0.5 position (rebalancing slices counted as trades)")

    fail_inv = sorted({i for s, i, *_ in RESULTS if s == "FAIL"})
    contract_inv = sorted({i for s, i, *_ in RESULTS if s == "CONTRACT"})
    warn_inv = sorted({i for s, i, *_ in RESULTS if s == "WARN"})
    print(f"\nRESULT: {len(fail_inv)} definitional invariant(s) violated {fail_inv or ''}; "
          f"{len(contract_inv)} contract assumption(s) violated {contract_inv or ''}; "
          f"{len(warn_inv)} warning(s) {warn_inv or ''}  "
          f"[{len(RESULTS)} checks run]")
    if fail_inv:
        return 1
    return 2 if contract_inv else 0


if __name__ == "__main__":
    sys.exit(main())
