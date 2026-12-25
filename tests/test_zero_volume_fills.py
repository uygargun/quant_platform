"""B-05: no fills on zero-volume bars (user decision 2026-12-20).

Rules under test:
  * A bar with zero volume produces no fill: rebalances, volume_limit partial
    fills, SL/TP exits (intrabar and gap-at-open) and the close_on_end
    liquidation. Applies only when the volume series is usable (some positive
    volume, no NaN/inf/negative); all-zero series (HistData FX) are unchanged.
  * Deferral: there is no order book. A blocked rebalance is superseded: the
    next tradable open fills toward the target of the LATEST signal. A
    triggered SL/TP becomes a pending exit that fills at the next tradable
    open, whatever the signal does meanwhile.
  * Cost and volume_limit use the last positive volume at or before the
    reference bar (the signal bar for a fill at the next open). With no
    positive volume yet, the fill is deferred.
  * close_on_end on a zero-volume last bar leaves the position open, marked
    at the last close and reported in open_positions.
  * Fill-bar volume is a feasibility check only; equity up to bar k never
    depends on volume after bar k.

Hand derivations use closes = opens (flat bars), capital 10,000, ZeroCost
unless stated, weight 1 => shares = equity / open.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import logging

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Backtester
from engine.costs import SqrtImpactCost, ZeroCost


def _case(closes, volumes, signals, highs=None, lows=None, opens=None):
    c = np.asarray(closes, float)
    idx = pd.date_range("2024-01-01", periods=len(c), freq="h", tz="UTC")
    df = pd.DataFrame({
        "open": c if opens is None else np.asarray(opens, float),
        "high": c if highs is None else np.asarray(highs, float),
        "low": c if lows is None else np.asarray(lows, float),
        "close": c,
        "volume": np.asarray(volumes, float),
    }, index=idx)
    return df, pd.DataFrame({"signal": np.asarray(signals, float)}, index=idx)


def _run(df, sig, path, monkeypatch, **cfg):
    cfg.setdefault("cost_model", ZeroCost())
    if path == "python":
        monkeypatch.setattr(Backtester, "_can_use_numba", lambda self: False)
    return Backtester(BacktestConfig(**cfg)).run(df, sig)


PATHS = pytest.mark.parametrize("path", ["numba", "python"])


# ── rebalances ───────────────────────────────────────────────────────

@PATHS
def test_no_fill_on_zero_volume_bar(path, monkeypatch):
    """Signal 1 at bar 0; bar 1 (open 101) has volume 0, so nothing fills
    there. Bar 2 opens at 102: shares = 10000/102. Equity = 10000, 10000,
    10000, 10000/102*103 = 10098.0392..."""
    df, sig = _case([100, 101, 102, 103], [1e6, 0, 1e6, 1e6], [1, 1, 1, 1])
    r = _run(df, sig, path, monkeypatch)
    np.testing.assert_allclose(r.equity_curve.values,
                               [10_000, 10_000, 10_000, 10_000 / 102 * 103], rtol=1e-12)


@PATHS
def test_deferred_rebalance_uses_latest_target(path, monkeypatch):
    """Signal 1 at bar 0 (blocked: bar 1 volume 0), signal 0.5 at bar 1.
    The fill at open 2 = 102 targets the LATEST weight 0.5:
    shares = 0.5 * 10000 / 102; equity[3] = 10000 + shares * (103 - 102)."""
    df, sig = _case([100, 101, 102, 103], [1e6, 0, 1e6, 1e6], [1, 0.5, 0.5, 0.5])
    r = _run(df, sig, path, monkeypatch)
    assert r.equity_curve.iloc[3] == pytest.approx(10_000 + 0.5 * 10_000 / 102, rel=1e-12)


@PATHS
def test_no_positive_volume_yet_defers(path, monkeypatch):
    """Reference bar 0 has volume 0 and nothing earlier is positive, so the
    fill at open 1 is deferred to open 2 = 102. SqrtImpactCost then uses
    bar 1's volume: cost = 0.1*sqrt(10000/(102*1e6))*10000 = 9.9015...;
    equity[2] = 10000 - cost (closes = opens)."""
    df, sig = _case([100, 101, 102, 103], [0, 1e6, 1e6, 1e6], [1, 1, 1, 1])
    r = _run(df, sig, path, monkeypatch, cost_model=SqrtImpactCost(sigma=0.1))
    cost = 0.1 * np.sqrt(10_000 / (102 * 1e6)) * 10_000
    assert r.equity_curve.iloc[1] == pytest.approx(10_000, rel=1e-12)
    assert r.equity_curve.iloc[2] == pytest.approx(10_000 - cost, rel=1e-12)


@PATHS
def test_cost_uses_last_positive_volume(path, monkeypatch):
    """Signal turns 1 at bar 2 (volume 0); the fill bar 3 (open 103) trades.
    Reference volume = last positive at or before bar 2 = bar 1 = 1e6, not 0:
    cost = 0.1*sqrt(10000/(103*1e6))*10000 = 9.8533... (was 0)."""
    df, sig = _case([100, 101, 102, 103, 104], [2e6, 1e6, 0, 1e6, 1e6], [0, 0, 1, 1, 1])
    r = _run(df, sig, path, monkeypatch, cost_model=SqrtImpactCost(sigma=0.1))
    cost = 0.1 * np.sqrt(10_000 / (103 * 1e6)) * 10_000
    assert r.equity_curve.iloc[3] == pytest.approx(10_000 - cost, rel=1e-12)


@PATHS
def test_volume_limit_uses_last_positive_volume(path, monkeypatch):
    """Same bars, volume_limit = 1e-5: max fill = 1e6 * 1e-5 = 10 shares at
    open 103 (partial; target is 97.09 shares). Equity[4] = 10000 +
    10 * (104 - 103) = 10010. Before: limit 0 * 1e-5 = 0 shares."""
    df, sig = _case([100, 101, 102, 103, 104], [2e6, 1e6, 0, 1e6, 1e6], [0, 0, 1, 1, 1])
    r = _run(df, sig, path, monkeypatch, volume_limit=1e-5)
    assert r.equity_curve.iloc[4] == pytest.approx(10_010.0, rel=1e-12)


@PATHS
def test_volume_limit_partial_fill_blocked_on_zero_volume_bar(path, monkeypatch):
    """volume_limit = 1e-5 (10 shares per fill). Fill bars 1 and 3 trade,
    bar 2 has volume 0: holdings 10 after open 1, still 10 after open 2
    (no fill), 20 after open 3. Equity[3] = 10000 + 10*(103-101) +
    10*(103-103) = 10020."""
    df, sig = _case([100, 101, 102, 103], [1e6, 1e6, 0, 1e6], [1, 1, 1, 1])
    r = _run(df, sig, path, monkeypatch, volume_limit=1e-5)
    np.testing.assert_allclose(r.equity_curve.values,
                               [10_000, 10_000, 10_010, 10_020], rtol=1e-12)


@PATHS
def test_all_zero_volume_series_is_unchanged(path, monkeypatch):
    """Rule off: all-zero volume carries no information (HistData FX), so
    fills happen exactly as with positive volume."""
    a, sig = _case([100, 101, 102, 103], [0, 0, 0, 0], [1, 1, 0.5, 0])
    b, _ = _case([100, 101, 102, 103], [1e6] * 4, [1, 1, 0.5, 0])
    np.testing.assert_array_equal(_run(a, sig, path, monkeypatch).equity_curve.values,
                                  _run(b, sig, path, monkeypatch).equity_curve.values)


def test_numba_python_parity_with_zero_volume_bars(monkeypatch):
    rng = np.random.default_rng(5)
    n = 400
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    v = np.where(rng.random(n) < 0.25, 0.0, rng.uniform(1e3, 1e5, n))
    df, sig = _case(c, v, np.round(np.clip(rng.normal(0, 0.6, n), -1, 1), 1),
                    opens=np.r_[c[0], c[:-1]], highs=c * 1.01, lows=c * 0.99)
    for cm, vl in ((ZeroCost(), None), (SqrtImpactCost(sigma=0.1), None), (ZeroCost(), 0.05)):
        nb = Backtester(BacktestConfig(cost_model=cm, volume_limit=vl)).run(df, sig)
        with monkeypatch.context() as mp:
            mp.setattr(Backtester, "_can_use_numba", lambda self: False)
            py = Backtester(BacktestConfig(cost_model=cm, volume_limit=vl)).run(df, sig)
        np.testing.assert_allclose(nb.equity_curve.values, py.equity_curve.values,
                                   rtol=0, atol=1e-8)
        assert nb.traded_notional == pytest.approx(py.traded_notional, rel=1e-12)


@PATHS
def test_no_look_ahead_from_future_volume(path, monkeypatch):
    """Equity up to bar k depends only on volume up to bar k: changing every
    later volume (including to zero) leaves equity[:k+1] unchanged."""
    rng = np.random.default_rng(11)
    n, k = 200, 120
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    v = rng.uniform(1e3, 1e5, n)
    v2 = v.copy()
    v2[k + 1:] = np.where(rng.random(n - k - 1) < 0.5, 0.0, v2[k + 1:] * 3)
    s = np.round(np.clip(rng.normal(0, 0.6, n), -1, 1), 1)
    a, sig = _case(c, v, s, opens=np.r_[c[0], c[:-1]])
    b, _ = _case(c, v2, s, opens=np.r_[c[0], c[:-1]])
    kw = dict(cost_model=SqrtImpactCost(sigma=0.1), volume_limit=0.05)
    ea = _run(a, sig, path, monkeypatch, **kw).equity_curve.values
    eb = _run(b, sig, path, monkeypatch, **kw).equity_curve.values
    np.testing.assert_array_equal(ea[:k + 1], eb[:k + 1])


# ── stop-loss / take-profit (Python path only: Numba never runs SL/TP) ──

def _long_then(lows, highs, volumes, opens=None, signals=None):
    closes = [100.0] * len(lows)
    return _case(closes, volumes, signals or [1.0] * len(lows),
                 highs=highs, lows=lows, opens=opens)


def test_stop_loss_on_zero_volume_bar_exits_at_next_tradable_open():
    """Long from open 1 = 100, SL 5% => level 95. Bar 2 trades down to 90
    but has volume 0: no fill there. The pending exit fills at open 3 = 100
    (not 95). The signal stays 1, but B-01 blocks re-entry."""
    df, sig = _long_then(lows=[100, 100, 90, 100, 100], highs=[100] * 5,
                         volumes=[1e6, 1e6, 0, 1e6, 1e6])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05)).run(df, sig)
    assert len(r.trades) == 1
    t = r.trades.iloc[0]
    assert t["exit_time"] == df.index[3] and t["exit_price"] == 100.0


def test_take_profit_on_zero_volume_bar_exits_at_next_tradable_open():
    """TP 5% => level 105. Bar 2 high 110 with volume 0: pending exit,
    filled at open 3 = 100."""
    df, sig = _long_then(lows=[100] * 5, highs=[100, 100, 110, 100, 100],
                         volumes=[1e6, 1e6, 0, 1e6, 1e6])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), take_profit_pct=0.05)).run(df, sig)
    assert len(r.trades) == 1
    t = r.trades.iloc[0]
    assert t["exit_time"] == df.index[3] and t["exit_price"] == 100.0


def test_gap_exit_at_zero_volume_open_waits_for_next_tradable_open():
    """SL 5% (level 95). Bar 2 opens at 90 (gap) with volume 0: no gap fill.
    Bar 3 is tradable and opens at 92: the exit fills there at 92."""
    opens = [100, 100, 90, 92, 92]
    df, sig = _case([100, 100, 90, 92, 92], [1e6, 1e6, 0, 1e6, 1e6], [1] * 5,
                    highs=[100, 100, 90, 92, 92], lows=[100, 100, 90, 92, 92], opens=opens)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05)).run(df, sig)
    assert len(r.trades) == 1
    t = r.trades.iloc[0]
    assert t["exit_time"] == df.index[3] and t["exit_price"] == 92.0


def test_pending_exit_survives_zero_bars_and_signal_change():
    """Stop triggered on bar 2 (volume 0), bar 3 also volume 0, signal flips
    to -1 from bar 3. At open 4 = 100 the pending exit fills first; the flip
    then resets the B-01 block and the short opens at the same open:
    trades = [long exit at open 4], position = short."""
    df, sig = _long_then(lows=[100, 100, 90, 90, 100, 100], highs=[100] * 6,
                         volumes=[1e6, 1e6, 0, 0, 1e6, 1e6],
                         signals=[1, 1, 1, -1, -1, -1])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05)).run(df, sig)
    longs = r.trades[r.trades["side"] == "long"]
    assert len(longs) == 1
    assert longs.iloc[0]["exit_time"] == df.index[4]
    assert longs.iloc[0]["exit_price"] == 100.0
    assert len(r.open_positions) == 1 and r.open_positions.iloc[0]["side"] == "short"


# ── end of data ──────────────────────────────────────────────────────

def test_close_on_end_zero_volume_last_bar_leaves_position_open(caplog):
    """Long 10000/101 shares from open 1; last bar volume 0, so no
    liquidation: no trade row, the position is reported open and equity[-1]
    = shares * 103 (marked, not liquidated)."""
    df, sig = _case([100, 101, 102, 103], [1e6, 1e6, 1e6, 0], [1, 1, 1, 1])
    with caplog.at_level(logging.WARNING):
        # Band explicit: the 1% drift at open 2 stays inside it, so no rebalance.
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), close_on_end=True,
                                      rebalance_band=0.05)).run(df, sig)
    assert len(r.trades) == 0
    assert len(r.open_positions) == 1
    assert r.equity_curve.iloc[-1] == pytest.approx(10_000 / 101 * 103, rel=1e-12)
    assert any("zero volume" in rec.getMessage() for rec in caplog.records)


# ── multi-asset ──────────────────────────────────────────────────────

def test_run_multi_zero_volume_asset_is_deferred_others_fill():
    """Weights 0.5 each. Asset b's bar 1 has volume 0: a fills at open 1 =
    100 (50 shares), b fills at open 2 = 100 (target 0.5 of equity 10000 =
    50 shares). Prices are flat, so equity stays 10000; b's entry time is
    bar 2."""
    a, sig = _case([100] * 4, [1e6] * 4, [0.5] * 4)
    b, _ = _case([100] * 4, [1e6, 0, 1e6, 1e6], [0.5] * 4)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), close_on_end=True)).run_multi(
        {"a": a, "b": b}, {"a": sig, "b": sig})
    entries = r.trades.groupby("asset")["entry_time"].min()
    assert entries["a"] == a.index[1] and entries["b"] == a.index[2]


def test_run_multi_close_on_end_zero_volume_asset_stays_open():
    """b's last bar has volume 0: a is liquidated, b stays open; equity[-1]
    = cash + b's holdings * last close (not cash alone)."""
    a, sig = _case([100, 100, 100, 110], [1e6] * 4, [0.5] * 4)
    b, _ = _case([100, 100, 100, 120], [1e6, 1e6, 1e6, 0], [0.5] * 4)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), close_on_end=True)).run_multi(
        {"a": a, "b": b}, {"a": sig, "b": sig})
    assert set(r.open_positions["asset"]) == {"b"}
    # 50 shares each from open 1 = 100: a +500 realized, b +1000 marked.
    assert r.equity_curve.iloc[-1] == pytest.approx(11_500.0, rel=1e-12)


# ── review conditions (B-05) ─────────────────────────────────────────

def test_intrabar_exit_cost_uses_last_positive_volume():
    """Entry at open 1 = 100 (ref bar 0, volume 1e6): 100 shares, cost
    0.1*sqrt(10000/(100*1e6))*10000 = 10. SL 5% hit on bar 3 (tradable): exit
    at 95; its reference bar 2 has volume 0, so the last positive volume
    (bar 1, 5e5) is used: 0.1*sqrt(9500/(95*5e5))*9500 = 13.4350...
    Old code used volume 0 and charged 0 for the exit."""
    df, sig = _long_then(lows=[100, 100, 100, 90, 100], highs=[100] * 5,
                         volumes=[1e6, 5e5, 0, 1e6, 1e6])
    r = Backtester(BacktestConfig(cost_model=SqrtImpactCost(sigma=0.1),
                                  stop_loss_pct=0.05)).run(df, sig)
    assert len(r.trades) == 1 and r.trades.iloc[0]["exit_price"] == 95.0
    exit_cost = 0.1 * np.sqrt(9500 / (95 * 5e5)) * 9500
    assert r.trades.iloc[0]["cost"] == pytest.approx(10.0 + exit_cost, rel=1e-9)


@pytest.mark.parametrize("cfg", [{"position_mode": "one_position_only"},
                                 {"rebalance_band": 0.9}],
                         ids=["one_position_only", "wide_band"])
def test_pending_exit_fires_with_other_lifecycle_rules(cfg):
    from config import PositionMode
    if "position_mode" in cfg:
        cfg = {"position_mode": PositionMode.ONE_POSITION_ONLY}
    df, sig = _long_then(lows=[100, 100, 90, 100, 100], highs=[100] * 5,
                         volumes=[1e6, 1e6, 0, 1e6, 1e6])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05,
                                  **cfg)).run(df, sig)
    assert len(r.trades) == 1
    assert r.trades.iloc[0]["exit_time"] == df.index[3]
    assert len(r.open_positions) == 0


def test_pending_exit_fires_exactly_once_when_signal_goes_flat():
    """Signal goes to 0 while the exit is pending: at open 3 the pending exit
    flattens the position and the rebalance to 0 has nothing left to do."""
    df, sig = _long_then(lows=[100, 100, 90, 100, 100], highs=[100] * 5,
                         volumes=[1e6, 1e6, 0, 1e6, 1e6], signals=[1, 1, 0, 0, 0])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05)).run(df, sig)
    assert len(r.trades) == 1 and r.trades.iloc[0]["exit_time"] == df.index[3]


def test_reentry_block_starts_when_the_pending_exit_fills():
    """B-01 applies after the fill: the signal goes 1 -> 0 -> 1 while the
    exit is pending (bars 2-3 have volume 0). The block is set when the exit
    fills at open 4, the signal is then 1 again, so re-entry stays blocked
    until the signal resets at bar 5. Result: one trade, flat at the end."""
    df, sig = _long_then(lows=[100, 100, 90, 100, 100, 100, 100], highs=[100] * 7,
                         volumes=[1e6, 1e6, 0, 0, 1e6, 1e6, 1e6],
                         signals=[1, 1, 0, 1, 1, 0, 1])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05)).run(df, sig)
    assert len(r.trades) == 1 and r.trades.iloc[0]["exit_time"] == df.index[4]
    assert len(r.open_positions) == 0


@pytest.mark.parametrize("close_on_end", [False, True])
def test_pending_exit_still_open_at_the_end(close_on_end, caplog):
    """Stop triggered on bar 2, no volume afterwards: the exit never fills,
    the long stays open (also under close_on_end) and a warning is logged."""
    df, sig = _long_then(lows=[100, 100, 90, 100, 100], highs=[100] * 5,
                         volumes=[1e6, 1e6, 0, 0, 0])
    with caplog.at_level(logging.WARNING):
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05,
                                      close_on_end=close_on_end)).run(df, sig)
    assert len(r.trades) == 0
    assert len(r.open_positions) == 1 and r.open_positions.iloc[0]["side"] == "long"
    assert any("pending" in rec.getMessage() for rec in caplog.records)


def test_run_multi_pending_and_gap_exits():
    """Asset a: SL hit intrabar on zero-volume bar 2 -> exit at open 3 = 100.
    Asset b: gap through its SL at zero-volume open 2 (90) -> exit at the
    next tradable open 3 = 92. Both once, at bar 3."""
    a, sig = _long_then(lows=[100, 100, 90, 100, 100], highs=[100] * 5,
                        volumes=[1e6, 1e6, 0, 1e6, 1e6], signals=[0.5] * 5)
    b, _ = _case([100, 100, 90, 92, 92], [1e6, 1e6, 0, 1e6, 1e6], [0.5] * 5,
                 opens=[100, 100, 90, 92, 92])
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05)).run_multi(
        {"a": a, "b": b}, {"a": sig, "b": sig})
    ex = r.trades.set_index("asset")
    assert len(r.trades) == 2
    assert ex.loc["a", "exit_time"] == a.index[3] and ex.loc["a", "exit_price"] == 100.0
    assert ex.loc["b", "exit_time"] == a.index[3] and ex.loc["b", "exit_price"] == 92.0


@pytest.mark.parametrize("mode", ["python_sltp", "multi"])
def test_no_look_ahead_with_stops_and_multi(mode):
    rng = np.random.default_rng(13)
    n, k = 200, 120
    c = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
    v = np.where(rng.random(n) < 0.3, 0.0, rng.uniform(1e3, 1e5, n))
    v2 = v.copy()
    v2[k + 1:] = np.where(rng.random(n - k - 1) < 0.5, 0.0, rng.uniform(1e3, 1e5, n - k - 1))
    s = np.round(np.clip(rng.normal(0, 0.6, n), -1, 1), 1)
    kw = dict(opens=np.r_[c[0], c[:-1]], highs=c * 1.02, lows=c * 0.98)
    a, sig = _case(c, v, s, **kw)
    b, _ = _case(c, v2, s, **kw)
    cfg = BacktestConfig(cost_model=SqrtImpactCost(sigma=0.1), stop_loss_pct=0.02,
                         take_profit_pct=0.03, volume_limit=0.05)
    if mode == "multi":
        other, _ = _case(c[::-1].copy(), v, s, highs=c[::-1] * 1.02, lows=c[::-1] * 0.98)
        ea = Backtester(cfg).run_multi({"a": a, "o": other}, {"a": sig, "o": sig})
        eb = Backtester(cfg).run_multi({"a": b, "o": other}, {"a": sig, "o": sig})
    else:
        ea, eb = Backtester(cfg).run(a, sig), Backtester(cfg).run(b, sig)
    np.testing.assert_array_equal(ea.equity_curve.values[:k + 1], eb.equity_curve.values[:k + 1])
