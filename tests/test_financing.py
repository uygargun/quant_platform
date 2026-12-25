"""B-04 (user decisions 2026-12-19): financing and an optional leverage limit.

Annual rates on BacktestConfig (default 0 = no financing):
  debit_rate        on negative cash
  credit_rate       on positive cash
  short_borrow_rate on short notional (|holdings| * previous close)
Bars are left-labelled (timestamp = open), so the balance held from open i to
open i+1 is charged for dt = t_{i+1} - t_i (years of 365.25 days), booked
before the fill at open i+1; short notional is marked at close i. The last
bar's open-to-close stub is not charged. Short proceeds earn credit_rate
(full rebate). Financing is kept out of trade P&L and reported as
Result.financing_paid (positive = cost).
max_gross_leverage (default None): targets are scaled so that
sum |w| <= max_gross_leverage.
"""
import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Backtester
from engine.costs import ZeroCost

DT = 1 / 365.25
N = 366  # 2023-01-01 .. 2024-01-01 daily: 365 open-to-open intervals


def _flat(n=N, price=100.0):
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    p = np.full(n, price)
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1e9}, index=idx)


def _run(w, path, df=None, **cfg):
    df = _flat() if df is None else df
    sig = pd.DataFrame({"signal": w}, index=df.index)
    kw = {"cost_model": ZeroCost(), **cfg}
    if path == "python":
        kw["stop_loss_pct"] = 0.99          # forces the Python path, never triggers
    bt = Backtester(BacktestConfig(**kw))
    if path == "numba":
        assert bt._can_use_numba()
    return bt.run_multi({"A": df}, {"A": sig}) if path == "multi" else bt.run(df, sig)


PATHS = ["numba", "python", "multi"]


@pytest.mark.parametrize("path", PATHS)
def test_debit_interest_on_borrowed_cash(path):
    """Weight 2 at a flat 100: buy 200 sh at open[1]; cash -10000 is held from
    open 1 to open 365, 364 intervals at 5%: cash_end = -10000 * (1 + 0.05*DT)^364,
    equity = 20000 + cash_end,
    financing_paid = -10000 - cash_end. A very wide rebalance band holds the 200
    shares (with the default 5pp band, interest erodes equity, the weight drifts
    past 2.05 and the position is trimmed, which reduces the debit)."""
    r = _run(2.0, path, debit_rate=0.05, rebalance_band=10.0)
    cash_end = -10000 * (1 + 0.05 * DT) ** 364
    assert r.equity_curve.iloc[-1] == pytest.approx(20000 + cash_end, rel=1e-12)
    assert r.financing_paid == pytest.approx(-10000 - cash_end, rel=1e-12)


@pytest.mark.parametrize("path", PATHS)
def test_short_borrow_fee(path):
    """Weight -1 at a flat 100: short 100 sh (notional 10000) held from open 1 to
    open 365, 364 intervals at 2%: fee = 10000 * 0.02 * DT * 364 = 199.316."""
    r = _run(-1.0, path, short_borrow_rate=0.02)
    fee = 10000 * 0.02 * DT * 364
    assert r.equity_curve.iloc[-1] == pytest.approx(10000 - fee, rel=1e-12)
    assert r.financing_paid == pytest.approx(fee, rel=1e-12)


@pytest.mark.parametrize("path", PATHS)
def test_credit_interest_on_idle_cash(path):
    """Flat signal, 3%: cash held from bar 0 on, 365 intervals:
    equity_end = 10000 * (1 + 0.03*DT)^365; financing_paid < 0."""
    r = _run(0.0, path, credit_rate=0.03)
    assert r.equity_curve.iloc[-1] == pytest.approx(10000 * (1 + 0.03 * DT) ** 365, rel=1e-12)
    assert r.financing_paid == pytest.approx(-(10000 * (1 + 0.03 * DT) ** 365 - 10000), rel=1e-12)


def test_zero_rates_change_nothing():
    """Defaults: identical to a run without the fields (financing_paid 0)."""
    r = _run(2.0, "numba")
    assert r.financing_paid == 0.0
    assert r.equity_curve.iloc[-1] == pytest.approx(10000.0)


@pytest.mark.parametrize("seed", range(3))
def test_paths_agree_with_all_rates(seed):
    """Numba, Python and one-asset multi agree on random data with all three
    rates, and the identity equity_end - capital = realized + unrealized -
    financing_paid holds."""
    rng = np.random.default_rng(seed)
    n = 200
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    o = np.roll(c, 1) * (1 + rng.normal(0, 0.002, n))
    o[0] = 100.0
    idx = pd.date_range("2023-01-01", periods=n, freq="D", tz="UTC")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                       "close": c, "volume": 1e9}, index=idx)
    w = np.clip(np.cumsum(rng.normal(0, 0.4, n)) / 3, -2, 2)
    rates = dict(debit_rate=0.06, credit_rate=0.02, short_borrow_rate=0.03)
    res = {p: _run(w, p, df=df, **rates) for p in PATHS}
    for p in ("python", "multi"):
        np.testing.assert_allclose(res[p].equity_curve.to_numpy(),
                                   res["numba"].equity_curve.to_numpy(), rtol=1e-11)
        assert res[p].financing_paid == pytest.approx(res["numba"].financing_paid, rel=1e-10)
    r = res["numba"]
    realized = float(r.trades["pnl"].sum()) if len(r.trades) else 0.0
    unreal = float(r.open_positions["unrealized_pnl"].sum()) if len(r.open_positions) else 0.0
    assert r.equity_curve.iloc[-1] - 10000 == pytest.approx(
        realized + unreal - r.financing_paid, abs=1e-7)


@pytest.mark.parametrize("path", PATHS)
def test_max_gross_leverage_scales_targets(path):
    """Weight 3 with max_gross_leverage 1.5: target 1.5 -> 15000/100 = 150 sh."""
    r = _run(3.0, path, max_gross_leverage=1.5)
    op = r.open_positions
    assert op["shares"].iloc[0] == pytest.approx(150.0, rel=1e-12)


def test_max_gross_leverage_multi_scales_portfolio():
    """Two assets at weight 1 each, limit 1.5: each scaled to 0.75 -> 75 sh."""
    df = _flat(10)
    sig = pd.DataFrame({"signal": 1.0}, index=df.index)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), max_gross_leverage=1.5)).run_multi(
        {"A": df, "B": df}, {"A": sig, "B": sig})
    assert sorted(r.open_positions["shares"]) == pytest.approx([75.0, 75.0], rel=1e-12)


@pytest.mark.parametrize("field, value", [("debit_rate", -0.01), ("credit_rate", -0.01),
                                          ("short_borrow_rate", -0.01),
                                          ("max_gross_leverage", 0.0)])
def test_invalid_values_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        BacktestConfig(**{field: value})


def _bdays(dates, closes, opens=None):
    idx = pd.DatetimeIndex(pd.to_datetime(dates)).tz_localize("UTC")
    c = np.asarray(closes, float)
    o = c if opens is None else np.asarray(opens, float)
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                         "close": c, "volume": 1e9}, index=idx)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("dates, expected_days", [
    (["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"], 3),   # Fri open -> Mon open
    (["2024-01-07", "2024-01-08", "2024-01-09", "2024-01-10"], 1),   # Mon open -> Tue open
], ids=["over-weekend", "one-day"])
def test_debit_charged_for_time_actually_held(path, dates, expected_days):
    """Weight 2 on bar 0 only (fill at open 1), flat afterwards (exit at open 2),
    flat price 100, debit 10%: the -10000 balance is held from open 1 to open 2,
    so the charge is 10000 * 0.10 * days/365.25 (Fri->Mon = 3 days, 8.2136;
    Mon->Tue = 1 day, 2.7379)."""
    df = _bdays(dates, [100.0] * 4)
    r = _run(np.array([2.0, 0.0, 0.0, 0.0]), path, df=df, debit_rate=0.10)
    assert r.financing_paid == pytest.approx(10000 * 0.10 * expected_days / 365.25, rel=1e-12)


@pytest.mark.parametrize("path", PATHS)
def test_short_borrow_marked_at_close_of_bar(path):
    """Open 100 throughout, closes 100/110/120/130, weight -1, borrow 10%, daily:
    short 100 sh at open 1; held open1->open2 marked at close 1 (110), open2->open3
    at close 2 (120): fee = 100*(110+120)*0.10/365.25. Wide band holds the shares."""
    df = _bdays(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
                [100, 110, 120, 130], opens=[100] * 4)
    r = _run(-1.0, path, df=df, short_borrow_rate=0.10, rebalance_band=10.0)
    assert r.financing_paid == pytest.approx(100 * (110 + 120) * 0.10 / 365.25, rel=1e-12)


@pytest.mark.parametrize("path", PATHS)
def test_short_proceeds_earn_credit(path):
    """Full-rebate convention: weight -1 at a flat 100, credit 3%, band wide.
    Bar 0's interval earns on 10000; the short adds 10000 proceeds at open 1,
    then 20000 earns for 364 intervals:
    cash_end = (10000*(1 + r*DT) + 10000) * (1 + r*DT)^364."""
    r = _run(-1.0, path, credit_rate=0.03, rebalance_band=10.0)
    g = 1 + 0.03 * DT
    cash_end = (10000 * g + 10000) * g ** 364
    assert r.financing_paid == pytest.approx(-(cash_end - 20000), rel=1e-12)


def test_blocked_asset_is_excluded_before_scaling():
    """Multi, max_gross_leverage 1.0, A and B at weight 1 with SL 5%: each starts
    at 0.5 (50 sh @100). A opens at 80 on bar 2 -> stop exit at 80 (-1000) and is
    blocked (B-01); targets {A: 0, B: 1} are then scaled, so B goes to weight 1 of
    equity 9000 -> 90 sh (not 0.5 -> 45 sh)."""
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    def px(p):
        p = np.asarray(p, float)
        return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1e9},
                            index=idx)
    a, b = px([100, 100, 80, 80, 80]), px([100] * 5)
    sig = pd.DataFrame({"signal": 1.0}, index=idx)
    r = Backtester(BacktestConfig(cost_model=ZeroCost(), stop_loss_pct=0.05,
                                  max_gross_leverage=1.0)).run_multi(
        {"A": a, "B": b}, {"A": sig, "B": sig})
    op = r.open_positions.set_index("asset")
    assert list(op.index) == ["B"]
    assert op.loc["B", "shares"] == pytest.approx(90.0, rel=1e-12)


def test_unsorted_index_rejected_when_financing():
    idx = pd.DatetimeIndex(["2024-01-02", "2024-01-01", "2024-01-03"]).tz_localize("UTC")
    df = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0,
                       "volume": 1e9}, index=idx)
    with pytest.raises(ValueError, match="strictly increasing"):
        Backtester(BacktestConfig(cost_model=ZeroCost(), debit_rate=0.05,
                                  periods_per_year=365)).run(
            df, pd.DataFrame({"signal": 1.0}, index=idx))
