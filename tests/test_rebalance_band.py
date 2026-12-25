"""B-02 (user decisions 2026-12-19): rebalance band, round-trip trade
statistics and turnover.

Band rule: at the next open, an existing position is traded toward its target
only if the target's side differs (entry, exit, flip) or
|current weight - target weight| > cfg.rebalance_band (default 0.05), where
current weight = holdings * open / equity and equity is the last close's.
"""
import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Backtester
from engine.costs import ZeroCost
from engine.metrics import compute_standard_metrics


def _df(prices):
    idx = pd.date_range("2020-01-01", periods=len(prices), freq="D", tz="UTC")
    p = np.asarray(prices, float)
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1e9}, index=idx)


def _run(prices, w, path, **cfg):
    """path: numba | python | multi. The python path is forced via a SL far
    away (SL configs never use Numba) so the same data runs on all three."""
    df = _df(prices)
    sig = pd.DataFrame({"signal": w}, index=df.index)
    kw = {"cost_model": ZeroCost(), **cfg}
    if path == "python":
        kw["stop_loss_pct"] = 0.99
    bt = Backtester(BacktestConfig(**kw))
    if path == "numba":
        assert bt._can_use_numba()
    return bt.run_multi({"A": df}, {"A": sig}) if path == "multi" else bt.run(df, sig)


PATHS = ["numba", "python", "multi"]


class TestBand:
    """Open = close: [100, 100, 104, 120, 120], weight 0.5, capital 10000.
    i=0: enter 10000*0.5/100 = 50 shares @100 (cash 5000).
    i=1: equity 10000, w_cur = 50*104/10000 = 0.52, |0.02| <= 0.05 -> hold.
    i=2: equity 5000 + 50*104 = 10200, w_cur = 50*120/10200 = 0.5882,
         |0.0882| > 0.05 -> target 10200*0.5/120 = 42.5: sell 7.5 @120
         (realized slice: 7.5 sh, avg 100, pnl +150; cash 5900).
    i=3: equity 5900 + 42.5*120 = 11000, w_cur = 0.4636, |0.036| -> hold.
    Equity [10000, 10000, 10200, 11000, 11000]."""

    PRICES = [100, 100, 104, 120, 120]

    @pytest.mark.parametrize("path", PATHS)
    def test_band_hand_case(self, path):
        r = _run(self.PRICES, 0.5, path)
        np.testing.assert_allclose(r.equity_curve.to_numpy(),
                                   [10000, 10000, 10200, 11000, 11000], rtol=1e-12)
        t = r.trades
        assert len(t) == 1
        assert (t["shares"].iloc[0], t["avg_entry"].iloc[0], t["exit_price"].iloc[0]) == \
            pytest.approx((7.5, 100.0, 120.0), abs=1e-9)

    @pytest.mark.parametrize("path", PATHS)
    def test_zero_band_restores_every_bar_rebalancing(self, path):
        """band 0: i=1 also trades (target 10000*0.5/104 = 48.077 -> sell 1.923)."""
        r = _run(self.PRICES, 0.5, path, rebalance_band=0.0)
        assert len(r.trades) >= 2

    @pytest.mark.parametrize("path", PATHS)
    def test_constant_signal_is_one_entry(self, path):
        """Weight 1, open == close random walk: a fully invested position has
        current weight exactly 1 at every open, so after the entry nothing
        trades (before the fix: 156 slices from share-count residuals)."""
        rng = np.random.default_rng(42)
        p = 100 * np.cumprod(1 + rng.normal(0, 0.01, 300))
        r = _run(p, 1.0, path)
        assert len(r.trades) == 0

    @pytest.mark.parametrize("path", PATHS)
    def test_constant_signal_with_overnight_gaps(self, path):
        """Open != close, w = 1: fully invested (cash 0), so at each open the
        current weight is exactly open / close_prev. Overnight gaps here have
        sd 0.5% (max |deviation| well under 5pp), so after the entry nothing
        trades and the traded notional is the entry alone, 10000. Before the
        fix the target was re-hit every bar (about 250 slices on 500 bars).
        (A half-invested position is different: its weight drifts with the
        price and legitimately leaves the band over time.)"""
        rng = np.random.default_rng(0)
        n = 500
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
        o = np.roll(c, 1) * (1 + rng.normal(0, 0.005, n))
        o[0] = 100.0
        idx = pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC")
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                           "close": c, "volume": 1e9}, index=idx)
        sig = pd.DataFrame({"signal": 1.0}, index=idx)
        assert np.max(np.abs(o[2:] / c[1:-1] - 1)) < 0.05  # precondition
        kw = {"cost_model": ZeroCost()}
        if path == "python":
            kw["stop_loss_pct"] = 0.99
        bt = Backtester(BacktestConfig(**kw))
        r = bt.run_multi({"A": df}, {"A": sig}) if path == "multi" else bt.run(df, sig)
        assert len(r.trades) == 0
        assert r.traded_notional == pytest.approx(10000.0, rel=1e-12)

    def test_negative_band_rejected(self):
        with pytest.raises(ValueError, match="rebalance_band"):
            BacktestConfig(rebalance_band=-0.01)


class TestRoundTripStats:
    def _trades(self):
        """Round trip A (entry 2020-01-02, long): slices pnl +150 and -50 -> +100.
        Round trip B (entry 2020-01-05, short): one slice -20.
        Round trips [+100, -20]: total_trades 2, win_rate 0.5,
        profit_factor 100/20 = 5, avg_trade 40.
        (Slice-based: 3 trades, win rate 1/3, PF 150/70, avg 26.67.)"""
        e1, e2 = pd.Timestamp("2020-01-02", tz="UTC"), pd.Timestamp("2020-01-05", tz="UTC")
        x = [pd.Timestamp(d, tz="UTC") for d in ("2020-01-03", "2020-01-04", "2020-01-06")]
        return pd.DataFrame({
            "entry_time": [e1, e1, e2], "exit_time": x, "side": ["long", "long", "short"],
            "avg_entry": [100.0, 100.0, 90.0], "exit_price": [110.0, 95.0, 92.0],
            "shares": [15.0, 10.0, 10.0], "gross_pnl": [150.0, -50.0, -20.0],
            "cost": [0.0, 0.0, 0.0], "pnl": [150.0, -50.0, -20.0],
        })

    def test_metrics_on_round_trips(self):
        eq = pd.Series([10000.0, 10150.0, 10100.0, 10080.0],
                       index=pd.date_range("2020-01-03", periods=4, freq="D", tz="UTC"))
        m = compute_standard_metrics(eq, self._trades(), 10000.0)
        assert m["total_trades"] == 2
        assert m["win_rate"] == pytest.approx(0.5)
        assert m["profit_factor"] == pytest.approx(5.0)
        assert m["avg_trade"] == pytest.approx(40.0)


class TestTurnover:
    @pytest.mark.parametrize("path", PATHS)
    def test_turnover_hand_case(self, path):
        """Band case: traded notional 50*100 + 7.5*120 = 5900; mean equity
        (10000+10000+10200+11000+11000)/5 = 10440; P = 365 (daily, inferred);
        turnover = 5900/10440 * 365/5 = 41.255."""
        r = _run(TestBand.PRICES, 0.5, path)
        assert r.metrics["turnover"] == pytest.approx(5900 / 10440 * 365 / 5, rel=1e-12)


# ── G-06: the band across the strategy library ──────────────────────

def _library_data(kind):
    """Seeded synthetic OHLC: 'crypto_1d' (400 calendar days) or 'fx_1h'
    (8 weeks of Mon-Fri hours). Open != close so drift and gaps both move
    the current weight."""
    rng = np.random.default_rng(7)
    if kind == "crypto_1d":
        idx = pd.date_range("2022-01-01", periods=400, freq="D", tz="UTC")
        sd = 0.03
    else:
        h = pd.date_range("2023-01-02", periods=8 * 168, freq="h", tz="UTC")
        idx, sd = h[h.dayofweek < 5], 0.0012
    n = len(idx)
    c = 100 * np.exp(np.cumsum(rng.normal(0, sd, n)))
    o = np.r_[100, c[:-1]] * np.exp(rng.normal(0, sd / 4, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + sd / 4),
                         "low": np.minimum(o, c) * (1 - sd / 4), "close": c,
                         "volume": 1e9}, index=idx)


def _library_cases():
    from services import STRATEGIES

    return [pytest.param(kind, name, mode, id=f"{kind}-{name}-{mode}")
            for kind in ("crypto_1d", "fx_1h")
            for name in sorted(STRATEGIES)
            for mode in ("continuous", "binary")]


LIB_BANDS = [0.0, 0.01, 0.05, float("inf")]


class TestBandAcrossLibrary:
    """G-06 regression guards (they pass on the current code; the band
    effect itself is a measurement, recorded in the audit).

    The band rule only skips same-side resizes; entries, exits and flips
    always trade. Preconditions: every fill completes (no volume_limit:
    with partial fills, how long an exit takes depends on size, which the
    band changes), no SL/TP (exits not driven by the signal), equity > 0.
    Then for every strategy, with close_on_end:
    - the round trips, keyed by (entry_time, side) with their exit times,
      are identical for every band;
    - an infinite band trades only at side changes, giving exactly one fill
      row per round trip (the exit), so never more rows than band 0 (rows
      are realized slices; entries and increases have no row)
      (traded notional is not compared: entry sizes depend on equity, which
      the band changes);
    - Numba and Python give the same equity at every band.
    """

    @staticmethod
    def _signals(kind, name, mode):
        from services import STRATEGIES

        df = _library_data(kind)
        return df, STRATEGIES[name]({"signal_mode": mode})(df)

    @staticmethod
    def _run(df, sig, band, python=False):
        """Numba by default. ``python=True`` patches the class: run() works
        on a per-run copy (``_for_this_run``), so an instance patch is lost."""
        from engine.costs import FlatCost

        bt = Backtester(BacktestConfig(cost_model=FlatCost(bps=5),
                                       rebalance_band=band, close_on_end=True))
        if not python:
            assert bt._can_use_numba()
            return bt.run(df, sig)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(Backtester, "_can_use_numba", lambda self: False)
            seen = []
            real = Backtester._run_python

            def spy(self, opens, closes, highs, lows, vols, sigs, *a, **kw):
                seen.append(sigs.copy())
                return real(self, opens, closes, highs, lows, vols, sigs, *a, **kw)

            mp.setattr(Backtester, "_run_python", spy)
            r = bt.run(df, sig)
        # The strategy run itself (not only the buy-and-hold benchmark) took
        # the Python path.
        assert any(np.array_equal(s, sig["signal"].to_numpy(float)) for s in seen)
        return r

    @staticmethod
    def _round_trips(trades):
        if len(trades) == 0:
            return {}
        g = trades.groupby(["entry_time", "side"])["exit_time"].max()
        return {k: str(v) for k, v in g.items()}

    @pytest.mark.parametrize("kind, name, mode", _library_cases())
    def test_band_never_changes_round_trips(self, kind, name, mode):
        df, sig = self._signals(kind, name, mode)
        trips = [self._round_trips(self._run(df, sig, b).trades) for b in LIB_BANDS]
        assert len(trips[0]) > 0
        assert all(t == trips[0] for t in trips[1:])

    @pytest.mark.parametrize("kind, name, mode", _library_cases())
    def test_infinite_band_trades_only_side_changes(self, kind, name, mode):
        df, sig = self._signals(kind, name, mode)
        r_inf = self._run(df, sig, float("inf"))
        r_0 = self._run(df, sig, 0.0)
        assert len(r_inf.trades) == len(self._round_trips(r_inf.trades))
        # Band 0 has at least the exit row of each (identical) round trip.
        assert len(r_inf.trades) <= len(r_0.trades)

    @pytest.mark.parametrize("kind, name, mode", _library_cases())
    def test_numba_matches_python_at_every_band(self, kind, name, mode):
        df, sig = self._signals(kind, name, mode)
        for band in LIB_BANDS:
            a = self._run(df, sig, band)
            b = self._run(df, sig, band, python=True)
            np.testing.assert_allclose(a.equity_curve.to_numpy(),
                                       b.equity_curve.to_numpy(), rtol=0, atol=1e-9)
            assert len(a.trades) == len(b.trades)
            if len(a.trades):
                for col in ("entry_time", "exit_time", "side"):
                    assert (a.trades[col].to_numpy() == b.trades[col].to_numpy()).all()
                for col in ("shares", "exit_price", "pnl"):
                    np.testing.assert_allclose(a.trades[col].to_numpy(float),
                                               b.trades[col].to_numpy(float),
                                               rtol=1e-9, atol=1e-9)
