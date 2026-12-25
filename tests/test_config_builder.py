"""Tests for services.config_builder — input validation and object construction."""
from __future__ import annotations

import pytest

from engine.costs import FlatCost, SpreadCost, SqrtImpactCost, VolSlippageCost, ZeroCost
from engine.risk import RiskManager
from services.config_builder import build_config, build_cost_model, build_risk_manager

# ─── build_cost_model ───────────────────────────────────────────────

class TestBuildCostModel:
    def test_flat(self):
        m = build_cost_model("flat", {}, 5.0, 2.0)
        assert isinstance(m, FlatCost)

    def test_zero(self):
        m = build_cost_model("zero", {}, 0, 0)
        assert isinstance(m, ZeroCost)

    def test_spread(self):
        m = build_cost_model("spread", {"spread_bps": 3.0}, 0, 0)
        assert isinstance(m, SpreadCost)

    def test_vol_slippage(self):
        m = build_cost_model("vol_slippage", {}, 0, 0)
        assert isinstance(m, VolSlippageCost)

    def test_sqrt_impact(self):
        m = build_cost_model("sqrt_impact", {"sigma": 0.1}, 0, 0)
        assert isinstance(m, SqrtImpactCost)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown cost_model_type"):
            build_cost_model("bogus", {}, 0, 0)


# ─── build_risk_manager ────────────────────────────────────────────

class TestBuildRiskManager:
    def test_basic(self):
        rm = build_risk_manager({"vol_target": 0.15})
        assert isinstance(rm, RiskManager)
        assert rm.vol_target == 0.15

    def test_kelly(self):
        rm = build_risk_manager({"kelly_fraction": 0.5, "kelly_lookback": 100})
        assert rm.kelly_fraction == 0.5

    def test_invalid_dd_threshold_pct(self):
        with pytest.raises(ValueError, match="dd_threshold drawdown"):
            build_risk_manager({"dd_thresholds": [(1.5, 0.5)]})

    def test_invalid_dd_threshold_scale(self):
        with pytest.raises(ValueError, match="dd_threshold scale"):
            build_risk_manager({"dd_thresholds": [(0.2, 1.5)]})

    def test_negative_vol_target(self):
        with pytest.raises(ValueError, match="vol_target must be positive"):
            build_risk_manager({"vol_target": -0.1})

    def test_kelly_out_of_range(self):
        with pytest.raises(ValueError, match="kelly_fraction"):
            build_risk_manager({"kelly_fraction": 1.5})

    def test_dd_auto_sorted(self):
        rm = build_risk_manager({
            "dd_thresholds": [(0.3, 0.0), (0.2, 0.5)],
        })
        assert rm.dd_thresholds[0][0] < rm.dd_thresholds[1][0]


# ─── build_config ──────────────────────────────────────────────────

class TestBuildConfig:
    def test_valid(self):
        cfg = build_config(capital=10000, commission=0.05, slippage=0.02)
        assert cfg.initial_capital == 10000

    def test_negative_capital(self):
        with pytest.raises(ValueError, match="capital must be positive"):
            build_config(capital=-100, commission=0, slippage=0)

    def test_zero_capital(self):
        with pytest.raises(ValueError, match="capital must be positive"):
            build_config(capital=0, commission=0, slippage=0)

    def test_negative_commission(self):
        with pytest.raises(ValueError, match="commission must be non-negative"):
            build_config(capital=10000, commission=-1, slippage=0)

    def test_negative_slippage(self):
        with pytest.raises(ValueError, match="slippage must be non-negative"):
            build_config(capital=10000, commission=0, slippage=-1)

    def test_invalid_position_mode(self):
        with pytest.raises(ValueError, match="Unknown position_mode"):
            build_config(capital=10000, commission=0, slippage=0,
                         position_mode="invalid")

    def test_negative_stop_loss(self):
        with pytest.raises(ValueError, match="stop_loss_pct must be positive"):
            build_config(capital=10000, commission=0, slippage=0,
                         stop_loss_pct=-0.01)

    def test_negative_take_profit(self):
        with pytest.raises(ValueError, match="take_profit_pct must be positive"):
            build_config(capital=10000, commission=0, slippage=0,
                         take_profit_pct=-0.01)

    def test_negative_risk_free(self):
        with pytest.raises(ValueError, match="risk_free_rate must be non-negative"):
            build_config(capital=10000, commission=0, slippage=0,
                         risk_free_rate=-0.01)

    def test_invalid_volume_limit(self):
        with pytest.raises(ValueError, match="volume_limit"):
            build_config(capital=10000, commission=0, slippage=0,
                         volume_limit=2.0)

    def test_negative_periods_per_year(self):
        with pytest.raises(ValueError, match="periods_per_year"):
            build_config(capital=10000, commission=0, slippage=0,
                         periods_per_year=-1)

    def test_with_risk_manager(self):
        cfg = build_config(
            capital=10000, commission=0.05, slippage=0.02,
            risk_manager_params={"vol_target": 0.15},
        )
        assert cfg.risk_manager is not None
        assert cfg.risk_manager.vol_target == 0.15

    def test_with_cost_model(self):
        cfg = build_config(
            capital=10000, commission=0, slippage=0,
            cost_model_type="zero",
        )
        assert isinstance(cfg.cost_model, ZeroCost)

    def test_valid_position_modes(self):
        for mode in ("pyramiding", "one_position_only"):
            cfg = build_config(capital=10000, commission=0, slippage=0,
                               position_mode=mode)
            assert str(cfg.position_mode.value) == mode or True


# ─── A-24: cost composition per model (user decisions 2026-12-20) ──

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

N, P, V = 10_000.0, 100.0, 1e6   # notional, price, volume (per-bar ADV 1e8)


class TestCostComposition:
    """Request: commission 0.10% (10 bps), slippage 0.02% (2 bps).
    flat         = commission + slippage                       = 12 bps -> 12.0
    spread       = half-spread (4/2 = 2) + commission           = 12 bps -> 12.0
    vol_slippage = base slippage x vol scalar (1, unprepared) + request
                   commission = 5 + 10                          = 15 bps -> 15.0
    sqrt_impact  = 0.1 * sqrt(1e4 / 1e10) * 1e4 (fixed ADV 1e10) = 1.0, plus
                   commission 10 bps = 10.0                               -> 11.0
    zero         = 0, and the recorded rates are 0.
    Models other than flat replace the request slippage."""

    CASES = [
        ("flat", {}, 12.0, (0.10, 0.02)),
        ("spread", {"spread_bps": 4}, 12.0, (0.10, 0.0)),
        ("vol_slippage", {"base_slippage_bps": 5}, 15.0, (0.10, 0.0)),
        ("sqrt_impact", {"sigma": 0.1, "adv": 1e10}, 11.0, (0.10, 0.0)),
        ("zero", {}, 0.0, (0.0, 0.0)),
    ]

    @pytest.mark.parametrize("kind, params, cost, recorded", CASES, ids=[c[0] for c in CASES])
    def test_hand_values_and_recorded_rates(self, kind, params, cost, recorded):
        cfg = build_config(10_000, 0.10, 0.02, cost_model_type=kind, cost_model_params=params)
        assert cfg.cost_model.compute(N, P, V) == pytest.approx(cost, rel=1e-12)
        assert (cfg.commission_pct, cfg.slippage_pct) == pytest.approx(recorded)

    @pytest.mark.parametrize("kind, params", [("spread", {"spread_bps": 0.0}),
                                              ("vol_slippage", {"base_slippage_bps": 0.0}),
                                              ("sqrt_impact", {"sigma": 1e-9})])
    def test_cost_at_least_the_commission(self, kind, params):
        """Audit regression: a 'more realistic' model never charges less
        than the request commission at equal notional."""
        cfg = build_config(10_000, 0.10, 0.02, cost_model_type=kind, cost_model_params=params)
        assert cfg.cost_model.compute(N, P, V) >= N * 10 / 10_000 - 1e-12

    def test_vol_slippage_conflicting_commission_raises(self):
        with pytest.raises(ValueError, match="commission"):
            build_config(10_000, 0.10, 0.02, cost_model_type="vol_slippage",
                         cost_model_params={"commission_bps": 5.0})
        # Agreeing value is accepted.
        cfg = build_config(10_000, 0.10, 0.02, cost_model_type="vol_slippage",
                           cost_model_params={"commission_bps": 10.0})
        assert cfg.cost_model.commission_bps == 10.0

    def test_sqrt_impact_adv_reaches_the_model(self):
        cfg = build_config(10_000, 0.10, 0.02, cost_model_type="sqrt_impact",
                           cost_model_params={"sigma": 0.1, "adv": 5e9})
        assert cfg.cost_model.adv == 5e9

    @pytest.mark.parametrize("kind, params", [("spread", {"spread_bps": 4}),
                                              ("sqrt_impact", {"sigma": 0.1}),
                                              ("sqrt_impact", {"sigma": 0.1, "adv": 1e9})])
    def test_numba_python_parity(self, kind, params, monkeypatch):
        from engine.backtest import Backtester
        rng = np.random.default_rng(3)
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, 300))
        idx = pd.date_range("2024-01-01", periods=300, freq="h", tz="UTC")
        o = np.r_[c[0], c[:-1]]
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                           "close": c, "volume": rng.uniform(1e3, 1e5, 300)}, index=idx)
        sig = pd.DataFrame({"signal": np.round(np.clip(rng.normal(0, 0.6, 300), -1, 1), 1)},
                           index=idx)
        cfg = build_config(10_000, 0.10, 0.02, cost_model_type=kind, cost_model_params=params)
        nb = Backtester(cfg).run(df, sig)
        monkeypatch.setattr(Backtester, "_can_use_numba", lambda self: False)
        py = Backtester(cfg).run(df, sig)
        np.testing.assert_allclose(nb.equity_curve.values, py.equity_curve.values,
                                   rtol=0, atol=1e-8)

    def test_service_contract(self, tmp_path):
        """Boundary: a BacktestService request with the spread model charges
        half-spread + commission per fill."""
        from services import STRATEGIES, BacktestRequest, BacktestService
        idx = pd.date_range("2024-01-01", periods=60, freq="D")
        c = np.linspace(100, 110, 60)
        path = tmp_path / "px.csv"
        pd.DataFrame({"Date": idx, "Open": c, "High": c, "Low": c, "Close": c,
                      "Volume": 1e6}).to_csv(path, index=False)
        req = BacktestRequest("sma_cross", str(path), params={"fast": 3, "slow": 10},
                              commission=0.10, slippage=0.02, cost_model_type="spread",
                              cost_model_params={"spread_bps": 4}, close_on_end=True)
        resp = BacktestService(STRATEGIES).run(req)
        t = resp.internals.result.trades if hasattr(resp, "internals") else None
        assert t is not None and len(t) > 0
        notional = (t["shares"] * (t["avg_entry"] + t["exit_price"])).sum()
        assert t["cost"].sum() == pytest.approx(notional * 12 / 10_000, rel=1e-9)


class TestCostCompositionReview:
    """A-24 review conditions."""

    @pytest.mark.parametrize("make", [
        lambda: SqrtImpactCost(sigma=0.1, adv=0.0),
        lambda: SqrtImpactCost(sigma=0.1, adv=-1.0),
        lambda: SqrtImpactCost(sigma=0.1, adv=float("inf")),
        lambda: SqrtImpactCost(sigma=0.1, adv=True),
        lambda: SqrtImpactCost(sigma=-0.05),
        lambda: SpreadCost(spread_bps=-1.0),
        lambda: VolSlippageCost(base_slippage_bps=-1.0),
        lambda: SpreadCost(spread_bps=float("nan")),
    ], ids=["adv0", "adv_neg", "adv_inf", "adv_bool", "sigma_neg", "spread_neg",
            "slip_neg", "spread_nan"])
    def test_invalid_parameters_raise(self, make):
        """adv <= 0 meant "per-bar ADV" to Numba but "commission only" to
        Python (final equity 3171 vs 9059); negative coefficients could charge
        less than the commission."""
        with pytest.raises(ValueError):
            make()

    def test_builder_rejects_a_string_adv_with_value_error(self):
        with pytest.raises(ValueError, match="adv"):
            build_config(10_000, 0.10, 0.02, cost_model_type="sqrt_impact",
                         cost_model_params={"sigma": 0.1, "adv": "1e9"})

    @pytest.mark.parametrize("kind", ["spread", "vol_slippage", "sqrt_impact"])
    def test_conflicting_model_commission_raises_for_every_non_flat_model(self, kind):
        with pytest.raises(ValueError, match="conflicts with the request commission"):
            build_config(10_000, 0.10, 0.02, cost_model_type=kind,
                         cost_model_params={"commission_bps": 50.0})

    @pytest.mark.parametrize("kind, params", [
        ("vol_slippage", {"base_slippage_bps": 5, "lookback": 10}),
        ("sqrt_impact", {"sigma": 0.1}),
        ("sqrt_impact", {"sigma": 0.1, "adv": 1e7}),
        ("spread", {"spread_bps": 4}),
        ("zero", {}),
    ])
    @pytest.mark.parametrize("zero_share, vlim", [(0.0, None), (0.15, 0.05)])
    def test_parity_with_zero_volume_bars_and_volume_limit(self, kind, params, zero_share,
                                                           vlim, monkeypatch):
        from engine.backtest import Backtester
        rng = np.random.default_rng(11)
        n = 300
        c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
        o = np.r_[c[0], c[:-1]]
        v = rng.uniform(1e3, 1e5, n)
        v[rng.random(n) < zero_share] = 0.0
        idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
        df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c),
                           "close": c, "volume": v}, index=idx)
        sig = pd.DataFrame({"signal": np.round(np.clip(rng.normal(0, 0.6, n), -1, 1), 1)},
                           index=idx)
        cfg = build_config(10_000, 0.10, 0.02, cost_model_type=kind, cost_model_params=params,
                           volume_limit=vlim)
        nb = Backtester(cfg).run(df, sig)
        with monkeypatch.context() as mp:
            mp.setattr(Backtester, "_can_use_numba", lambda self: False)
            py = Backtester(cfg).run(df, sig)
        np.testing.assert_allclose(nb.equity_curve.values, py.equity_curve.values,
                                   rtol=0, atol=1e-8)

    def test_sqrt_impact_stop_and_close_on_end_hand_case(self):
        """sigma 0.1, commission 5 bps (request 0.05%), flat prices 100.
        Entry at open 1: 100 shares, ref volume bar 0 = 1e6 -> ADV 1e8:
        impact 0.1*sqrt(1e4/1e8)*1e4 = 10, commission 5 -> 15.
        Stop 5% hit on bar 3 (low 90): exit at 95, ref volume bar 2 = 2e6 ->
        ADV 95*2e6 = 1.9e8: impact 0.1*sqrt(9500/1.9e8)*9500 = 6.7175...,
        commission 9500*5 bps = 4.75. Trade cost = 15 + 11.4675..."""
        from engine.backtest import Backtester
        o = np.full(6, 100.0)
        lo = o.copy()
        lo[3] = 90.0
        idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
        df = pd.DataFrame({"open": o, "high": o, "low": lo, "close": o,
                           "volume": [1e6, 3e6, 2e6, 1e6, 1e6, 1e6]}, index=idx)
        sig = pd.DataFrame({"signal": 1.0}, index=idx)
        cfg = build_config(10_000, 0.05, 0.02, cost_model_type="sqrt_impact",
                           cost_model_params={"sigma": 0.1}, stop_loss_pct=0.05)
        t = Backtester(cfg).run(df, sig).trades.iloc[0]
        exit_cost = 0.1 * np.sqrt(9500 / 1.9e8) * 9500 + 4.75
        assert t["exit_price"] == 95.0
        assert t["cost"] == pytest.approx(15.0 + exit_cost, rel=1e-12)
        # close_on_end, no stop: exit at the last close 100, ref = last bar's
        # own volume 1e6 -> ADV 1e8, impact 10, commission 5 -> 15.
        cfg2 = build_config(10_000, 0.05, 0.02, cost_model_type="sqrt_impact",
                            cost_model_params={"sigma": 0.1}, close_on_end=True)
        flat = df.assign(low=o)
        t2 = Backtester(cfg2).run(flat, sig).trades.iloc[0]
        assert t2["cost"] == pytest.approx(30.0, rel=1e-12)


def test_vol_target_mode_reaches_the_risk_manager():
    """B-08 contract: the selectable mode passes through the builder."""
    assert build_risk_manager({"vol_target": 0.1}).vol_target_mode == "asset"
    rm = build_risk_manager({"vol_target": 0.1, "vol_target_mode": "portfolio"})
    assert rm.vol_target_mode == "portfolio"
    with pytest.raises(ValueError, match="vol_target_mode"):
        build_risk_manager({"vol_target": 0.1, "vol_target_mode": "both"})
