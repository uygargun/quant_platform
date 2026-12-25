"""A-new-1: data-capability gating of volume-dependent components.

Definition (user decision 2026-12-20): traded volume is the volume actually
exchanged in the instrument. FX and spot metals have no consolidated traded
volume, and the providers' "volume" is zero-filled (HistData) or quoted
bid/ask size (Dukascopy). A component that needs traded volume (AlphaTrend in
MFI mode, ``volume_limit``, ``SqrtImpactCost`` without a fixed ADV) must be
unavailable on such data and must raise when forced onto it. It must never
silently degrade (MFI filled with 50, a switch to RSI, zero fills or zero
cost). Everything else, and data with genuine volume, is unchanged.

Hand derivations for the silent failures being removed (6 bars, closes
100..105, signal 1 then 0 on the last bar):
  * volume_limit=0.1 with volume 0: max fill = 0 * 0.1 = 0 shares, so no
    trade ever fills and equity stays at exactly 10,000 (should be an error).
  * SqrtImpactCost with volume 0: adv = price * 0 = 0, so the model returns
    cost 0 for any notional (should be an error).
  * AlphaTrend MFI with volume 0: positive and negative money flow are both
    0, the ratio is NaN, MFI is filled with 50 >= 50, so only the bullish
    branch is taken and the signal is never negative.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from config import BacktestConfig
from engine.backtest import Backtester
from engine.costs import FlatCost, SqrtImpactCost, VolSlippageCost, ZeroCost
from indicators import RSI, AlphaTrend, SMACrossover, build_pool
from indicators.pool import eligible_pool
from models.data_requirements import (
    DataCapabilities,
    DataField,
    DataRequirementError,
    infer_capabilities,
)
from strategy.indicator_combo import IndicatorComboStrategy

TV = DataField.TRADED_VOLUME


def _ohlcv(n=120, volume=1e4, seed=0, freq="h"):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, n))
    idx = pd.date_range("2024-01-01", periods=n, freq=freq, tz="UTC")
    df = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "high": c * 1.004,
                       "low": c * 0.996, "close": c}, index=idx)
    if volume is not None:
        df["volume"] = (rng.uniform(1e3, 1e5, n) if isinstance(volume, str)
                        else np.full(n, float(volume)))
    return df


def _tiny(volume):
    c = np.array([100.0, 101, 102, 103, 104, 105])
    idx = pd.date_range("2024-01-01", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c,
                       "volume": float(volume)}, index=idx)
    return df, pd.DataFrame({"signal": [1.0, 1, 1, 1, 1, 0]}, index=idx)


_NO_VOLUME_FRAMES = {
    "zero": lambda: _ohlcv(volume=0.0),
    "nan": lambda: _ohlcv(volume=np.nan),
    "missing": lambda: _ohlcv(volume=None),
}


# ── capability inference ─────────────────────────────────────────────

class TestInferCapabilities:

    def test_genuine_volume_without_provenance_is_traded(self):
        caps = infer_capabilities(_ohlcv(volume="random"))
        assert caps.has(TV)
        assert caps.missing == {}

    @pytest.mark.parametrize("kind", sorted(_NO_VOLUME_FRAMES))
    def test_unusable_volume_column_is_not_traded(self, kind):
        caps = infer_capabilities(_NO_VOLUME_FRAMES[kind]())
        assert not caps.has(TV)
        reason = {"zero": "no positive", "nan": "NaN", "missing": "no volume column"}[kind]
        assert reason in caps.missing[TV]

    def test_some_zero_bars_in_genuine_volume_are_traded(self):
        df = _ohlcv(volume="random")
        df.iloc[:10, df.columns.get_loc("volume")] = 0.0  # illiquid bars are real
        assert infer_capabilities(df).has(TV)

    @pytest.mark.parametrize("source", ["histdata", "dukascopy", "HistData"])
    def test_fx_quote_sources_never_count_as_traded(self, source):
        # Positive "volume" from these providers is quote size or filler.
        caps = infer_capabilities(_ohlcv(volume="random"), source=source, symbol="BTCUSD")
        assert not caps.has(TV)
        assert source.lower() in caps.missing[TV]

    @pytest.mark.parametrize("symbol", ["EURUSD", "eur/usd", "USDJPY", "XAUUSD", "XAG_USD"])
    def test_fx_and_metal_symbols_never_count_as_traded(self, symbol):
        caps = infer_capabilities(_ohlcv(volume="random"), source="csv", symbol=symbol)
        assert not caps.has(TV)

    def test_unknown_symbol_with_genuine_volume_is_traded(self):
        assert infer_capabilities(_ohlcv(volume="random"), source="binance",
                                  symbol="BTCUSDT").has(TV)

    def test_record_is_serialisable(self):
        d = infer_capabilities(_ohlcv(volume=0.0), source="histdata").to_dict()
        assert d["available"] == []
        assert set(d["missing"]) == {"traded_volume"}


# ── declarations ─────────────────────────────────────────────────────

class TestDeclarations:

    def test_only_alpha_trend_requires_traded_volume(self):
        """Measured 2026-12-20: of the 12 pooled indicators only AlphaTrend
        (MFI mode, its only param_space value) changes with volume."""
        needs = {ind.name for ind in build_pool() if TV in ind.data_requirements}
        assert needs == {"alpha_trend"}

    def test_declarations_match_measured_volume_dependence(self):
        """Every pooled indicator at every param_space value: output differs
        between two random volume series iff it declares TRADED_VOLUME."""
        import itertools
        a, b = _ohlcv(volume="random", seed=1), _ohlcv(volume="random", seed=1)
        b["volume"] = np.random.default_rng(99).uniform(1e3, 1e5, len(b))
        for ind in build_pool():
            keys = list(ind.param_space)
            dep = any(
                not ind.generate(a, **dict(zip(keys, v))).equals(
                    ind.generate(b, **dict(zip(keys, v))))
                for v in itertools.product(*ind.param_space.values())
            )
            assert dep == (TV in ind.data_requirements), ind.name

    def test_combo_requirements_are_the_union(self):
        bind = IndicatorComboStrategy.bind
        assert bind([SMACrossover(), RSI()]).data_requirements == frozenset()
        assert bind([SMACrossover(), AlphaTrend()]).data_requirements == {TV}
        inst = IndicatorComboStrategy(params={}, indicators=[AlphaTrend()])
        assert inst.data_requirements == {TV}

    def test_cost_model_requirements(self):
        assert TV in SqrtImpactCost(sigma=0.1).data_requirements
        assert SqrtImpactCost(sigma=0.1, adv=1e6).data_requirements == frozenset()
        for cm in (FlatCost(5), VolSlippageCost()):
            assert cm.data_requirements == frozenset()


# ── pool gating ──────────────────────────────────────────────────────

class TestEligiblePool:

    def test_default_pool_unchanged(self):
        assert len(build_pool()) == 12
        assert "alpha_trend" in {i.name for i in build_pool()}

    def test_no_traded_volume_excludes_alpha_trend_only(self):
        caps = infer_capabilities(_ohlcv(volume=0.0), source="histdata", symbol="EURUSD")
        names = {i.name for i in eligible_pool(caps)}
        assert names == {i.name for i in build_pool()} - {"alpha_trend"}

    def test_traded_volume_keeps_full_pool(self):
        caps = infer_capabilities(_ohlcv(volume="random"))
        assert [i.name for i in eligible_pool(caps)] == [i.name for i in build_pool()]

    def test_none_capabilities_means_unfiltered(self):
        assert [i.name for i in eligible_pool(None)] == [i.name for i in build_pool()]


# ── AlphaTrend: no silent degradation ────────────────────────────────

class TestAlphaTrendFailsLoud:

    @pytest.mark.parametrize("kind", sorted(_NO_VOLUME_FRAMES))
    def test_mfi_mode_raises_without_traded_volume(self, kind):
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            AlphaTrend().generate(_NO_VOLUME_FRAMES[kind]())

    def test_rsi_mode_is_explicit_and_needs_no_volume(self):
        out = AlphaTrend().generate(_ohlcv(volume=None), use_mfi=0)
        assert (out < 0).any() and (out > 0).any()

    def test_genuine_volume_still_works(self):
        out = AlphaTrend().generate(_ohlcv(volume="random"))
        assert (out < 0).any() and (out > 0).any()


# ── engine volume features ───────────────────────────────────────────

@pytest.mark.parametrize("kw", [{}, {"close_on_end": True}], ids=["numba", "python"])
class TestEngineVolumeFeatures:

    def test_volume_limit_raises_on_zero_volume(self, kw):
        df, sig = _tiny(0.0)
        with pytest.raises(DataRequirementError, match="volume_limit"):
            Backtester(BacktestConfig(volume_limit=0.1, **kw)).run(df, sig)

    def test_sqrt_impact_raises_on_zero_volume(self, kw):
        df, sig = _tiny(0.0)
        with pytest.raises(DataRequirementError, match="SqrtImpactCost"):
            Backtester(BacktestConfig(cost_model=SqrtImpactCost(sigma=0.1), **kw)).run(df, sig)

    def test_fixed_adv_sqrt_impact_needs_no_volume(self, kw):
        df, sig = _tiny(0.0)
        """Fixed ADV: entry cost = 0.1 * sqrt(10000 / 1e6) * 10000 = 100, so
        equity at bar 1 = 10000/101 shares * 101 - 100 = 9900."""
        r = Backtester(BacktestConfig(cost_model=SqrtImpactCost(sigma=0.1, adv=1e6),
                                      **kw)).run(df, sig)
        assert r.equity_curve.iloc[1] == pytest.approx(9_900.0, rel=1e-12)

    def test_volume_features_unchanged_with_genuine_volume(self, kw):
        """Long 1.0 from open[1]=101 to open[5]=105, no costs, no binding
        limit (1e6 shares * 0.1 >> 99 shares): equity = 10000 * 105/101."""
        df, sig = _tiny(1e6)
        r = Backtester(BacktestConfig(volume_limit=0.1, cost_model=ZeroCost(), **kw)).run(df, sig)
        assert r.equity_curve.iloc[-1] == pytest.approx(10_000 * 105 / 101, rel=1e-12)

    def test_volume_features_off_need_no_volume(self, kw):
        df, sig = _tiny(0.0)
        r = Backtester(BacktestConfig(cost_model=ZeroCost(), **kw)).run(df, sig)
        assert r.equity_curve.iloc[-1] == pytest.approx(10_000 * 105 / 101, rel=1e-12)


def test_run_multi_volume_limit_raises_on_zero_volume_asset():
    good, sig = _tiny(1e6)
    bad, _ = _tiny(0.0)
    with pytest.raises(DataRequirementError, match="'b'"):
        Backtester(BacktestConfig(volume_limit=0.1)).run_multi(
            {"a": good, "b": bad}, {"a": sig, "b": sig})


# ── services ─────────────────────────────────────────────────────────

def _csv(path, volume):
    df = _ohlcv(n=300, volume=volume, freq="D")
    out = df.reset_index().rename(columns={"index": "Date"})
    out.columns = [c.capitalize() for c in out.columns]
    out.to_csv(path, index=False)
    return str(path)


class TestServices:

    def test_bundle_records_capabilities(self, tmp_path):
        from services.data_service import load_bundle
        b = load_bundle(_csv(tmp_path / "fx.csv", 0.0))
        assert isinstance(b.capabilities, DataCapabilities)
        assert not b.capabilities.has(TV)
        assert b.dataset_lineage["data_capabilities"]["available"] == []

    def test_lake_uri_provenance_is_used(self, monkeypatch):
        import services.data_service as ds
        monkeypatch.setattr(ds, "load_file", lambda path, cfg=None: _ohlcv(volume="random"))
        b = ds.load_bundle("lake://dukascopy/EURUSD/1h")
        assert not b.capabilities.has(TV)
        assert "dukascopy" in b.capabilities.missing[TV]

    def test_backtest_service_rejects_volume_indicator_on_fx(self, tmp_path):
        from services import STRATEGIES, BacktestRequest, BacktestService
        combo = IndicatorComboStrategy.bind([SMACrossover(), AlphaTrend()])
        req = BacktestRequest("indicator_combo", _csv(tmp_path / "fx.csv", 0.0))
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            BacktestService(STRATEGIES).run(req, overrides={"indicator_combo": combo})

    def test_backtest_service_allows_volume_indicator_with_traded_volume(self, tmp_path):
        from services import STRATEGIES, BacktestRequest, BacktestService
        combo = IndicatorComboStrategy.bind([SMACrossover(), AlphaTrend()])
        req = BacktestRequest("indicator_combo", _csv(tmp_path / "btc.csv", "random"))
        resp = BacktestService(STRATEGIES).run(req, overrides={"indicator_combo": combo})
        assert resp.dataset_lineage["data_capabilities"]["available"] == ["traded_volume"]

    @pytest.mark.parametrize("field", [{"volume_limit": 0.1},
                                       {"cost_model_type": "sqrt_impact"}])
    def test_backtest_service_rejects_volume_engine_features_on_fx(self, tmp_path, field):
        from services import STRATEGIES, BacktestRequest, BacktestService
        req = BacktestRequest("sma_cross", _csv(tmp_path / "fx.csv", 0.0),
                              params={"fast": 3, "slow": 10}, **field)
        with pytest.raises(DataRequirementError):
            BacktestService(STRATEGIES).run(req)

    def test_optimization_service_rejects_volume_indicator_on_fx(self, tmp_path):
        from services import STRATEGIES, OptimizationRequest, OptimizationService
        combo = IndicatorComboStrategy.bind([AlphaTrend()])
        req = OptimizationRequest("indicator_combo", _csv(tmp_path / "fx.csv", 0.0),
                                  param_grid={"alpha_trend__period": [10, 14]})
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            OptimizationService(STRATEGIES).run(req, overrides={"indicator_combo": combo})

    def test_research_pool_excludes_volume_indicators_on_fx(self, tmp_path, monkeypatch):
        import research.generator as rg
        from services import ResearchConfig
        from services.research_service import ResearchService

        pools = []
        real_init = rg.StrategyGenerator.__init__

        def spy(self, pool=None, *a, **k):
            pools.append(pool)
            real_init(self, pool, *a, **k)

        monkeypatch.setattr(rg.StrategyGenerator, "__init__", spy)
        cfg = ResearchConfig(data_path=_csv(tmp_path / "fx.csv", 0.0), trials=1, top_k=1)
        try:
            ResearchService().run(cfg)
        except Exception:  # noqa: BLE001 - only the generator pool is under test
            pass
        assert pools, "ResearchService did not build a StrategyGenerator"
        assert pools[0] is not None, "ResearchService used the unfiltered default pool"
        names = {i.name for i in pools[0]}
        assert "alpha_trend" not in names
        assert names == {i.name for i in build_pool()} - {"alpha_trend"}


# ── review conditions (A-new-1) ──────────────────────────────────────

def test_zero_volume_makes_mfi_constant_50():
    """The degenerate mode the guard removes: with volume 0 both money-flow
    sums are 0, the ratio is NaN and mfi() fills 50 on every bar, so
    AlphaTrend's mom >= 50 test always takes the bullish branch."""
    from indicators.ott import mfi
    df = _ohlcv(volume=0.0)
    out = mfi(df["high"], df["low"], df["close"], df["volume"], 14)
    assert (out == 50.0).all()


@pytest.mark.parametrize("bad, reason", [(-1.0, "negative"), (np.inf, "inf")])
def test_negative_or_infinite_volume_is_not_traded(bad, reason):
    df = _ohlcv(volume="random")
    df.iloc[5, df.columns.get_loc("volume")] = bad
    caps = infer_capabilities(df)
    assert not caps.has(TV) and reason in caps.missing[TV]


@pytest.mark.parametrize("symbol, traded", [
    ("EURGBP", False), ("NZDUSD", False), ("OANDA:EUR_USD", False),
    ("EURUSD=X", False), ("XPTUSD", False), ("BTCUSD", True), ("AAPL", True),
    ("USDTUSD", True),
])
def test_currency_code_pairs_beyond_the_registry(symbol, traded):
    caps = infer_capabilities(_ohlcv(volume="random"), source="other", symbol=symbol)
    assert caps.has(TV) is traded


class TestCapabilitiesForPath:

    def test_fx_lake_uri_decided_without_loading(self, monkeypatch):
        import services.data_service as ds

        def boom(*a, **k):
            raise AssertionError("must not load data")

        monkeypatch.setattr(ds, "load_file", boom)
        caps = ds.capabilities_for_path("lake://histdata/EURUSD/1h")
        assert not caps.has(TV)

    def test_csv_is_inferred_from_its_contents(self, tmp_path):
        from services.data_service import capabilities_for_path
        assert capabilities_for_path(_csv(tmp_path / "btc.csv", "random")).has(TV)
        assert not capabilities_for_path(_csv(tmp_path / "fx.csv", 0.0)).has(TV)


def _quote_volume_fx(monkeypatch):
    """lake:// FX path whose volume is POSITIVE (Dukascopy quote size): only
    provenance can rule it out, so this exercises the services gate itself."""
    import services.data_service as ds
    monkeypatch.setattr(ds, "load_file",
                        lambda path, cfg=None: _ohlcv(n=300, volume="random", freq="D"))
    return "lake://dukascopy/EURUSD/1d"


_COMBO = {"indicator_combo": IndicatorComboStrategy.bind([SMACrossover(), AlphaTrend()])}


class TestProvenanceOnlyServiceGate:

    def test_backtest(self, monkeypatch):
        from services import STRATEGIES, BacktestRequest, BacktestService
        req = BacktestRequest("indicator_combo", _quote_volume_fx(monkeypatch))
        with pytest.raises(DataRequirementError, match="dukascopy"):
            BacktestService(STRATEGIES).run(req, overrides=_COMBO)

    def test_monte_carlo(self, monkeypatch):
        from services import STRATEGIES, MonteCarloRequest, MonteCarloService
        req = MonteCarloRequest("indicator_combo", _quote_volume_fx(monkeypatch))
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            MonteCarloService(STRATEGIES).run(req, overrides=_COMBO)

    def test_bayesian(self, monkeypatch):
        from services import STRATEGIES, BayesianOptimizationRequest, BayesianOptimizationService
        req = BayesianOptimizationRequest(
            "indicator_combo", _quote_volume_fx(monkeypatch),
            param_space={"alpha_trend__period": (10, 20)}, n_trials=2)
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            BayesianOptimizationService(STRATEGIES).run(req, overrides=_COMBO)

    def test_walk_forward(self, monkeypatch):
        from services import STRATEGIES, WalkForwardRequest, WalkForwardService
        req = WalkForwardRequest("indicator_combo", _quote_volume_fx(monkeypatch),
                                 param_grid={"alpha_trend__period": [10, 14]})
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            WalkForwardService(STRATEGIES).run(req, overrides=_COMBO)

    def test_optimization(self, monkeypatch):
        from services import STRATEGIES, OptimizationRequest, OptimizationService
        req = OptimizationRequest("indicator_combo", _quote_volume_fx(monkeypatch),
                                  param_grid={"alpha_trend__period": [10, 14]})
        with pytest.raises(DataRequirementError, match="alpha_trend"):
            OptimizationService(STRATEGIES).run(req, overrides=_COMBO)

    def test_engine_feature_on_quote_volume(self, monkeypatch):
        from services import STRATEGIES, BacktestRequest, BacktestService
        req = BacktestRequest("sma_cross", _quote_volume_fx(monkeypatch),
                              params={"fast": 3, "slow": 10}, cost_model_type="sqrt_impact")
        with pytest.raises(DataRequirementError, match="SqrtImpactCost"):
            BacktestService(STRATEGIES).run(req)
