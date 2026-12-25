"""Tests for metric functions against known values."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from engine.metrics import (
    alpha,
    avg_trade,
    beta,
    cagr,
    infer_periods,
    information_ratio,
    max_drawdown,
    profit_factor,
    sharpe,
    sortino,
    tracking_error,
    volatility,
    win_rate,
)

# --- infer_periods ---

# B-06 (user decision 2026-12-19): periods/yr = (bars - 1) / years elapsed,
# with a year of 365.25 days. The three tests below previously asserted the
# old equity-style convention (252, about 5040, about 25200) for calendars
# that trade every day; the empirical rate is the definition now.

def test_infer_periods_daily():
    """100 consecutive calendar days (a 7-day market): 99 intervals over 99
    days -> 99 / (99 / 365.25) = 365.25 -> 365. (Was asserted as 252.)"""
    idx = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    assert infer_periods(idx) == 365


def test_infer_periods_hourly():
    """Every calendar hour: 24 x 365.25 = 8766. (Was 4500..6500.)"""
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    assert infer_periods(idx) == 8766


def test_infer_periods_minute():
    """Every calendar minute: 1440 x 365.25 = 525960. (Was 25000..25500.)"""
    idx = pd.date_range("2024-01-01", periods=100, freq="min", tz="UTC")
    assert infer_periods(idx) == 525960


def test_infer_periods_fx_24x5_hourly():
    """B-06. 52 weeks of Mon 00:00 - Fri 23:00 hourly bars from 2024-01-01
    (a Monday): n = 52 * 5 * 24 = 6240. Span = 51 weeks + 4 days 23 h =
    8687 h. Periods = 6239 * 8766 / 8687 = 6295.7 -> 6296. The old
    bars-per-calendar-day x 252 rule gave 24 x 252 = 6048 here (and 5,010 on
    real 2024 EURUSD 1h, where Sunday-stub dates dilute bars per date)."""
    hours = pd.date_range("2024-01-01", periods=52 * 7 * 24, freq="h", tz="UTC")
    idx = hours[hours.dayofweek < 5]
    assert len(idx) == 6240
    assert infer_periods(idx) == 6296


def test_infer_periods_crypto_daily_two_years():
    """B-06. 2024-01-01 .. 2025-12-31 daily (731 bars, 730 days span):
    730 / (730 / 365.25) = 365.25 -> 365. The old rule gave 252."""
    idx = pd.date_range("2024-01-01", "2025-12-31", freq="D", tz="UTC")
    assert infer_periods(idx) == 365


def test_infer_periods_fallback():
    idx = pd.DatetimeIndex(["2024-01-01"])
    assert infer_periods(idx) == 252  # fallback for < 2 points


# --- sharpe ---

def test_sharpe_zero_vol():
    ret = pd.Series([0.01] * 100)
    assert sharpe(ret) == 0.0 or sharpe(ret) > 0
    assert sharpe(pd.Series([0.0] * 100)) == 0.0


def test_sharpe_positive_for_positive_returns():
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    assert sharpe(ret) > 0


def test_sharpe_explicit_periods_overrides_inference():
    idx = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 100), index=idx)
    # hourly infers ~8766, explicit 252 should give a different result
    auto = sharpe(ret)           # inferred ~8766
    manual = sharpe(ret, periods=252)  # explicit 252
    assert auto != manual


# --- max_drawdown ---

def test_max_drawdown_known():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    equity = pd.Series([100.0, 120.0, 90.0, 110.0], index=idx)
    dd = max_drawdown(equity)
    assert dd == (90.0 - 120.0) / 120.0  # -0.25


def test_max_drawdown_no_drawdown():
    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    equity = pd.Series([100.0, 110.0, 120.0, 130.0], index=idx)
    assert max_drawdown(equity) == 0.0


# --- cagr ---

def test_cagr_known():
    idx = pd.date_range("2024-01-01", periods=366, freq="D", tz="UTC")
    equity = pd.Series(np.linspace(100, 200, 366), index=idx)
    result = cagr(equity)
    assert 0.95 < result < 1.05  # ~100% CAGR


def test_cagr_flat():
    idx = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    equity = pd.Series([100.0] * 100, index=idx)
    assert cagr(equity) == 0.0


def test_cagr_short_timespan_no_overflow():
    """CAGR should return 0.0 for sub-day data instead of overflowing."""
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    equity = pd.Series([100.0, 200.0, 200.0], index=idx)
    result = cagr(equity)
    assert result == 0.0
    assert not np.isinf(result)


# --- win_rate ---

def test_win_rate_known():
    pnls = pd.Series([10, -5, 20, -3, 15])
    assert win_rate(pnls) == 3 / 5


def test_win_rate_empty():
    assert win_rate(pd.Series(dtype=float)) == 0.0


# --- profit_factor ---

def test_profit_factor_known():
    pnls = pd.Series([10, -5, 20, -5])
    assert profit_factor(pnls) == 30 / 10  # 3.0


def test_profit_factor_no_losses():
    pnls = pd.Series([10, 20])
    assert profit_factor(pnls) == float("inf")


def test_profit_factor_no_trades():
    assert profit_factor(pd.Series(dtype=float)) == 0.0


# --- sortino ---

def test_sortino_positive_for_positive_returns():
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    assert sortino(ret) > 0


def test_sortino_higher_than_sharpe_with_positive_skew():
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.002, 0.005, 252), index=idx)
    assert sortino(ret) >= sharpe(ret)


def test_sortino_zero_downside():
    ret = pd.Series([0.01, 0.02, 0.03, 0.01])
    assert sortino(ret) == 0.0


# --- avg_trade ---

def test_avg_trade_known():
    pnls = pd.Series([10.0, -5.0, 20.0])
    assert avg_trade(pnls) == 25.0 / 3


def test_avg_trade_empty():
    assert avg_trade(pd.Series(dtype=float)) == 0.0


# --- volatility ---

def test_volatility_positive():
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.0, 0.01, 252), index=idx)
    vol = volatility(ret)
    assert vol > 0
    # annualized vol with inferred ~365 periods should be roughly 0.01 * sqrt(365) ≈ 0.19
    assert 0.10 < vol < 0.30


def test_volatility_zero():
    ret = pd.Series([0.0] * 100)
    assert volatility(ret) == 0.0


# --- beta ---

def test_beta_identical_returns():
    """Strategy == benchmark → beta = 1."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    assert abs(beta(ret, ret) - 1.0) < 1e-10


def test_beta_uncorrelated():
    """Uncorrelated returns → beta ≈ 0."""
    idx = pd.date_range("2024-01-01", periods=5000, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    strat = pd.Series(rng.normal(0, 0.01, 5000), index=idx)
    bench = pd.Series(rng.normal(0, 0.01, 5000), index=idx)
    b = beta(strat, bench)
    assert abs(b) < 0.1


def test_beta_leveraged():
    """2x leveraged strategy → beta ≈ 2."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    bench = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    strat = bench * 2
    assert abs(beta(strat, bench) - 2.0) < 1e-10


# --- alpha ---

def test_alpha_identical_returns():
    """Strategy == benchmark → alpha = 0."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    a = alpha(ret, ret)
    assert abs(a) < 1e-10


def test_alpha_outperformance():
    """Strategy with constant excess return → positive alpha."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    bench = pd.Series(rng.normal(0.0005, 0.01, 252), index=idx)
    strat = bench + 0.001  # constant daily excess return
    a = alpha(strat, bench, periods=252)
    assert a > 0


# --- tracking_error ---

def test_tracking_error_identical():
    """Strategy == benchmark → TE = 0."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    assert tracking_error(ret, ret) == 0.0


def test_tracking_error_positive():
    """Different strategies → TE > 0."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    strat = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    bench = pd.Series(rng.normal(0.0005, 0.01, 252), index=idx)
    te = tracking_error(strat, bench)
    assert te > 0


# --- information_ratio ---

def test_information_ratio_identical():
    """Strategy == benchmark → IR = 0."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.001, 0.01, 252), index=idx)
    assert information_ratio(ret, ret) == 0.0


def test_information_ratio_outperformance():
    """Consistent outperformance → positive IR."""
    idx = pd.date_range("2024-01-01", periods=252, freq="D", tz="UTC")
    rng = np.random.default_rng(42)
    bench = pd.Series(rng.normal(0.0005, 0.01, 252), index=idx)
    strat = bench + 0.001  # daily excess
    ir = information_ratio(strat, bench, periods=252)
    assert ir > 0


@pytest.mark.parametrize("make", [
    lambda i: i[::-1],
    lambda i: i.append(i[:1]).sort_values(),
], ids=["unsorted", "duplicated"])
def test_infer_periods_rejects_unsorted_or_duplicated_index(make):
    """B-06 review: reversed data silently gave the 252 fallback and doubling
    every bar silently doubled the rate; both must raise instead."""
    idx = pd.date_range("2024-01-01", periods=50, freq="h", tz="UTC")
    with pytest.raises(ValueError, match="sorted index"):
        infer_periods(make(idx))


def test_effective_periods_prefers_configured_value():
    """A-02 helper: configured P if > 0, else the inferred empirical rate."""
    from engine.metrics import effective_periods

    idx = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC")
    assert effective_periods(100, idx) == 100
    assert effective_periods(0, idx) == infer_periods(idx) == 365


# ── G-07: infer_periods across calendars (property tests) ───────────
#
# Definition (B-06): periods/yr = (bars - 1) / years elapsed between the first
# and last timestamp, 1 year = 365.25 days = 8766 h. For a calendar with a
# true rate R bars/yr, a multi-year sample should give R up to endpoint
# effects of about one bar-gap over the span (so tolerances below hold for
# multi-year samples; short samples are pinned as known limits). These are
# regression guards:
# they pass on the current code (G-07 found no defect) and record the known
# limits (sub-week samples, mixed frequencies).

_HOURS_PER_YEAR = 8766.0


def _fx_24x5_hourly(weeks):
    """FX hours Sun 22:00 - Fri 21:00 UTC (120 bars/week), from Sun 2021-01-03."""
    h = pd.date_range("2021-01-03 22:00", periods=weeks * 168, freq="h", tz="UTC")
    # +2 h maps Sun 22:00 .. Fri 21:00 onto Mon 00:00 .. Fri 23:00
    return h[((h + pd.Timedelta(hours=2)).dayofweek < 5)]


def _equity_days_federal_proxy():
    """Mon-Fri minus US federal holidays, full calendar years 2021-2023.

    A proxy, not the NYSE calendar (it closes on Columbus and Veterans Day
    and keeps Good Friday). The tests compare against this sample's own
    per-year bar count, so the proxy is enough.
    """
    from pandas.tseries.holiday import USFederalHolidayCalendar

    hol = USFederalHolidayCalendar().holidays("2021-01-01", "2023-12-31")
    return pd.bdate_range("2021-01-01", "2023-12-31").difference(hol)


class TestInferPeriodsCalendars:

    @pytest.mark.parametrize("freq, expected", [
        ("D", 365), ("h", 8766), ("15min", 35064), ("5min", 105192),
        ("W-FRI", 52),
    ])
    def test_regular_24x7_grid_is_exact(self, freq, expected):
        """Every interval equal to dt: (n-1) / ((n-1) dt / yr) = yr / dt.
        D: 365.25 -> 365; h: 8766; 15min: 4 x 8766 = 35064; 5min: 12 x 8766
        = 105192; weekly: 365.25 / 7 = 52.18 -> 52."""
        idx = pd.date_range("2021-01-04", "2023-12-29", freq=freq, tz="UTC")
        assert infer_periods(idx) == expected

    def test_monthly(self):
        """108 month starts 2015-01-01 .. 2023-12-01: 107 intervals over
        3256 days -> 107 x 365.25 / 3256 = 12.003 -> 12."""
        idx = pd.date_range("2015-01-01", "2023-12-01", freq="MS", tz="UTC")
        assert len(idx) == 108
        assert infer_periods(idx) == 12

    def test_fx_24x5_hourly_three_years(self):
        """True rate 120 h/week x 365.25 / 7 = 6261.43. 156 weeks: n = 18720,
        span = 155 weeks + 119 h = 26159 h (the last weekend is outside the
        span), so 18719 x 8766 / 26159 = 6272.8 -> 6273, +0.18 %."""
        idx = _fx_24x5_hourly(156)
        assert len(idx) == 18720
        assert idx[0] == pd.Timestamp("2021-01-03 22:00", tz="UTC")       # Sunday
        assert idx[119] == pd.Timestamp("2021-01-08 21:00", tz="UTC")     # Friday
        p = infer_periods(idx)
        assert p == 6273
        assert p == pytest.approx(120 * 365.25 / 7, rel=0.005)

    def test_fx_daily_mon_fri(self):
        """Mon-Fri daily (no Sunday stub): true rate 5 x 365.25 / 7 = 260.89."""
        idx = pd.bdate_range("2021-01-04", "2023-12-29", tz="UTC")
        assert infer_periods(idx) == pytest.approx(5 * 365.25 / 7, rel=0.005)

    def test_equity_daily_with_holidays(self):
        """True rate = bars per calendar year in the sample (weekends and
        holidays excluded), averaged over the three full years. The
        empirical rate must match it within 1 %."""
        idx = _equity_days_federal_proxy()
        per_year = pd.Series(1, index=idx).groupby(idx.year).sum().mean()
        assert 245 < per_year < 256
        assert infer_periods(idx) == pytest.approx(per_year, rel=0.01)

    @pytest.mark.parametrize("bars_per_day, start_min, step_min", [
        (7, 570, 60), (78, 570, 5),
    ], ids=["1h_7_per_day", "5min_78_per_day"])
    def test_equity_intraday_scales_with_bars_per_day(
        self, bars_per_day, start_min, step_min,
    ):
        """09:30-16:00 session: k bars per trading day, so the rate is k x
        the daily rate (within 1 %; overnight gaps are inside the span)."""
        days = _equity_days_federal_proxy()
        offs = pd.to_timedelta(start_min + step_min * np.arange(bars_per_day), unit="min")
        idx = pd.DatetimeIndex((days.values[:, None] + offs.values[None, :]).ravel())
        assert infer_periods(idx) == pytest.approx(
            bars_per_day * infer_periods(days), rel=0.01)

    def test_missing_bars_give_the_observed_rate(self):
        """Drop 10 % of interior hourly bars (seed 0, endpoints kept): the
        span is unchanged, so the rate is (n - 1) / (N - 1) x 8766, i.e. the
        rate of bars actually present, not the nominal grid rate."""
        full = pd.date_range("2021-01-04", "2023-12-29", freq="h", tz="UTC")
        rng = np.random.default_rng(0)
        interior = rng.choice(np.arange(1, len(full) - 1),
                              int(0.9 * (len(full) - 2)), replace=False)
        idx = full[np.sort(np.r_[0, interior, len(full) - 1])]
        expected = (len(idx) - 1) / (len(full) - 1) * _HOURS_PER_YEAR
        assert infer_periods(idx) == round(expected)
        assert infer_periods(idx) == pytest.approx(0.9 * _HOURS_PER_YEAR, rel=0.001)

    def test_every_kth_bar_divides_the_rate(self):
        """Subsampling every k-th bar divides the rate by k (within rounding)."""
        idx = pd.date_range("2021-01-04", "2023-12-29", freq="h", tz="UTC")
        p = infer_periods(idx)
        for k in (2, 4, 24):
            assert abs(infer_periods(idx[::k]) - p / k) <= 1

    @pytest.mark.parametrize("transform", [
        lambda i: i + pd.Timedelta(days=17),
        lambda i: i.tz_convert("America/New_York"),
        lambda i: i.tz_localize(None),
        lambda i: pd.DatetimeIndex(i.tz_localize(None).astype("datetime64[s]")),
    ], ids=["shifted", "tz_converted", "tz_naive", "second_resolution"])
    def test_invariant_to_shift_timezone_and_resolution(self, transform):
        """Elapsed seconds do not depend on the start date, the timezone
        label or the datetime resolution."""
        idx = _fx_24x5_hourly(156)
        assert infer_periods(transform(idx)) == infer_periods(idx) == 6273

    def test_dst_local_hourly_index_is_real_hours(self):
        """A tz-aware New York hourly range steps 1 real hour across DST
        changes, so the rate is still 8766."""
        idx = pd.date_range("2021-01-04", "2023-12-29", freq="h",
                            tz="America/New_York")
        assert infer_periods(idx) == 8766

    def test_mixed_frequency_gives_a_blend(self):
        """Known limit: 2021 daily (365 bars) then 2022 hourly (8760 bars).
        n - 1 = 9124 over 729 d 23 h = 17519 h -> 9124 x 8766 / 17519 =
        4565.4 -> 4565: neither 365 nor 8766. Set
        BacktestConfig.periods_per_year for such data."""
        idx = pd.date_range("2021-01-01", "2021-12-31", freq="D", tz="UTC").append(
            pd.date_range("2022-01-01", "2022-12-31 23:00", freq="h", tz="UTC"))
        assert infer_periods(idx) == 4565

    @pytest.mark.parametrize("weeks, expected", [(104, 6279), (52, 6296), (13, 6401)])
    def test_short_fx_samples_overstate(self, weeks, expected):
        """Known limit: the span excludes the final weekend, so the bias is
        about 48 h over the span: n = 120 W, span = 168 W - 49 h,
        (120 W - 1) x 8766 / (168 W - 49). W = 104: 6279 (+0.3 %); W = 52:
        6296 (+0.55 %); W = 13: 1559 x 8766 / 2135 = 6401 (+2.2 %). Set
        periods_per_year for samples under about two years."""
        assert infer_periods(_fx_24x5_hourly(weeks)) == expected

    def test_fx_daily_with_sunday_stub_counts_six_bars_a_week(self):
        """Known limit (B-13): FX daily data with a Sunday-stub bar has 6
        bars a week, so the rate is 6 x 365.25 / 7 = 313.07 -> 313, 20 %
        above the 5-bar trading week (260.9)."""
        d = pd.date_range("2021-01-03", "2023-12-29", freq="D", tz="UTC")
        assert infer_periods(d[d.dayofweek != 5]) == 313

    def test_sub_week_fx_sample_overstates(self):
        """Known limit (documented): one FX week Mon 00:00 - Fri 23:00 has no
        weekend inside its span, so 119 intervals / 119 h -> 8766, 40 %
        above the true 6261.4."""
        h = pd.date_range("2022-03-07", periods=120, freq="h", tz="UTC")
        assert infer_periods(h) == 8766


# ── C-03: target downside deviation ──────────────────────────────────

def test_sortino_closed_form():
    """Returns 0.02, -0.01, 0.03, -0.02, MAR 0: downside deviation =
    sqrt(mean(min(r, 0)^2)) over ALL 4 observations = sqrt((0.01^2 +
    0.02^2) / 4) = 0.0111803...; mean 0.005; Sortino = 0.005 / 0.0111803 *
    sqrt(252) = 7.0993... (old: std of the 2 negative returns -> 11.225)."""
    r = pd.Series([0.02, -0.01, 0.03, -0.02], index=pd.date_range("2020", periods=4, freq="D"))
    dd = np.sqrt((0.01 ** 2 + 0.02 ** 2) / 4)
    assert sortino(r, periods=252) == pytest.approx(0.005 / dd * np.sqrt(252), rel=1e-12)


def test_sortino_mar_is_the_per_period_risk_free_rate():
    r = pd.Series([0.02, -0.01, 0.03, -0.02], index=pd.date_range("2020", periods=4, freq="D"))
    mar = 0.0252 / 252
    ex = r.values - mar
    dd = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    assert sortino(r, risk_free=0.0252, periods=252) == pytest.approx(
        ex.mean() / dd * np.sqrt(252), rel=1e-12)



def test_sortino_skips_nan_like_sharpe():
    """A NaN return is skipped (as in sharpe), not propagated to 0.0."""
    idx = pd.date_range("2020", periods=5, freq="D")
    r = pd.Series([0.02, np.nan, -0.01, 0.03, -0.02], index=idx)
    clean = pd.Series([0.02, -0.01, 0.03, -0.02], index=idx.delete(1))
    assert sortino(r, periods=252) == pytest.approx(sortino(clean, periods=252), rel=1e-12)
