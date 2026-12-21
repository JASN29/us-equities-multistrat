"""Unit tests for crypto exclusion guards, fee/financing accounting, excess Sharpe, DSR, and CPCV."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from equities_multistrat.data_loader import (
    ALL_UNIVERSE_47,
    EquityPanel,
    assert_no_crypto_symbols,
    load_parquet_panel,
)
from equities_multistrat.evaluation import (
    EULER_MASCHERONI,
    compute_dsr,
    compute_purged_cpcv_pbo,
    evaluate_performance,
)
from equities_multistrat.portfolio import (
    apply_cusum_breaker,
    build_equal_weight_portfolio,
    build_vol_targeted_portfolio,
)
from equities_multistrat.sleeves import (
    CrossSectionalPooledMetaSelector,
    SleeveBacktestResult,
    _run_sleeve_arrays,
)


@pytest.mark.parametrize(
    "bad_symbol",
    [
        "BTC-USD",
        "BTC_USD",
        "BTCUSD",
        "ETH-USD",
        "ETH_USD",
        "ETHUSD",
        "SOL-USD",
        "SOLUSDT",
        "DOGE-USD",
        "XRP-USDT",
        "BTC-PERP",
        "BTC",
        "eth",
    ],
)
def test_assert_no_crypto_symbols_rejects_crypto(bad_symbol: str) -> None:
    with pytest.raises(ValueError, match="strictly prohibited"):
        assert_no_crypto_symbols(["SPY", bad_symbol, "AAPL"])


def test_assert_no_crypto_symbols_accepts_equities() -> None:
    assert_no_crypto_symbols(ALL_UNIVERSE_47)


def test_frozen_parquet_integrity_and_no_crypto() -> None:
    parquet_path = Path(__file__).resolve().parents[1] / "data" / "us_equities_etfs_2015_2026.parquet"
    panel = load_parquet_panel(parquet_path)
    assert len(panel.tickers) == 47
    assert set(panel.tickers) == set(ALL_UNIVERSE_47)
    assert_no_crypto_symbols(panel.tickers)
    assert panel.n_bars >= 2500
    assert str(panel.dates[0].date()).startswith("2015-")
    assert str(panel.dates[-1].date()).startswith("2026-")


class _FixedWeightDummySleeve:
    """Test double returning constant weights after bar 0 to isolate exact cash/margin/borrow math."""

    sleeve_id = "dummy_fixed"

    def __init__(self, symbols: tuple[str, ...], target_weights: dict[str, float]) -> None:
        self.symbols = symbols
        self._target = target_weights

    def reset(self) -> None:
        pass

    def step(self, bar: object) -> dict[str, float]:
        return dict(self._target)


def test_margin_short_borrow_and_bil_cash_accounting() -> None:
    n = 10
    dates = pd.bdate_range("2023-01-02", periods=n)
    bil_daily = 0.05 / 252.0
    closes = {"AAA": np.full(n, 100.0), "BBB": np.full(n, 100.0)}
    bil_arr = np.full(n, bil_daily)

    # Case 1: Under-invested long (0.40 gross) -> 0.60 idle cash earns BIL, zero financing
    res_cash = _run_sleeve_arrays(
        sleeve=_FixedWeightDummySleeve(("AAA", "BBB"), {"AAA": 0.40, "BBB": 0.0}),  # type: ignore[arg-type]
        dates=dates,
        closes=closes,
        opens=None,
        highs=None,
        lows=None,
        bil_returns=bil_arr,
        spy_closes=None,
        eval_start=None,
        fill_mode="close_to_close",
        cost_bps=0.0,
        margin_spread_ann_bps=150.0,
        short_borrow_ann_bps=50.0,
    )
    assert math.isclose(float(res_cash.cash_carry_returns[-1]), 0.60 * bil_daily, rel_tol=1e-12)
    assert math.isclose(float(res_cash.financing_returns[-1]), 0.0, abs_tol=1e-15)
    np.testing.assert_allclose(
        res_cash.net_returns,
        res_cash.asset_returns
        + res_cash.cash_carry_returns
        - res_cash.trading_fee_returns
        - res_cash.financing_returns,
        atol=1e-15,
    )

    # Case 2: Levered long-short (1.20 long, -0.25 short -> gross 1.45, borrowed 0.45, short 0.25)
    res_lev = _run_sleeve_arrays(
        sleeve=_FixedWeightDummySleeve(("AAA", "BBB"), {"AAA": 1.20, "BBB": -0.25}),  # type: ignore[arg-type]
        dates=dates,
        closes=closes,
        opens=None,
        highs=None,
        lows=None,
        bil_returns=bil_arr,
        spy_closes=None,
        eval_start=None,
        fill_mode="close_to_close",
        cost_bps=10.0,
        margin_spread_ann_bps=150.0,
        short_borrow_ann_bps=50.0,
    )
    expected_margin = 0.45 * (bil_daily + (0.015 / 252.0))
    expected_borrow = 0.25 * (0.005 / 252.0)
    assert math.isclose(float(res_lev.cash_carry_returns[-1]), 0.0, abs_tol=1e-15)
    assert math.isclose(
        float(res_lev.financing_returns[-1]), expected_margin + expected_borrow, rel_tol=1e-12
    )
    # Initial rebalance on bar 0 pays turnover 1.45 * 10 bps
    assert math.isclose(float(res_lev.trading_fee_returns[0]), 1.45 * 0.001, rel_tol=1e-12)
    assert math.isclose(float(res_lev.trading_fee_returns[-1]), 0.0, abs_tol=1e-15)
    np.testing.assert_allclose(
        res_lev.net_returns,
        res_lev.asset_returns
        + res_lev.cash_carry_returns
        - res_lev.trading_fee_returns
        - res_lev.financing_returns,
        atol=1e-15,
    )


def test_excess_sharpe_over_bil_identity() -> None:
    n = 504
    dates = pd.bdate_range("2022-01-03", periods=n)
    bil = np.full(n, 0.045 / 252.0, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)
    bil_res = SleeveBacktestResult(
        name="all_bil",
        dates=dates,
        symbols=("BIL",),
        weights=np.ones((n, 1)),
        net_returns=bil,
        gross_returns=bil,
        asset_returns=bil,
        cash_carry_returns=zeros,
        trading_fee_returns=zeros,
        financing_returns=zeros,
        long_returns=bil,
        short_returns=zeros,
        gross_exposure=np.ones(n),
        net_exposure=np.ones(n),
        short_exposure=zeros,
        turnover=zeros,
        bil_returns=bil,
    )
    m_bil = evaluate_performance(bil_res, n_trials_dsr=30)
    assert m_bil["excess_sharpe"] == 0.0
    assert m_bil["excess_cagr_pct"] == 0.0
    assert m_bil["dsr"] < 0.50

    rng = np.random.default_rng(7)
    alpha_noise = rng.normal(0.0005, 0.01, size=n)
    strat_r = bil + alpha_noise
    strat_res = SleeveBacktestResult(
        name="bil_plus_alpha",
        dates=dates,
        symbols=("A",),
        weights=np.ones((n, 1)),
        net_returns=strat_r,
        gross_returns=strat_r,
        asset_returns=strat_r,
        cash_carry_returns=zeros,
        trading_fee_returns=zeros,
        financing_returns=zeros,
        long_returns=strat_r,
        short_returns=zeros,
        gross_exposure=np.ones(n),
        net_exposure=np.ones(n),
        short_exposure=zeros,
        turnover=zeros,
        bil_returns=bil,
    )
    expected_sr = float(np.mean(alpha_noise) / np.std(alpha_noise, ddof=1) * math.sqrt(252.0))
    m_strat = evaluate_performance(strat_res, n_trials_dsr=30)
    assert math.isclose(float(m_strat["excess_sharpe"]), expected_sr, abs_tol=1e-3)


def test_exact_dsr_monotonicity_and_formula() -> None:
    rng = np.random.default_rng(123)
    ex = rng.normal(0.00045, 0.008, size=2520)

    d30 = compute_dsr(ex, n_trials=30)
    d10 = compute_dsr(ex, n_trials=10)
    d2 = compute_dsr(ex, n_trials=2)
    d1 = compute_dsr(ex, n_trials=1)
    assert d30["dsr"] < d10["dsr"] < d2["dsr"] < d1["dsr"]
    assert math.isclose(d1["dsr_pct"], d1["psr_zero_pct"], abs_tol=1e-6)
    assert d1["sr_benchmark_daily"] == 0.0
    assert d1["sr_benchmark_ann"] == 0.0
    with pytest.raises(ValueError, match="n_trials"):
        compute_dsr(ex, n_trials=0)

    # Verify exact closed-form equation manually
    n = ex.size
    sr = float(np.mean(ex) / np.std(ex, ddof=1))
    z = (ex - np.mean(ex)) / np.std(ex, ddof=1)
    g3 = float(np.mean(z**3))
    g4 = float(np.mean(z**4))
    sr0 = math.sqrt(1.0 / (n - 1)) * (
        (1.0 - EULER_MASCHERONI) * float(norm.ppf(1.0 - 1.0 / 30.0))
        + EULER_MASCHERONI * float(norm.ppf(1.0 - 1.0 / (30.0 * math.e)))
    )
    denom = math.sqrt(1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr**2)
    expected_dsr = float(norm.cdf((sr - sr0) * math.sqrt(n - 1) / denom))
    assert math.isclose(d30["dsr"], expected_dsr, abs_tol=1e-5)


def test_unified_portfolio_cash_and_margin_accounting() -> None:
    """Ensure combiners never charge phantom margin interest when actual gross <= 1.0x."""
    n = 60
    dates = pd.bdate_range("2023-01-02", periods=n)
    bil_daily = 0.05 / 252.0
    bil_arr = np.full(n, bil_daily, dtype=np.float64)
    closes_flat = {"AAA": np.full(n, 100.0), "BBB": np.full(n, 100.0)}

    # Pod A: 1.30x levered long-short (1.10 long, -0.20 short)
    pod_a = _run_sleeve_arrays(
        sleeve=_FixedWeightDummySleeve(("AAA", "BBB"), {"AAA": 1.10, "BBB": -0.20}),  # type: ignore[arg-type]
        dates=dates,
        closes=closes_flat,
        opens=None,
        highs=None,
        lows=None,
        bil_returns=bil_arr,
        spy_closes=None,
        eval_start=None,
        fill_mode="close_to_close",
        cost_bps=0.0,
        margin_spread_ann_bps=150.0,
        short_borrow_ann_bps=50.0,
    )
    # Pod B: 0.30x under-invested long (0.70x idle cash in BIL)
    pod_b = _run_sleeve_arrays(
        sleeve=_FixedWeightDummySleeve(("AAA", "BBB"), {"AAA": 0.30, "BBB": 0.0}),  # type: ignore[arg-type]
        dates=dates,
        closes=closes_flat,
        opens=None,
        highs=None,
        lows=None,
        bil_returns=bil_arr,
        spy_closes=None,
        eval_start=None,
        fill_mode="close_to_close",
        cost_bps=0.0,
        margin_spread_ann_bps=150.0,
        short_borrow_ann_bps=50.0,
    )

    def _assert_unified_identity(res: SleeveBacktestResult) -> None:
        g = res.gross_exposure
        s = res.short_exposure
        expected_cash = np.maximum(0.0, 1.0 - g) * bil_arr
        expected_fin = (
            np.maximum(0.0, g - 1.0) * (np.maximum(bil_arr, 0.0) + 0.015 / 252.0)
            + s * (0.005 / 252.0)
        )
        np.testing.assert_allclose(res.cash_carry_returns, expected_cash, atol=1e-14)
        np.testing.assert_allclose(res.financing_returns, expected_fin, atol=1e-14)
        np.testing.assert_allclose(res.long_returns + res.short_returns, res.gross_returns, atol=1e-14)
        np.testing.assert_allclose(
            res.net_returns,
            res.gross_returns - res.trading_fee_returns - res.financing_returns,
            atol=1e-14,
        )

    # 1. Equal-weight blend of 1.30x and 0.30x -> 0.80x gross -> ZERO margin interest, 0.20x BIL
    eq = build_equal_weight_portfolio(
        [pod_a, pod_b], margin_spread_ann_bps=150.0, short_borrow_ann_bps=50.0
    )
    _assert_unified_identity(eq)
    assert math.isclose(float(eq.gross_exposure[-1]), 0.80, abs_tol=1e-12)
    assert math.isclose(float(eq.cash_carry_returns[-1]), 0.20 * bil_daily, rel_tol=1e-12)
    assert math.isclose(float(eq.financing_returns[-1]), 0.10 * (0.005 / 252.0), rel_tol=1e-12)

    # 2. Vol-targeted combiner with low-vol cash-heavy pod scaled up to 1.30x -> gross = 0.39x < 1.0x
    vt_cash = build_vol_targeted_portfolio(
        [pod_b],
        target_ann_vol=0.20,
        max_leverage=1.30,
        margin_spread_ann_bps=150.0,
        short_borrow_ann_bps=50.0,
        rebal_cost_bps=0.0,
    )
    _assert_unified_identity(vt_cash)
    assert float(vt_cash.metadata["avg_vol_scale"]) > 1.05  # type: ignore[arg-type,index]
    assert np.all(vt_cash.gross_exposure < 0.50)
    # Zero margin interest despite vol scale > 1.0!
    np.testing.assert_allclose(vt_cash.financing_returns, 0.0, atol=1e-15)

    # 3. CUSUM breaker scaling down levered pod A after losses -> exact unified cash/margin
    neg_asset = pod_a.asset_returns.copy()
    neg_asset[16:30] = -0.025
    stressed_a = SleeveBacktestResult(
        name=pod_a.name,
        dates=pod_a.dates,
        symbols=pod_a.symbols,
        weights=pod_a.weights,
        net_returns=neg_asset + pod_a.cash_carry_returns - pod_a.financing_returns,
        gross_returns=neg_asset + pod_a.cash_carry_returns,
        asset_returns=neg_asset,
        cash_carry_returns=pod_a.cash_carry_returns,
        trading_fee_returns=pod_a.trading_fee_returns,
        financing_returns=pod_a.financing_returns,
        long_returns=neg_asset + pod_a.cash_carry_returns,
        short_returns=np.zeros(n),
        gross_exposure=pod_a.gross_exposure,
        net_exposure=pod_a.net_exposure,
        short_exposure=pod_a.short_exposure,
        turnover=pod_a.turnover,
        bil_returns=bil_arr,
    )
    cusum_a = apply_cusum_breaker(
        stressed_a,
        h_warn=1.5,
        h_alarm=2.5,
        alarm_scale=0.25,
        margin_spread_ann_bps=150.0,
        short_borrow_ann_bps=50.0,
        rebal_cost_bps=0.0,
    )
    _assert_unified_identity(cusum_a)
    assert int(cusum_a.metadata["cusum_alarm_days"]) > 0  # type: ignore[arg-type,index]


def test_purged_cpcv_pbo_noise_matrix() -> None:
    rng = np.random.default_rng(99)
    mat = rng.normal(0.0, 0.01, size=(600, 10))
    cpcv = compute_purged_cpcv_pbo(mat, n_groups=6, k_test=2, purge_days=15, embargo_days=5)
    assert cpcv["n_splits"] == 15
    assert 0.0 <= cpcv["pbo"] <= 1.0
    assert 0.10 <= cpcv["pbo"] <= 0.90


def test_cs_meta_exclude_symbols() -> None:
    dates = pd.bdate_range("2020-01-02", periods=60)
    syms = ("SPY", "BIL", "NVDA", "AVGO", "LLY", "META", "JPM", "XOM")
    close = {s: np.linspace(100.0, 120.0, 60) for s in syms}
    panel = EquityPanel(
        dates=dates, tickers=syms, open=close, high=close, low=close, close=close, volume=close
    )
    excluded = ("NVDA", "AVGO", "LLY", "META")
    res = CrossSectionalPooledMetaSelector(
        symbols=("NVDA", "AVGO", "LLY", "META", "JPM", "XOM"),
        exclude_symbols=excluded,
    ).run_backtest(panel)
    assert set(res.symbols) == {"JPM", "XOM"}
    for s in excluded:
        assert s not in res.symbols
