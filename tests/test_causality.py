"""AST causality audit and prefix-invariance lookahead tests across all sleeves & combiners."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from equities_multistrat.data_loader import EquityPanel
from equities_multistrat.portfolio import apply_cusum_breaker, build_vol_targeted_portfolio
from equities_multistrat.sleeves import (
    CrossSectionalPooledMetaSelector,
    DualMomentumSleeve,
    IBSRSI2Sleeve,
)


def _make_synthetic_panel(n_bars: int = 420, *, seed: int = 42) -> EquityPanel:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_bars)
    tickers = (
        "SPY",
        "BIL",
        "QQQ",
        "IWM",
        "DIA",
        "TLT",
        "GLD",
        "AAPL",
        "MSFT",
        "NVDA",
        "JPM",
        "XOM",
        "JNJ",
        "COST",
    )
    open_m: dict[str, np.ndarray] = {}
    high_m: dict[str, np.ndarray] = {}
    low_m: dict[str, np.ndarray] = {}
    close_m: dict[str, np.ndarray] = {}
    vol_m: dict[str, np.ndarray] = {}

    for sym in tickers:
        if sym == "BIL":
            rets = np.full(n_bars, 0.04 / 252.0, dtype=np.float64)
            close = 90.0 * np.cumprod(1.0 + rets)
            op = close * (1.0 - 0.0001)
            hi = close * 1.0002
            lo = op * 0.9999
        else:
            rets = rng.normal(0.0005, 0.015, size=n_bars)
            close = 100.0 * np.cumprod(1.0 + rets)
            op = close * (1.0 + rng.normal(0.0, 0.003, size=n_bars))
            hi = np.maximum(op, close) * (1.0 + rng.uniform(0.001, 0.012, size=n_bars))
            lo = np.minimum(op, close) * (1.0 - rng.uniform(0.001, 0.012, size=n_bars))
        open_m[sym] = op
        high_m[sym] = hi
        low_m[sym] = lo
        close_m[sym] = close
        vol_m[sym] = rng.uniform(1e6, 5e6, size=n_bars)

    return EquityPanel(
        dates=dates,
        tickers=tickers,
        open=open_m,
        high=high_m,
        low=low_m,
        close=close_m,
        volume=vol_m,
    )


def _shock_future_bars(panel: EquityPanel, cutoff_idx: int, multiplier: float = 5.0) -> EquityPanel:
    """Create a copy where every bar strictly after ``cutoff_idx`` is wildly perturbed."""
    open_m, high_m, low_m, close_m, vol_m = {}, {}, {}, {}, {}
    for sym in panel.tickers:
        op = panel.open[sym].copy()
        hi = panel.high[sym].copy()
        lo = panel.low[sym].copy()
        cl = panel.close[sym].copy()
        vl = panel.volume[sym].copy()
        if sym != "BIL":
            op[cutoff_idx + 1 :] *= multiplier
            hi[cutoff_idx + 1 :] *= multiplier
            lo[cutoff_idx + 1 :] *= multiplier
            cl[cutoff_idx + 1 :] *= multiplier
        open_m[sym] = op
        high_m[sym] = hi
        low_m[sym] = lo
        close_m[sym] = cl
        vol_m[sym] = vl
    return EquityPanel(
        dates=panel.dates,
        tickers=panel.tickers,
        open=open_m,
        high=high_m,
        low=low_m,
        close=close_m,
        volume=vol_m,
    )


def test_ast_zero_bfill_or_interpolate_in_src() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src"
    py_files = sorted(src_root.rglob("*.py"))
    assert py_files, "Expected source files under src/"

    forbidden_attrs = {"bfill", "backfill", "interpolate"}
    violations: list[str] = []

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                violations.append(f"{path.name}:{node.lineno} forbidden attribute .{node.attr}()")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "fillna":
                for kw in node.keywords:
                    if (
                        kw.arg == "method"
                        and isinstance(kw.value, ast.Constant)
                        and str(kw.value.value).lower() in {"bfill", "backfill"}
                    ):
                        violations.append(f"{path.name}:{node.lineno} forbidden fillna(method=bfill)")

    assert not violations, f"Causality AST violations found: {violations}"


def test_dual_momentum_prefix_invariance() -> None:
    panel = _make_synthetic_panel(360)
    cutoff = 260
    shocked = _shock_future_bars(panel, cutoff, multiplier=8.0)
    syms = ("SPY", "QQQ", "IWM", "TLT", "GLD")

    r1 = DualMomentumSleeve(symbols=syms).run_backtest(panel)
    r2 = DualMomentumSleeve(symbols=syms).run_backtest(shocked)

    np.testing.assert_allclose(r1.weights[: cutoff + 1], r2.weights[: cutoff + 1], atol=1e-12)
    np.testing.assert_allclose(r1.net_returns[: cutoff + 1], r2.net_returns[: cutoff + 1], atol=1e-12)


def test_ibs_rsi2_prefix_invariance_both_fill_modes() -> None:
    panel = _make_synthetic_panel(360)
    cutoff = 260
    shocked = _shock_future_bars(panel, cutoff, multiplier=8.0)
    syms = ("SPY", "QQQ", "IWM", "DIA", "TLT", "GLD")

    for mode in ("close_to_close", "next_open"):
        r1 = IBSRSI2Sleeve(symbols=syms).run_backtest(panel, fill_mode=mode)  # type: ignore[arg-type]
        r2 = IBSRSI2Sleeve(symbols=syms).run_backtest(shocked, fill_mode=mode)  # type: ignore[arg-type]
        np.testing.assert_allclose(r1.weights[: cutoff + 1], r2.weights[: cutoff + 1], atol=1e-12)
        np.testing.assert_allclose(r1.net_returns[: cutoff + 1], r2.net_returns[: cutoff + 1], atol=1e-12)


def test_cs_pooled_meta_prefix_invariance() -> None:
    panel = _make_synthetic_panel(420)
    cutoff = 330
    shocked = _shock_future_bars(panel, cutoff, multiplier=6.0)
    stocks = ("AAPL", "MSFT", "NVDA", "JPM", "XOM", "JNJ", "COST")
    sec_map = {
        "AAPL": "MEGA_TECH",
        "MSFT": "MEGA_TECH",
        "NVDA": "SEMIS",
        "JPM": "FINANCIALS",
        "XOM": "ENERGY",
        "JNJ": "HEALTHCARE",
        "COST": "CONSUMER_IND",
    }

    r1 = CrossSectionalPooledMetaSelector(
        symbols=stocks, sector_map=sec_map, top_k=3, rebal_days=5, refit_every_days=20
    ).run_backtest(panel)
    r2 = CrossSectionalPooledMetaSelector(
        symbols=stocks, sector_map=sec_map, top_k=3, rebal_days=5, refit_every_days=20
    ).run_backtest(shocked)

    np.testing.assert_allclose(r1.weights[: cutoff + 1], r2.weights[: cutoff + 1], atol=1e-12)
    np.testing.assert_allclose(r1.net_returns[: cutoff + 1], r2.net_returns[: cutoff + 1], atol=1e-12)


def test_cusum_and_vol_target_combiner_prefix_invariance() -> None:
    panel = _make_synthetic_panel(380)
    cutoff = 290
    shocked = _shock_future_bars(panel, cutoff, multiplier=0.2)

    p1 = DualMomentumSleeve(symbols=("SPY", "QQQ", "TLT", "GLD")).run_backtest(panel)
    p2 = IBSRSI2Sleeve(symbols=("SPY", "QQQ", "DIA", "TLT", "GLD")).run_backtest(panel)
    q1 = DualMomentumSleeve(symbols=("SPY", "QQQ", "TLT", "GLD")).run_backtest(shocked)
    q2 = IBSRSI2Sleeve(symbols=("SPY", "QQQ", "DIA", "TLT", "GLD")).run_backtest(shocked)

    c1 = [apply_cusum_breaker(p, h_warn=1.5, h_alarm=2.5) for p in (p1, p2)]
    c2 = [apply_cusum_breaker(q, h_warn=1.5, h_alarm=2.5) for q in (q1, q2)]

    for a, b in zip(c1, c2, strict=True):
        np.testing.assert_allclose(a.net_returns[: cutoff + 1], b.net_returns[: cutoff + 1], atol=1e-12)
        np.testing.assert_allclose(a.gross_exposure[: cutoff + 1], b.gross_exposure[: cutoff + 1], atol=1e-12)

    vt1 = build_vol_targeted_portfolio(c1, target_ann_vol=0.06, max_leverage=1.30)
    vt2 = build_vol_targeted_portfolio(c2, target_ann_vol=0.06, max_leverage=1.30)
    assert float(vt1.metadata["max_vol_scale"]) > 1.05  # type: ignore[arg-type,index]
    assert float(vt1.metadata["min_vol_scale"]) < 0.99  # type: ignore[arg-type,index]
    assert any(
        int(c.metadata["cusum_alarm_days"]) > 0 or int(c.metadata["cusum_warn_days"]) > 0
        for c in c1
    )  # type: ignore[arg-type,index]
    np.testing.assert_allclose(vt1.net_returns[: cutoff + 1], vt2.net_returns[: cutoff + 1], atol=1e-12)
    np.testing.assert_allclose(vt1.weights[: cutoff + 1], vt2.weights[: cutoff + 1], atol=1e-12)
