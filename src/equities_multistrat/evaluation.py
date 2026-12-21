"""Institutional evaluation metrics: Excess Sharpe over BIL, exact DSR, and Purged CPCV / PBO."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from equities_multistrat.data_loader import (
    BENCHMARK_TICKER,
    CASH_TICKER,
    EquityPanel,
    FillMode,
    Float64Array,
)
from equities_multistrat.sleeves import SleeveBacktestResult

EULER_MASCHERONI = 0.5772156649015329


def _daily_sharpe(returns: Float64Array) -> float:
    if returns.size < 2:
        return 0.0
    sd = float(np.std(returns, ddof=1))
    if not math.isfinite(sd) or sd <= 1e-12:
        return 0.0
    return float(np.mean(returns) / sd)


def _ann_sharpe(returns: Float64Array) -> float:
    return _daily_sharpe(returns) * math.sqrt(252.0)


def _compute_drawdown_series(returns: Float64Array) -> tuple[Float64Array, Float64Array, int]:
    """Return equity curve (length T), drawdown % series (length T, <=0), and max underwater days."""
    r = np.nan_to_num(returns, nan=0.0)
    eq = np.cumprod(1.0 + r)
    eq_with_start = np.concatenate(([1.0], eq))
    peaks = np.maximum.accumulate(eq_with_start)
    dd_full = (eq_with_start / np.maximum(peaks, 1e-12) - 1.0) * 100.0

    max_days = 0
    cur_days = 0
    for d_val in dd_full[1:]:
        if d_val < -1e-4:
            cur_days += 1
            if cur_days > max_days:
                max_days = cur_days
        else:
            cur_days = 0
    return eq, np.asarray(dd_full[1:], dtype=np.float64), max_days


def compute_dsr(
    excess_returns: Float64Array,
    *,
    n_trials: int = 30,
    sr_variance_daily: float | None = None,
) -> dict[str, float]:
    """Exact Bailey-Lopez de Prado Deflated Sharpe Ratio (DSR) with zero arbitrary discount.

    Computes:
        SR_0 = sqrt(V[{SR_k}]) * ((1 - gamma) * Phi^-1(1 - 1/K) + gamma * Phi^-1(1 - 1/(K * e)))
        DSR  = Phi( (SR_hat - SR_0) * sqrt(T - 1) / sqrt(1 - g3 * SR_hat + ((g4 - 1) / 4) * SR_hat^2) )

    where ``g3`` is sample skewness, ``g4`` is Pearson (non-excess) kurtosis, ``gamma`` is the
    Euler-Mascheroni constant, and ``V[{SR_k}] = 1 / (T - 1)`` under the theoretical null when
    cross-trial variance is not supplied directly.
    """
    r = np.asarray(np.nan_to_num(excess_returns, nan=0.0), dtype=np.float64)
    n = r.size
    k = int(n_trials)
    if k < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if n < 10:
        return {
            "dsr": 0.0,
            "dsr_pct": 0.0,
            "psr_zero_pct": 0.0,
            "sr_daily": 0.0,
            "sr_benchmark_daily": 0.0,
            "sr_benchmark_ann": 0.0,
            "skewness": 0.0,
            "kurtosis_pearson": 3.0,
            "z_stat": 0.0,
        }

    mean_r = float(np.mean(r))
    sd_r = float(np.std(r, ddof=1))
    if sd_r <= 1e-12:
        return {
            "dsr": 0.0,
            "dsr_pct": 0.0,
            "psr_zero_pct": 0.0,
            "sr_daily": 0.0,
            "sr_benchmark_daily": 0.0,
            "sr_benchmark_ann": 0.0,
            "skewness": 0.0,
            "kurtosis_pearson": 3.0,
            "z_stat": 0.0,
        }

    sr_daily = mean_r / sd_r
    z_std = (r - mean_r) / sd_r
    skew = float(np.mean(z_std**3))
    kurt_pearson = float(np.mean(z_std**4))

    if k == 1:
        # Single un-searched trial: DSR reduces identically to PSR(0).
        sr_bench_daily = 0.0
    else:
        var_sr = float(sr_variance_daily) if sr_variance_daily is not None else (1.0 / float(n - 1))
        var_sr = max(var_sr, 1e-12)
        z_k1 = float(norm.ppf(1.0 - 1.0 / float(k)))
        z_k2 = float(norm.ppf(1.0 - 1.0 / (float(k) * math.e)))
        sr_bench_daily = math.sqrt(var_sr) * (
            (1.0 - EULER_MASCHERONI) * z_k1 + EULER_MASCHERONI * z_k2
        )

    denom_sq = 1.0 - skew * sr_daily + ((kurt_pearson - 1.0) / 4.0) * (sr_daily * sr_daily)
    denom = math.sqrt(max(denom_sq, 1e-8))
    scale = math.sqrt(float(n - 1))

    z_dsr = ((sr_daily - sr_bench_daily) * scale) / denom
    z_psr0 = (sr_daily * scale) / denom
    dsr_val = float(norm.cdf(z_dsr))
    psr0_val = float(norm.cdf(z_psr0))

    return {
        "dsr": round(dsr_val, 6),
        "dsr_pct": round(dsr_val * 100.0, 2),
        "psr_zero_pct": round(psr0_val * 100.0, 2),
        "sr_daily": round(sr_daily, 6),
        "sr_benchmark_daily": round(sr_bench_daily, 6),
        "sr_benchmark_ann": round(sr_bench_daily * math.sqrt(252.0), 4),
        "skewness": round(skew, 4),
        "kurtosis_pearson": round(kurt_pearson, 4),
        "z_stat": round(z_dsr, 4),
    }


def compute_purged_cpcv_pbo(
    excess_returns_matrix: Float64Array,
    *,
    n_groups: int = 6,
    k_test: int = 2,
    purge_days: int = 15,
    embargo_days: int = 5,
) -> dict[str, Any]:
    """Purged Combinatorial Cross-Validation (CPCV) & Local Probability of Backtest Overfitting (PBO).

    Implements CSCV/PBO (Bailey, Borwein, Lopez de Prado & Zhu, 2017) with purging and
    embargo gaps around every test-block boundary.

    Parameters
    ----------
    excess_returns_matrix:
        2-D array of shape ``(T, N_configs)`` containing daily excess returns over ``BIL``.
    """
    mat = np.asarray(excess_returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("excess_returns_matrix must have shape (T, N_configs >= 2)")
    n_t, n_cfg = mat.shape
    if n_groups < 3 or k_test < 1 or k_test >= n_groups:
        raise ValueError("Invalid CPCV group configuration")
    if n_t < n_groups * 20:
        raise ValueError("Insufficient observations for requested CPCV split count")

    # Partition [0, n_t) into n_groups contiguous blocks
    boundaries = np.linspace(0, n_t, n_groups + 1, dtype=int)
    blocks = [(int(boundaries[i]), int(boundaries[i + 1])) for i in range(n_groups)]

    logits: list[float] = []
    oos_selected_sharpes: list[float] = []
    is_selected_sharpes: list[float] = []
    selected_indices: list[int] = []

    for test_combo in itertools.combinations(range(n_groups), k_test):
        test_set = set(test_combo)
        test_mask = np.zeros(n_t, dtype=bool)
        train_mask = np.ones(n_t, dtype=bool)

        for g in test_combo:
            lo, hi = blocks[g]
            test_mask[lo:hi] = True
            p_lo = max(0, lo - int(purge_days))
            e_hi = min(n_t, hi + int(embargo_days))
            train_mask[p_lo:e_hi] = False

        # Sanity: ensure no test block leaked into train
        train_mask[test_mask] = False
        if int(np.sum(train_mask)) < 20 or int(np.sum(test_mask)) < 20:
            continue

        is_slice = mat[train_mask]
        oos_slice = mat[test_mask]

        is_srs = np.array([_ann_sharpe(is_slice[:, j]) for j in range(n_cfg)], dtype=np.float64)
        oos_srs = np.array([_ann_sharpe(oos_slice[:, j]) for j in range(n_cfg)], dtype=np.float64)

        best_j = int(np.argmax(is_srs))
        ranks = rankdata(oos_srs, method="average")
        omega = float(ranks[best_j]) / float(n_cfg + 1)
        omega = float(np.clip(omega, 1e-6, 1.0 - 1e-6))
        logit = math.log(omega / (1.0 - omega))

        logits.append(logit)
        is_selected_sharpes.append(float(is_srs[best_j]))
        oos_selected_sharpes.append(float(oos_srs[best_j]))
        selected_indices.append(best_j)
        _ = test_set  # explicit readability

    if not logits:
        raise ValueError("No valid CPCV splits produced")

    logit_arr = np.asarray(logits, dtype=np.float64)
    oos_arr = np.asarray(oos_selected_sharpes, dtype=np.float64)
    is_arr = np.asarray(is_selected_sharpes, dtype=np.float64)
    pbo = float(np.mean(logit_arr <= 0.0))

    # Degradation slope: OLS of OOS Sharpe on IS Sharpe across splits
    degradation_slope = 0.0
    if is_arr.size >= 3 and float(np.var(is_arr, ddof=1)) > 1e-10:
        cov_mat = np.cov(oos_arr, is_arr, ddof=1)
        degradation_slope = float(cov_mat[0, 1] / float(np.var(is_arr, ddof=1)))

    return {
        "n_groups": n_groups,
        "k_test": k_test,
        "n_splits": int(logit_arr.size),
        "n_configs": n_cfg,
        "purge_days": int(purge_days),
        "embargo_days": int(embargo_days),
        "pbo": round(pbo, 4),
        "pbo_pct": round(pbo * 100.0, 2),
        "median_logit": round(float(np.median(logit_arr)), 4),
        "is_sharpe_mean": round(float(np.mean(is_arr)), 4),
        "oos_sharpe_mean": round(float(np.mean(oos_arr)), 4),
        "oos_sharpe_median": round(float(np.median(oos_arr)), 4),
        "oos_sharpe_min": round(float(np.min(oos_arr)), 4),
        "oos_sharpe_max": round(float(np.max(oos_arr)), 4),
        "degradation_slope": round(degradation_slope, 4),
        "selected_indices": selected_indices,
        "oos_sharpes": [round(float(x), 4) for x in oos_arr],
        "is_sharpes": [round(float(x), 4) for x in is_arr],
        "logits": [round(float(x), 4) for x in logit_arr],
    }


def slice_result_by_date(
    result: SleeveBacktestResult,
    start: str,
    end: str,
) -> SleeveBacktestResult:
    """Slice a ``SleeveBacktestResult`` inclusively to ``[start, end]``."""
    mask = np.asarray(
        (result.dates >= pd.Timestamp(start)) & (result.dates <= pd.Timestamp(end)),
        dtype=bool,
    )
    return SleeveBacktestResult(
        name=result.name,
        dates=result.dates[mask],
        symbols=result.symbols,
        weights=result.weights[mask],
        net_returns=result.net_returns[mask],
        gross_returns=result.gross_returns[mask],
        asset_returns=result.asset_returns[mask],
        cash_carry_returns=result.cash_carry_returns[mask],
        trading_fee_returns=result.trading_fee_returns[mask],
        financing_returns=result.financing_returns[mask],
        long_returns=result.long_returns[mask],
        short_returns=result.short_returns[mask],
        gross_exposure=result.gross_exposure[mask],
        net_exposure=result.net_exposure[mask],
        short_exposure=result.short_exposure[mask],
        turnover=result.turnover[mask],
        bil_returns=result.bil_returns[mask],
        fill_mode=result.fill_mode,
        metadata=result.metadata,
    )


def evaluate_performance(
    result: SleeveBacktestResult,
    *,
    spy_returns: Float64Array | None = None,
    n_trials_dsr: int = 30,
    include_yearly: bool = True,
) -> dict[str, Any]:
    """Compute institutional performance & risk tearsheet metrics (Excess Sharpe over BIL headline)."""
    r = np.nan_to_num(result.net_returns, nan=0.0)
    bil = np.nan_to_num(result.bil_returns, nan=0.0)
    ex = r - bil
    gross = np.nan_to_num(result.gross_returns, nan=0.0)
    fees = np.nan_to_num(result.trading_fee_returns, nan=0.0)
    fin = np.nan_to_num(result.financing_returns, nan=0.0)
    drag = fees + fin
    n = r.size
    if n < 2:
        raise ValueError("evaluate_performance requires at least 2 daily observations")

    years = float(n) / 252.0
    eq, dd_series, max_dd_days = _compute_drawdown_series(r)
    total_ret_pct = (float(eq[-1]) - 1.0) * 100.0
    cagr_pct = (float(eq[-1]) ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0 if eq[-1] > 0 else -100.0
    bil_eq = float(np.prod(1.0 + bil))
    bil_cagr_pct = (bil_eq ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0
    excess_cagr_pct = cagr_pct - bil_cagr_pct

    ann_vol_pct = float(np.std(r, ddof=1) * math.sqrt(252.0) * 100.0)
    excess_ann_vol_pct = float(np.std(ex, ddof=1) * math.sqrt(252.0) * 100.0)
    excess_sharpe = _ann_sharpe(ex)
    total_sharpe = _ann_sharpe(r)

    downside = np.minimum(ex, 0.0)
    down_dev = math.sqrt(float(np.mean(downside**2)))
    sortino = (float(np.mean(ex)) / down_dev * math.sqrt(252.0)) if down_dev > 1e-12 else 0.0

    max_dd_pct = float(abs(np.min(dd_series)))
    calmar = cagr_pct / max(max_dd_pct, 1e-4)

    ann_turnover = float(np.mean(result.turnover) * 252.0)
    ann_fee_drag_bps = float(np.mean(fees) * 252.0 * 1e4)
    ann_fin_drag_bps = float(np.mean(fin) * 252.0 * 1e4)
    ann_total_drag_bps = ann_fee_drag_bps + ann_fin_drag_bps
    ann_total_drag_pct = ann_total_drag_bps / 100.0

    sum_gross = float(np.sum(gross))
    fee_pct_of_gross = (float(np.sum(fees)) / sum_gross * 100.0) if sum_gross > 1e-6 else None
    drag_pct_of_gross = (float(np.sum(drag)) / sum_gross * 100.0) if sum_gross > 1e-6 else None

    # CAPM excess-return regression against SPY
    spy_beta = 0.0
    jensens_alpha_pct = 0.0
    spy_corr = 0.0
    if spy_returns is not None:
        sp = np.nan_to_num(spy_returns, nan=0.0)
        if sp.size == n:
            ex_sp = sp - bil
            v_sp = float(np.var(ex_sp, ddof=1))
            if v_sp > 1e-12:
                cov_m = np.cov(ex, ex_sp, ddof=1)
                spy_beta = float(cov_m[0, 1] / v_sp)
                jensens_alpha_pct = (
                    float(np.mean(ex)) - spy_beta * float(np.mean(ex_sp))
                ) * 252.0 * 100.0
                sd_ex = float(np.std(ex, ddof=1))
                sd_sp = float(np.std(ex_sp, ddof=1))
                if sd_ex > 1e-12 and sd_sp > 1e-12:
                    spy_corr = float(cov_m[0, 1] / (sd_ex * sd_sp))

    dsr_info = compute_dsr(ex, n_trials=n_trials_dsr)

    metrics: dict[str, Any] = {
        "name": result.name,
        "fill_mode": result.fill_mode,
        "start_date": str(result.dates[0].date()),
        "end_date": str(result.dates[-1].date()),
        "trading_days": int(n),
        "years": round(years, 2),
        "total_ret_pct": round(total_ret_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "bil_cagr_pct": round(bil_cagr_pct, 2),
        "excess_cagr_pct": round(excess_cagr_pct, 2),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "excess_ann_vol_pct": round(excess_ann_vol_pct, 2),
        "excess_sharpe": round(excess_sharpe, 3),
        "total_sharpe": round(total_sharpe, 3),
        "sortino": round(sortino, 3),
        "calmar": round(calmar, 3),
        "max_dd_pct": round(max_dd_pct, 2),
        "max_underwater_days": int(max_dd_days),
        "avg_gross_exp": round(float(np.mean(result.gross_exposure)), 3),
        "avg_net_exp": round(float(np.mean(result.net_exposure)), 3),
        "avg_short_exp": round(float(np.mean(result.short_exposure)), 3),
        "ann_turnover_x": round(ann_turnover, 2),
        "ann_fee_drag_bps": round(ann_fee_drag_bps, 1),
        "ann_fin_drag_bps": round(ann_fin_drag_bps, 1),
        "ann_total_drag_bps": round(ann_total_drag_bps, 1),
        "ann_total_drag_pct": round(ann_total_drag_pct, 2),
        "fee_pct_of_gross": round(fee_pct_of_gross, 2) if fee_pct_of_gross is not None else None,
        "total_drag_pct_of_gross": (
            round(drag_pct_of_gross, 2) if drag_pct_of_gross is not None else None
        ),
        "spy_beta": round(spy_beta, 3),
        "spy_corr": round(spy_corr, 3),
        "jensens_alpha_pct": round(jensens_alpha_pct, 2),
        "skewness": dsr_info["skewness"],
        "kurtosis_pearson": dsr_info["kurtosis_pearson"],
        "dsr": dsr_info["dsr"],
        "dsr_pct": dsr_info["dsr_pct"],
        "psr_zero_pct": dsr_info["psr_zero_pct"],
        "dsr_z_stat": dsr_info["z_stat"],
        "dsr_n_trials": int(n_trials_dsr),
        "dsr_sr_bench_ann": dsr_info["sr_benchmark_ann"],
        "win_rate_pct": round(float(np.mean(r > 0.0) * 100.0), 2),
        "metadata": result.metadata or {},
    }

    if include_yearly:
        yearly: dict[str, dict[str, float]] = {}
        df_y = pd.DataFrame({"r": r, "bil": bil}, index=result.dates)
        years_arr = np.asarray(result.dates.year, dtype=int)
        for yr in sorted(set(years_arr.tolist())):
            grp = df_y.iloc[years_arr == yr]
            gr = grp["r"].to_numpy(dtype=np.float64)
            gb = grp["bil"].to_numpy(dtype=np.float64)
            gex = gr - gb
            y_eq, y_dd, _ = _compute_drawdown_series(gr)
            y_bil_eq = float(np.prod(1.0 + gb))
            yearly[str(yr)] = {
                "ret_pct": round((float(y_eq[-1]) - 1.0) * 100.0, 2),
                "bil_ret_pct": round((y_bil_eq - 1.0) * 100.0, 2),
                "excess_ret_pct": round(((float(y_eq[-1]) - y_bil_eq) * 100.0), 2),
                "excess_sharpe": round(_ann_sharpe(gex), 3),
                "total_sharpe": round(_ann_sharpe(gr), 3),
                "max_dd_pct": round(float(abs(np.min(y_dd))), 2),
            }
        metrics["yearly"] = yearly

    return metrics


def build_benchmark_result(
    panel: EquityPanel,
    ticker: str,
    *,
    eval_start: str,
    fill_mode: FillMode = "close_to_close",
) -> SleeveBacktestResult:
    """Create a passive 1.0x buy-and-hold ``SleeveBacktestResult`` for SPY or BIL."""
    if ticker == BENCHMARK_TICKER:
        rets = panel.spy_returns(fill_mode=fill_mode)
    elif ticker == CASH_TICKER:
        rets = panel.bil_returns(fill_mode=fill_mode)
    else:
        raise ValueError(f"Unsupported benchmark ticker: {ticker}")

    bil = panel.bil_returns(fill_mode=fill_mode)
    mask = panel.eval_mask(eval_start)
    r_m = rets[mask]
    b_m = bil[mask]
    zeros = np.zeros_like(r_m)
    ones = np.ones_like(r_m)
    return SleeveBacktestResult(
        name=ticker,
        dates=panel.dates[mask],
        symbols=(ticker,),
        weights=np.ones((r_m.size, 1), dtype=np.float64),
        net_returns=r_m,
        gross_returns=r_m,
        asset_returns=r_m,
        cash_carry_returns=zeros,
        trading_fee_returns=zeros,
        financing_returns=zeros,
        long_returns=r_m,
        short_returns=zeros,
        gross_exposure=ones,
        net_exposure=ones,
        short_exposure=zeros,
        turnover=zeros,
        bil_returns=b_m,
        fill_mode=fill_mode,
        metadata={"benchmark": ticker},
    )


def evaluate_subperiods(
    result: SleeveBacktestResult,
    periods: Sequence[dict[str, str]],
    *,
    spy_result: SleeveBacktestResult | None = None,
    n_trials_dsr: int = 30,
) -> dict[str, dict[str, Any]]:
    """Evaluate a strategy result across chronological sub-periods."""
    out: dict[str, dict[str, Any]] = {}
    for p in periods:
        label = p["name"]
        sub = slice_result_by_date(result, p["start"], p["end"])
        if sub.net_returns.size < 10:
            continue
        sp_sub = (
            slice_result_by_date(spy_result, p["start"], p["end"]).net_returns
            if spy_result is not None
            else None
        )
        out[label] = evaluate_performance(
            sub,
            spy_returns=sp_sub,
            n_trials_dsr=n_trials_dsr,
            include_yearly=False,
        )
    return out
