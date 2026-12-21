"""Six-scenario institutional stress-test battery and parameter plateau sweep."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from equities_multistrat.data_loader import EquityPanel, FillMode
from equities_multistrat.evaluation import (
    build_benchmark_result,
    compute_purged_cpcv_pbo,
    evaluate_performance,
    evaluate_subperiods,
)
from equities_multistrat.portfolio import (
    apply_cusum_breaker,
    build_equal_weight_portfolio,
    build_vol_targeted_portfolio,
)
from equities_multistrat.sleeves import (
    CrossSectionalPooledMetaSelector,
    DualMomentumSleeve,
    IBSRSI2Sleeve,
    SleeveBacktestResult,
)


@dataclass(frozen=True)
class StressSuiteOutput:
    """Full collection of scenario results, metrics, and plateau heatmap arrays."""

    spy_benchmark: SleeveBacktestResult
    bil_benchmark: SleeveBacktestResult
    sleeves_base: dict[str, SleeveBacktestResult]
    eq_weight_base: SleeveBacktestResult
    vol_targeted_base: SleeveBacktestResult
    cusum_vol_targeted_base: SleeveBacktestResult
    scenarios: dict[str, SleeveBacktestResult]
    metrics_summary: dict[str, Any]
    plateau_top_k: list[int]
    plateau_lb_scale: list[float]
    plateau_excess_sharpe: list[list[float]]
    plateau_cagr: list[list[float]]
    plateau_max_dd: list[list[float]]
    cpcv_pbo: dict[str, Any] | None


def _run_three_sleeves(
    panel: EquityPanel,
    cfg: dict[str, Any],
    *,
    eval_start: str,
    fill_mode: FillMode = "close_to_close",
    cost_mult: float = 1.0,
    exclude_stocks: Sequence[str] | None = None,
    cs_top_k: int | None = None,
    lb_scale_override: float | None = None,
) -> tuple[SleeveBacktestResult, SleeveBacktestResult, SleeveBacktestResult]:
    costs = cfg["costs_and_financing"]
    etf_bps = float(costs["etf_cost_bps_one_way"]) * cost_mult
    stk_bps = float(costs["stock_cost_bps_one_way"]) * cost_mult
    m_bps = float(costs["margin_spread_ann_bps"])
    sb_bps = float(costs["short_borrow_ann_bps"])

    dm_cfg = cfg["sleeves"]["dual_momentum"]
    ibs_cfg = cfg["sleeves"]["ibs_rsi2"]
    cs_cfg = cfg["sleeves"]["cs_meta_selector"]
    u_cfg = cfg["universe"]

    lb_scale = float(lb_scale_override) if lb_scale_override is not None else float(dm_cfg["lb_scale"])
    dm = DualMomentumSleeve(
        symbols=u_cfg["macro_etfs_15"],
        target_vol=float(dm_cfg["target_vol"]),
        top_n=int(dm_cfg["top_n"]),
        rebal_days=int(dm_cfg["rebal_days"]),
        lb_scale=lb_scale,
        gross_cap=float(dm_cfg["gross_cap"]),
    ).run_backtest(
        panel,
        eval_start=eval_start,
        fill_mode=fill_mode,
        cost_bps=etf_bps,
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )

    ibs = IBSRSI2Sleeve(
        symbols=u_cfg["ibs_etfs_12"],
        ibs_entry=float(ibs_cfg["ibs_entry"]),
        rsi2_entry=float(ibs_cfg["rsi2_entry"]),
        ibs_exit=float(ibs_cfg["ibs_exit"]),
        gross_cap=float(ibs_cfg["gross_cap"]),
    ).run_backtest(
        panel,
        eval_start=eval_start,
        fill_mode=fill_mode,
        cost_bps=etf_bps,
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )

    stocks = [s for sec in u_cfg["stocks_by_sector_30"].values() for s in sec]
    sec_map = {s: sec for sec, slist in u_cfg["stocks_by_sector_30"].items() for s in slist}
    cs_lb = float(lb_scale_override) if lb_scale_override is not None else float(cs_cfg["lb_scale"])
    cs = CrossSectionalPooledMetaSelector(
        symbols=stocks,
        exclude_symbols=exclude_stocks,
        sector_map=sec_map,
        top_k=int(cs_top_k) if cs_top_k is not None else int(cs_cfg["top_k"]),
        max_per_sector=int(cs_cfg["max_per_sector"]),
        rebal_days=int(cs_cfg["rebal_days"]),
        refit_every_days=int(cs_cfg["refit_every_days"]),
        purge_gap_days=int(cs_cfg["purge_gap_days"]),
        label_horizon_days=int(cs_cfg["label_horizon_days"]),
        lb_scale=cs_lb,
        l2_penalty=float(cs_cfg["l2_penalty"]),
        learning_rate=float(cs_cfg["learning_rate"]),
        n_iter=int(cs_cfg["n_iter"]),
    ).run_backtest(
        panel,
        eval_start=eval_start,
        fill_mode=fill_mode,
        cost_bps=stk_bps,
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )
    return dm, ibs, cs


def _apply_cusum_and_combine(
    pods: Sequence[SleeveBacktestResult],
    cfg: dict[str, Any],
    *,
    name: str,
    use_cusum: bool = True,
    cost_mult: float = 1.0,
    unlevered: bool = False,
) -> SleeveBacktestResult:
    costs = cfg["costs_and_financing"]
    rebal_bps = float(costs["combiner_rebal_cost_bps_one_way"]) * cost_mult
    m_bps = float(costs["margin_spread_ann_bps"])
    sb_bps = float(costs["short_borrow_ann_bps"])
    c_cfg = cfg["portfolio"]["cusum"]
    v_cfg = cfg["portfolio"]["vol_targeting"]

    if use_cusum:
        processed = [
            apply_cusum_breaker(
                p,
                k_slack=float(c_cfg["k_slack"]),
                h_warn=float(c_cfg["h_warn"]),
                h_alarm=float(c_cfg["h_alarm"]),
                alarm_scale=float(c_cfg["alarm_scale"]),
                recover_window=int(c_cfg["recover_window"]),
                vol_window=int(c_cfg["vol_window"]),
                vol_min_periods=int(c_cfg["vol_min_periods"]),
                margin_spread_ann_bps=m_bps,
                short_borrow_ann_bps=sb_bps,
                rebal_cost_bps=rebal_bps,
            )
            for p in pods
        ]
    else:
        processed = list(pods)

    target_vol = (
        float(v_cfg["unlevered_target_ann_vol"]) if unlevered else float(v_cfg["target_ann_vol"])
    )
    max_lev = float(v_cfg["unlevered_max_leverage"]) if unlevered else float(v_cfg["max_leverage"])
    n_p = len(processed)

    return build_vol_targeted_portfolio(
        processed,
        name=name,
        target_ann_vol=target_vol,
        max_leverage=max_lev,
        min_scale=float(v_cfg["min_scale"]),
        fast_vol_span=int(v_cfg["fast_vol_span"]),
        slow_vol_span=int(v_cfg["slow_vol_span"]),
        pod_vol_window=int(v_cfg["pod_vol_window"]),
        pod_rebal_days=int(v_cfg["pod_rebal_days"]),
        pod_min_weight=float(v_cfg["pod_min_weight"]) if n_p == 3 else None,
        pod_max_weight=float(v_cfg["pod_max_weight"]) if n_p == 3 else None,
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
        rebal_cost_bps=rebal_bps,
    )


def run_stress_suite(
    panel: EquityPanel,
    cfg: dict[str, Any],
    *,
    run_plateau: bool = True,
) -> StressSuiteOutput:
    """Execute base strategies, all 6 stress scenarios, sub-period audits, and CPCV/PBO."""
    eval_start = str(cfg["data"]["eval_start"])
    n_trials = int(cfg["evaluation"]["n_trials_dsr"])
    periods = list(cfg["evaluation"]["periods"])
    m_bps = float(cfg["costs_and_financing"]["margin_spread_ann_bps"])
    sb_bps = float(cfg["costs_and_financing"]["short_borrow_ann_bps"])

    spy_bench = build_benchmark_result(panel, "SPY", eval_start=eval_start, fill_mode="close_to_close")
    bil_bench = build_benchmark_result(panel, "BIL", eval_start=eval_start, fill_mode="close_to_close")
    spy_open_bench = build_benchmark_result(panel, "SPY", eval_start=eval_start, fill_mode="next_open")

    # Scenario 1: Base 3-Pod (Close-to-Close, 1x costs)
    dm_b, ibs_b, cs_b = _run_three_sleeves(panel, cfg, eval_start=eval_start, fill_mode="close_to_close", cost_mult=1.0)
    sleeves_base = {
        "dual_momentum": dm_b,
        "ibs_rsi2": ibs_b,
        "cs_meta_selector": cs_b,
    }
    eq_base = build_equal_weight_portfolio(
        [dm_b, ibs_b, cs_b],
        name="blend_equal_weight",
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )
    vt_base = _apply_cusum_and_combine([dm_b, ibs_b, cs_b], cfg, name="blend_vol_targeted", use_cusum=False)
    cv_base = _apply_cusum_and_combine([dm_b, ibs_b, cs_b], cfg, name="blend_cusum_vol_targeted", use_cusum=True)
    cv_unlev = _apply_cusum_and_combine([dm_b, ibs_b, cs_b], cfg, name="blend_cusum_vol_targeted_1x", use_cusum=True, unlevered=True)

    # Scenario 2: T+1 Open-to-Open Execution Stress
    dm_o, ibs_o, cs_o = _run_three_sleeves(panel, cfg, eval_start=eval_start, fill_mode="next_open", cost_mult=1.0)
    eq_open = build_equal_weight_portfolio(
        [dm_o, ibs_o, cs_o],
        name="stress_t1_open_eq_weight",
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )
    cv_open = _apply_cusum_and_combine([dm_o, ibs_o, cs_o], cfg, name="stress_t1_open_cusum_vt", use_cusum=True)

    # Scenario 3: 2x Transaction Cost & Slippage Shock
    dm_2x, ibs_2x, cs_2x = _run_three_sleeves(panel, cfg, eval_start=eval_start, fill_mode="close_to_close", cost_mult=2.0)
    eq_2x = build_equal_weight_portfolio(
        [dm_2x, ibs_2x, cs_2x],
        name="stress_2x_cost_eq_weight",
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )
    cv_2x = _apply_cusum_and_combine([dm_2x, ibs_2x, cs_2x], cfg, name="stress_2x_cost_cusum_vt", use_cusum=True, cost_mult=2.0)

    # Scenario 4: Pure-ETF Zero-Single-Stock-Selection-Bias Mode (DM + IBS only)
    eq_etf = build_equal_weight_portfolio(
        [dm_b, ibs_b],
        name="stress_pure_etf_eq_weight",
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )
    cv_etf = _apply_cusum_and_combine([dm_b, ibs_b], cfg, name="stress_pure_etf_cusum_vt", use_cusum=True)

    # Scenario 5: Ex-Mega-Winners Sensitivity (drop NVDA, AVGO, LLY, META)
    excluded = list(cfg["universe"]["mega_winners_exclusion"])
    _, _, cs_ex = _run_three_sleeves(
        panel, cfg, eval_start=eval_start, fill_mode="close_to_close", cost_mult=1.0, exclude_stocks=excluded
    )
    eq_ex = build_equal_weight_portfolio(
        [dm_b, ibs_b, cs_ex],
        name="stress_ex_mega_eq_weight",
        margin_spread_ann_bps=m_bps,
        short_borrow_ann_bps=sb_bps,
    )
    cv_ex = _apply_cusum_and_combine([dm_b, ibs_b, cs_ex], cfg, name="stress_ex_mega_cusum_vt", use_cusum=True)

    scenarios: dict[str, SleeveBacktestResult] = {
        "base_eq_weight": eq_base,
        "base_vol_targeted": vt_base,
        "base_cusum_vol_targeted": cv_base,
        "base_cusum_vol_targeted_1x": cv_unlev,
        "t1_open_ibs_rsi2": ibs_o,
        "t1_open_eq_weight": eq_open,
        "t1_open_cusum_vt": cv_open,
        "cost_2x_eq_weight": eq_2x,
        "cost_2x_cusum_vt": cv_2x,
        "pure_etf_eq_weight": eq_etf,
        "pure_etf_cusum_vt": cv_etf,
        "ex_mega_cs_meta": cs_ex,
        "ex_mega_eq_weight": eq_ex,
        "ex_mega_cusum_vt": cv_ex,
    }

    # Scenario 6: Parameter Plateau Heatmap (top_k x lb_scale) + Purged CPCV / Local PBO
    top_k_vals = [int(x) for x in cfg["plateau_sweep"]["top_k_values"]]
    lb_vals = [float(x) for x in cfg["plateau_sweep"]["lb_scale_values"]]
    sh_grid: list[list[float]] = []
    cg_grid: list[list[float]] = []
    dd_grid: list[list[float]] = []
    cpcv_info: dict[str, Any] | None = None

    if run_plateau:
        # Cache DM runs by lb_scale (independent of top_k) to avoid redundant compute
        dm_cache: dict[float, SleeveBacktestResult] = {}
        u_cfg = cfg["universe"]
        dm_cfg = cfg["sleeves"]["dual_momentum"]
        cs_cfg = cfg["sleeves"]["cs_meta_selector"]
        costs = cfg["costs_and_financing"]
        etf_bps = float(costs["etf_cost_bps_one_way"])
        stk_bps = float(costs["stock_cost_bps_one_way"])
        m_bps = float(costs["margin_spread_ann_bps"])
        sb_bps = float(costs["short_borrow_ann_bps"])
        stocks = [s for sec in u_cfg["stocks_by_sector_30"].values() for s in sec]
        sec_map = {s: sec for sec, slist in u_cfg["stocks_by_sector_30"].items() for s in slist}

        for lb in lb_vals:
            dm_cache[lb] = DualMomentumSleeve(
                symbols=u_cfg["macro_etfs_15"],
                target_vol=float(dm_cfg["target_vol"]),
                top_n=int(dm_cfg["top_n"]),
                rebal_days=int(dm_cfg["rebal_days"]),
                lb_scale=lb,
                gross_cap=float(dm_cfg["gross_cap"]),
            ).run_backtest(
                panel,
                eval_start=eval_start,
                fill_mode="close_to_close",
                cost_bps=etf_bps,
                margin_spread_ann_bps=m_bps,
                short_borrow_ann_bps=sb_bps,
            )

        ex_ret_cols: list[np.ndarray] = []
        for lb in lb_vals:
            sh_row: list[float] = []
            cg_row: list[float] = []
            dd_row: list[float] = []
            for tk in top_k_vals:
                cs_k = CrossSectionalPooledMetaSelector(
                    symbols=stocks,
                    sector_map=sec_map,
                    top_k=tk,
                    max_per_sector=int(cs_cfg["max_per_sector"]),
                    rebal_days=int(cs_cfg["rebal_days"]),
                    refit_every_days=int(cs_cfg["refit_every_days"]),
                    purge_gap_days=int(cs_cfg["purge_gap_days"]),
                    label_horizon_days=int(cs_cfg["label_horizon_days"]),
                    lb_scale=lb,
                    l2_penalty=float(cs_cfg["l2_penalty"]),
                    learning_rate=float(cs_cfg["learning_rate"]),
                    n_iter=int(cs_cfg["n_iter"]),
                ).run_backtest(
                    panel,
                    eval_start=eval_start,
                    fill_mode="close_to_close",
                    cost_bps=stk_bps,
                    margin_spread_ann_bps=m_bps,
                    short_borrow_ann_bps=sb_bps,
                )
                blend_k = _apply_cusum_and_combine(
                    [dm_cache[lb], ibs_b, cs_k],
                    cfg,
                    name=f"plateau_lb{lb:.2f}_k{tk}",
                    use_cusum=True,
                )
                m_k = evaluate_performance(
                    blend_k,
                    spy_returns=spy_bench.net_returns,
                    n_trials_dsr=n_trials,
                    include_yearly=False,
                )
                sh_row.append(float(m_k["excess_sharpe"]))
                cg_row.append(float(m_k["cagr_pct"]))
                dd_row.append(float(m_k["max_dd_pct"]))
                ex_ret_cols.append(blend_k.excess_returns)
            sh_grid.append(sh_row)
            cg_grid.append(cg_row)
            dd_grid.append(dd_row)

        eval_cfg = cfg["evaluation"]
        ex_mat = np.column_stack(ex_ret_cols)
        cpcv_info = compute_purged_cpcv_pbo(
            ex_mat,
            n_groups=int(eval_cfg["cpcv_n_groups"]),
            k_test=int(eval_cfg["cpcv_k_test"]),
            purge_days=int(eval_cfg["cpcv_purge_days"]),
            embargo_days=int(eval_cfg["cpcv_embargo_days"]),
        )

    spy_r = spy_bench.net_returns
    spy_o_r = spy_open_bench.net_returns

    metrics_summary: dict[str, Any] = {
        "evaluation_notes": {
            "headline_sharpe": "Excess-return Sharpe over BIL T-bills (annualized, ddof=1)",
            "dsr_method": "Exact Bailey-Lopez de Prado DSR (zero arbitrary discount, K=30)",
            "holdout_label": "2024-2026 Recent Regime Holdout (walk-forward research history disclosed; not a blind forward test)",
            "survivorship_bias_disclosure": (
                "The 30-stock CrossSectionalPooledMetaSelector universe consists of contemporary liquid "
                "large-cap US stocks selected retroactively; single-stock returns therefore carry "
                "survivorship/selection bias. Stress tests 4 (Pure-ETF) and 5 (Ex-Mega-Winners) quantify "
                "this sensitivity explicitly."
            ),
            "cost_and_financing": cfg["costs_and_financing"],
            "eval_start": eval_start,
            "excluded_mega_winners": excluded,
        },
        "benchmarks": {
            "SPY": evaluate_performance(spy_bench, spy_returns=spy_r, n_trials_dsr=1),
            "BIL": evaluate_performance(bil_bench, spy_returns=spy_r, n_trials_dsr=1),
        },
        "sleeves": {
            key: evaluate_performance(res, spy_returns=spy_r, n_trials_dsr=n_trials)
            for key, res in sleeves_base.items()
        },
        "portfolios": {
            "equal_weight": evaluate_performance(eq_base, spy_returns=spy_r, n_trials_dsr=n_trials),
            "vol_targeted": evaluate_performance(vt_base, spy_returns=spy_r, n_trials_dsr=n_trials),
            "cusum_vol_targeted": evaluate_performance(cv_base, spy_returns=spy_r, n_trials_dsr=n_trials),
            "cusum_vol_targeted_1x": evaluate_performance(cv_unlev, spy_returns=spy_r, n_trials_dsr=n_trials),
        },
        "subperiods": {
            "SPY": evaluate_subperiods(spy_bench, periods, spy_result=spy_bench, n_trials_dsr=1),
            "equal_weight": evaluate_subperiods(eq_base, periods, spy_result=spy_bench, n_trials_dsr=n_trials),
            "vol_targeted": evaluate_subperiods(vt_base, periods, spy_result=spy_bench, n_trials_dsr=n_trials),
            "cusum_vol_targeted": evaluate_subperiods(cv_base, periods, spy_result=spy_bench, n_trials_dsr=n_trials),
            "pure_etf_cusum_vt": evaluate_subperiods(cv_etf, periods, spy_result=spy_bench, n_trials_dsr=n_trials),
        },
        "stress_tests": {
            "scenario_1_base_equal_weight": evaluate_performance(eq_base, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_1_base_cusum_vol_targeted": evaluate_performance(cv_base, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_2_t1_open_ibs_rsi2": evaluate_performance(ibs_o, spy_returns=spy_o_r, n_trials_dsr=n_trials),
            "scenario_2_t1_open_eq_weight": evaluate_performance(eq_open, spy_returns=spy_o_r, n_trials_dsr=n_trials),
            "scenario_2_t1_open_cusum_vt": evaluate_performance(cv_open, spy_returns=spy_o_r, n_trials_dsr=n_trials),
            "scenario_3_2x_cost_eq_weight": evaluate_performance(eq_2x, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_3_2x_cost_cusum_vt": evaluate_performance(cv_2x, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_4_pure_etf_eq_weight": evaluate_performance(eq_etf, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_4_pure_etf_cusum_vt": evaluate_performance(cv_etf, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_5_ex_mega_cs_meta": evaluate_performance(cs_ex, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_5_ex_mega_eq_weight": evaluate_performance(eq_ex, spy_returns=spy_r, n_trials_dsr=n_trials),
            "scenario_5_ex_mega_cusum_vt": evaluate_performance(cv_ex, spy_returns=spy_r, n_trials_dsr=n_trials),
        },
        "plateau": {
            "top_k_values": top_k_vals,
            "lb_scale_values": lb_vals,
            "excess_sharpe_matrix": sh_grid,
            "cagr_matrix": cg_grid,
            "max_dd_matrix": dd_grid,
            "flat_excess_sharpe_min": round(float(np.min(sh_grid)), 3) if sh_grid else None,
            "flat_excess_sharpe_median": round(float(np.median(sh_grid)), 3) if sh_grid else None,
            "flat_excess_sharpe_max": round(float(np.max(sh_grid)), 3) if sh_grid else None,
        },
        "cpcv_pbo": cpcv_info,
    }

    return StressSuiteOutput(
        spy_benchmark=spy_bench,
        bil_benchmark=bil_bench,
        sleeves_base=sleeves_base,
        eq_weight_base=eq_base,
        vol_targeted_base=vt_base,
        cusum_vol_targeted_base=cv_base,
        scenarios=scenarios,
        metrics_summary=metrics_summary,
        plateau_top_k=top_k_vals,
        plateau_lb_scale=lb_vals,
        plateau_excess_sharpe=sh_grid,
        plateau_cagr=cg_grid,
        plateau_max_dd=dd_grid,
        cpcv_pbo=cpcv_info,
    )
