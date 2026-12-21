"""Run the US equities multi-strategy backtest, stress audits, charts, and interactive tearsheet."""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from equities_multistrat.data_loader import load_config, load_parquet_panel
from equities_multistrat.sleeves import SleeveBacktestResult
from equities_multistrat.stress_tests import StressSuiteOutput, run_stress_suite

# Institutional color palette (colorblind-friendly)
PALETTE = {
    "bg": "#0f172a",
    "panel": "#111827",
    "grid": "#334155",
    "text": "#0f172a",
    "muted": "#475569",
    "primary": "#0f766e",   # teal (CUSUM + Vol-Targeted)
    "secondary": "#1d4ed8", # royal blue (Equal-Weight)
    "spy": "#64748b",       # slate (SPY)
    "bil": "#b45309",       # amber (BIL)
    "accent": "#be123c",    # crimson (drawdown / stress)
    "purple": "#6d28d9",    # violet (Pure-ETF)
}


def _equity_curve(res: SleeveBacktestResult) -> np.ndarray:
    return np.cumprod(1.0 + np.nan_to_num(res.net_returns, nan=0.0))


def _drawdown_pct(res: SleeveBacktestResult) -> np.ndarray:
    eq = _equity_curve(res)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    return (eq / np.maximum(peaks, 1e-12) - 1.0) * 100.0


def _rolling_excess_sharpe(res: SleeveBacktestResult, window: int = 252) -> pd.Series:
    ex = pd.Series(res.excess_returns, index=res.dates)
    roll_mean = ex.rolling(window, min_periods=window).mean()
    roll_std = ex.rolling(window, min_periods=window).std(ddof=1)
    sr = (roll_mean / roll_std.replace(0.0, np.nan)) * math.sqrt(252.0)
    return sr


def _monthly_returns_table(res: SleeveBacktestResult) -> pd.DataFrame:
    s = pd.Series(res.net_returns, index=res.dates)
    monthly = (1.0 + s).resample("ME").prod() - 1.0
    tbl = pd.DataFrame(
        {
            "year": monthly.index.year,
            "month": monthly.index.month,
            "ret_pct": monthly.to_numpy(dtype=np.float64) * 100.0,
        }
    )
    piv = tbl.pivot(index="year", columns="month", values="ret_pct")
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    piv = piv.reindex(columns=range(1, 13))
    piv.columns = month_names
    ytd = ((1.0 + s).resample("YE").prod() - 1.0) * 100.0
    ytd.index = ytd.index.year
    piv["YTD"] = ytd.reindex(piv.index)
    return piv


def _plot_equity_and_drawdown(out: StressSuiteOutput, path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )
    fig.patch.set_facecolor("white")

    series = [
        ("CUSUM + Vol-Targeted (3-Pod)", out.cusum_vol_targeted_base, PALETTE["primary"], 2.2, "-"),
        ("Equal-Weight (3-Pod)", out.eq_weight_base, PALETTE["secondary"], 1.8, "--"),
        ("Pure-ETF (CUSUM + VT)", out.scenarios["pure_etf_cusum_vt"], PALETTE["purple"], 1.5, "-."),
        ("SPY Buy & Hold", out.spy_benchmark, PALETTE["spy"], 1.6, ":"),
        ("BIL Cash (Risk-Free)", out.bil_benchmark, PALETTE["bil"], 1.3, "-"),
    ]

    for label, res, color, lw, ls in series:
        eq = _equity_curve(res)
        ax1.plot(res.dates, eq, label=label, color=color, linewidth=lw, linestyle=ls)

    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of $1 (Log Scale)", fontsize=10.5, fontweight="bold")
    ax1.set_title(
        "US Equities Multi-Strategy: Cumulative Growth & Underwater Drawdown (2016–2026)",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax1.grid(True, which="major", alpha=0.35, linestyle="-")
    ax1.grid(True, which="minor", alpha=0.15, linestyle=":")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)
    ax1.axvspan(pd.Timestamp("2024-01-01"), out.spy_benchmark.dates[-1], color="#e2e8f0", alpha=0.45)
    ax1.text(
        pd.Timestamp("2024-02-01"),
        ax1.get_ylim()[0] * 1.12,
        "Recent Regime Holdout\n(2024–2026)",
        fontsize=8.2,
        color="#334155",
        fontstyle="italic",
    )

    # Underwater drawdown
    dd_cv = _drawdown_pct(out.cusum_vol_targeted_base)
    dd_eq = _drawdown_pct(out.eq_weight_base)
    dd_spy = _drawdown_pct(out.spy_benchmark)
    ax2.fill_between(
        out.cusum_vol_targeted_base.dates, dd_cv, 0.0, color=PALETTE["primary"], alpha=0.28, label="CUSUM + VT"
    )
    ax2.plot(out.eq_weight_base.dates, dd_eq, color=PALETTE["secondary"], linewidth=1.2, linestyle="--", label="Equal-Weight")
    ax2.plot(out.spy_benchmark.dates, dd_spy, color=PALETTE["spy"], linewidth=1.1, linestyle=":", label="SPY")
    ax2.set_ylabel("Drawdown (%)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Date", fontsize=10.5)
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.8)
    ax2.xaxis.set_major_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_monthly_heatmap(out: StressSuiteOutput, path: Path) -> None:
    piv = _monthly_returns_table(out.cusum_vol_targeted_base)
    vals = piv.to_numpy(dtype=np.float64)
    vmax = float(np.nanpercentile(np.abs(vals[:, :12]), 98))
    vmax = max(vmax, 4.0)

    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    fig.patch.set_facecolor("white")

    # Mask YTD column from main color scale so monthly extremes remain legible
    month_vals = np.where(np.isfinite(vals[:, :12]), vals[:, :12], np.nan)
    im = ax.imshow(month_vals, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

    # Draw white background for YTD column
    n_rows, n_cols = vals.shape
    for r_idx in range(n_rows):
        ax.add_patch(
            plt.Rectangle((11.5, r_idx - 0.5), 1.0, 1.0, facecolor="#f1f5f9", edgecolor="#cbd5e1", linewidth=0.8)
        )
        for c_idx in range(n_cols):
            v = vals[r_idx, c_idx]
            if not np.isfinite(v):
                continue
            txt_color = "#0f172a"
            if c_idx < 12 and abs(v) > vmax * 0.65:
                txt_color = "white"
            fw = "bold" if c_idx == 12 else "normal"
            ax.text(c_idx, r_idx, f"{v:+.1f}%", ha="center", va="center", fontsize=8.3, color=txt_color, fontweight=fw)

    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(list(piv.columns), fontsize=9.5, fontweight="bold")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([str(y) for y in piv.index], fontsize=9.5, fontweight="bold")
    ax.set_title(
        "Monthly Net Returns (%) — CUSUM + Vol-Targeted 3-Pod Strategy",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Monthly Return (%)", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_rolling_excess_sharpe(out: StressSuiteOutput, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    fig.patch.set_facecolor("white")

    items = [
        ("CUSUM + Vol-Targeted (3-Pod)", out.cusum_vol_targeted_base, PALETTE["primary"], 2.0, "-"),
        ("Equal-Weight (3-Pod)", out.eq_weight_base, PALETTE["secondary"], 1.5, "--"),
        ("Pure-ETF (CUSUM + VT)", out.scenarios["pure_etf_cusum_vt"], PALETTE["purple"], 1.4, "-."),
        ("SPY (Excess over BIL)", out.spy_benchmark, PALETTE["spy"], 1.3, ":"),
    ]
    for label, res, color, lw, ls in items:
        s = _rolling_excess_sharpe(res, window=252)
        ax.plot(s.index, s.to_numpy(dtype=np.float64), label=label, color=color, linewidth=lw, linestyle=ls)

    ax.axhline(0.0, color="#0f172a", linewidth=0.9, linestyle="-", alpha=0.6)
    ax.set_title(
        "Rolling 12-Month Excess-Return Sharpe Ratio (over BIL T-Bills)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Excess Sharpe (252d Rolling)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Date", fontsize=10.5)
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.0)
    ax.xaxis.set_major_locator(mdates.YearLocator(1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_stress_comparison(out: StressSuiteOutput, path: Path) -> None:
    st = out.metrics_summary["stress_tests"]
    rows = [
        ("Base 3-Pod (CUSUM+VT)", st["scenario_1_base_cusum_vol_targeted"], PALETTE["primary"]),
        ("Base 3-Pod (Equal-Wt)", st["scenario_1_base_equal_weight"], PALETTE["secondary"]),
        ("T+1 Open-to-Open (CUSUM+VT)", st["scenario_2_t1_open_cusum_vt"], "#0284c7"),
        ("2× Cost Shock (CUSUM+VT)", st["scenario_3_2x_cost_cusum_vt"], "#d97706"),
        ("Pure-ETF Only (CUSUM+VT)", st["scenario_4_pure_etf_cusum_vt"], PALETTE["purple"]),
        ("Ex-Mega-Winners (CUSUM+VT)", st["scenario_5_ex_mega_cusum_vt"], PALETTE["accent"]),
    ]
    labels = [r[0] for r in rows]
    sharpes = [float(r[1]["excess_sharpe"]) for r in rows]
    cagrs = [float(r[1]["cagr_pct"]) for r in rows]
    mdds = [float(r[1]["max_dd_pct"]) for r in rows]
    colors = [r[2] for r in rows]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 5.2), sharey=True)
    fig.patch.set_facecolor("white")
    y = np.arange(len(labels))

    for ax, vals, title, fmt in [
        (ax1, sharpes, "Excess Sharpe (vs BIL)", "{:+.2f}"),
        (ax2, cagrs, "CAGR (%)", "{:+.1f}%"),
        (ax3, mdds, "Max Drawdown (%)", "{:.1f}%"),
    ]:
        bars = ax.barh(y, vals, color=colors, alpha=0.88, height=0.62)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.grid(True, axis="x", alpha=0.35)
        span = max(max(vals) - min(0.0, min(vals)), 0.5)
        for bar, v in zip(bars, vals, strict=True):
            x_pos = v + span * 0.025 if v >= 0 else v - span * 0.025
            ha = "left" if v >= 0 else "right"
            ax.text(x_pos, bar.get_y() + bar.get_height() / 2.0, fmt.format(v), va="center", ha=ha, fontsize=8.8, fontweight="bold")
        ax.set_xlim(min(0.0, min(vals)) - span * 0.16, max(vals) + span * 0.30)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3, fontweight="bold")
    ax1.invert_yaxis()
    fig.suptitle(
        "Six-Scenario Stress Battery — Execution, Cost, Survivorship & Selection-Bias Audits",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_parameter_plateau(out: StressSuiteOutput, path: Path) -> None:
    sh_mat = np.asarray(out.plateau_excess_sharpe, dtype=np.float64)
    cg_mat = np.asarray(out.plateau_cagr, dtype=np.float64)
    top_k = out.plateau_top_k
    lbs = out.plateau_lb_scale

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    fig.patch.set_facecolor("white")

    for ax, mat, title, fmt, cmap in [
        (ax1, sh_mat, "Excess Sharpe (vs BIL)", "{:+.2f}", "viridis"),
        (ax2, cg_mat, "CAGR (%)", "{:+.1f}%", "YlGnBu"),
    ]:
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(range(len(top_k)))
        ax.set_xticklabels([str(k) for k in top_k], fontsize=9.5)
        ax.set_yticks(range(len(lbs)))
        ax.set_yticklabels([f"{lb:.2f}×" for lb in lbs], fontsize=9.5)
        ax.set_xlabel("Cross-Sectional Top-K Stocks", fontsize=10.2, fontweight="bold")
        ax.set_ylabel("Lookback Scale Multiplier", fontsize=10.2, fontweight="bold")
        ax.set_title(title, fontsize=11.2, fontweight="bold", pad=8)

        mid = (float(np.min(mat)) + float(np.max(mat))) / 2.0
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                tc = "white" if val < mid else "#0f172a"
                if cmap == "YlGnBu":
                    tc = "white" if val > mid else "#0f172a"
                ax.text(c_i, r_i, fmt.format(val), ha="center", va="center", fontsize=8.8, color=tc, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)

    pbo_txt = ""
    if out.cpcv_pbo is not None:
        pbo_txt = f" | Purged CPCV PBO = {out.cpcv_pbo['pbo_pct']:.1f}% ({out.cpcv_pbo['n_splits']} splits)"
    fig.suptitle(
        f"Parameter Plateau Robustness Heatmap (CUSUM + Vol-Targeted 3-Pod){pbo_txt}",
        fontsize=12.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _build_interactive_tearsheet(out: StressSuiteOutput, path: Path) -> None:
    ms = out.metrics_summary
    cv = ms["portfolios"]["cusum_vol_targeted"]
    eq = ms["portfolios"]["equal_weight"]
    spy = ms["benchmarks"]["SPY"]
    st = ms["stress_tests"]
    cpcv = out.cpcv_pbo or {}

    # 1. Equity + Drawdown figure
    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.68, 0.32],
        subplot_titles=("Cumulative Growth of $1 (Log Scale)", "Underwater Drawdown (%)"),
    )
    for label, res, color, dash in [
        ("CUSUM + Vol-Targeted (3-Pod)", out.cusum_vol_targeted_base, "#14b8a6", "solid"),
        ("Equal-Weight (3-Pod)", out.eq_weight_base, "#60a5fa", "dash"),
        ("Pure-ETF (CUSUM + VT)", out.scenarios["pure_etf_cusum_vt"], "#a78bfa", "dashdot"),
        ("SPY Buy & Hold", out.spy_benchmark, "#94a3b8", "dot"),
        ("BIL Risk-Free Cash", out.bil_benchmark, "#f59e0b", "solid"),
    ]:
        fig_eq.add_trace(
            go.Scatter(
                x=res.dates,
                y=np.round(_equity_curve(res), 4),
                name=label,
                line={"color": color, "width": 2.1, "dash": dash},
            ),
            row=1,
            col=1,
        )
    fig_eq.add_trace(
        go.Scatter(
            x=out.cusum_vol_targeted_base.dates,
            y=np.round(_drawdown_pct(out.cusum_vol_targeted_base), 2),
            name="DD: CUSUM + VT",
            fill="tozeroy",
            line={"color": "#14b8a6", "width": 1.3},
        ),
        row=2,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=out.spy_benchmark.dates,
            y=np.round(_drawdown_pct(out.spy_benchmark), 2),
            name="DD: SPY",
            line={"color": "#94a3b8", "width": 1.1, "dash": "dot"},
        ),
        row=2,
        col=1,
    )
    fig_eq.add_vrect(
        x0="2024-01-01",
        x1=str(out.spy_benchmark.dates[-1].date()),
        fillcolor="#334155",
        opacity=0.22,
        line_width=0,
        annotation_text="Recent Regime Holdout",
        annotation_position="top left",
        row=1,
        col=1,
    )
    fig_eq.update_yaxes(type="log", title_text="Growth ($1)", row=1, col=1)
    fig_eq.update_yaxes(title_text="DD (%)", row=2, col=1)
    fig_eq.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        height=620,
        margin={"l": 55, "r": 25, "t": 50, "b": 40},
        legend={"orientation": "h", "y": -0.11},
        hovermode="x unified",
    )

    # 2. Monthly Returns Heatmap
    piv = _monthly_returns_table(out.cusum_vol_targeted_base)
    z_vals = np.round(piv.to_numpy(dtype=np.float64)[:, :12], 2)
    text_vals = [[f"{v:+.1f}%" if np.isfinite(v) else "" for v in row] for row in z_vals]
    fig_mo = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(piv.columns[:12]),
            y=[str(y) for y in piv.index],
            colorscale="RdYlGn",
            zmid=0.0,
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 11},
            hovertemplate="%{y} %{x}: %{z:+.2f}%<extra></extra>",
        )
    )
    fig_mo.update_layout(
        title="Monthly Net Returns (%) — CUSUM + Vol-Targeted 3-Pod",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        height=400,
        yaxis={"autorange": "reversed"},
        margin={"l": 60, "r": 25, "t": 50, "b": 40},
    )

    # 3. Rolling 12m Excess Sharpe
    fig_rs = go.Figure()
    for label, res, color in [
        ("CUSUM + Vol-Targeted", out.cusum_vol_targeted_base, "#14b8a6"),
        ("Equal-Weight", out.eq_weight_base, "#60a5fa"),
        ("Pure-ETF (CUSUM + VT)", out.scenarios["pure_etf_cusum_vt"], "#a78bfa"),
        ("SPY (vs BIL)", out.spy_benchmark, "#94a3b8"),
    ]:
        s = _rolling_excess_sharpe(res, window=252)
        fig_rs.add_trace(
            go.Scatter(x=s.index, y=np.round(s.to_numpy(dtype=np.float64), 3), name=label, line={"color": color, "width": 1.8})
        )
    fig_rs.add_hline(y=0.0, line_dash="dash", line_color="#e2e8f0", opacity=0.5)
    fig_rs.update_layout(
        title="Rolling 12-Month Excess-Return Sharpe Ratio (over BIL)",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        height=390,
        margin={"l": 55, "r": 25, "t": 50, "b": 40},
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.18},
    )

    # 4. Stress Test Comparison Bar Chart
    st_rows = [
        ("Base 3-Pod (CUSUM+VT)", st["scenario_1_base_cusum_vol_targeted"]),
        ("Base 3-Pod (Equal-Wt)", st["scenario_1_base_equal_weight"]),
        ("T+1 Open-to-Open", st["scenario_2_t1_open_cusum_vt"]),
        ("2× Cost Shock", st["scenario_3_2x_cost_cusum_vt"]),
        ("Pure-ETF Only", st["scenario_4_pure_etf_cusum_vt"]),
        ("Ex-Mega-Winners", st["scenario_5_ex_mega_cusum_vt"]),
    ]
    st_names = [r[0] for r in st_rows]
    fig_st = make_subplots(rows=1, cols=2, subplot_titles=("Excess Sharpe (vs BIL)", "CAGR (%) vs Max DD (%)"))
    fig_st.add_trace(
        go.Bar(
            x=st_names,
            y=[r[1]["excess_sharpe"] for r in st_rows],
            marker_color=["#14b8a6", "#60a5fa", "#0ea5e9", "#f59e0b", "#a78bfa", "#f43f5e"],
            name="Excess Sharpe",
            text=[f"{r[1]['excess_sharpe']:+.2f}" for r in st_rows],
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig_st.add_trace(
        go.Bar(x=st_names, y=[r[1]["cagr_pct"] for r in st_rows], name="CAGR %", marker_color="#14b8a6"),
        row=1,
        col=2,
    )
    fig_st.add_trace(
        go.Bar(x=st_names, y=[r[1]["max_dd_pct"] for r in st_rows], name="Max DD %", marker_color="#f43f5e"),
        row=1,
        col=2,
    )
    fig_st.update_layout(
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        height=430,
        barmode="group",
        margin={"l": 50, "r": 25, "t": 50, "b": 70},
        legend={"orientation": "h", "y": -0.25},
    )

    # 5. Parameter Plateau Heatmap
    sh_mat = np.asarray(out.plateau_excess_sharpe, dtype=np.float64)
    fig_pl = go.Figure(
        data=go.Heatmap(
            z=sh_mat,
            x=[f"Top-{k}" for k in out.plateau_top_k],
            y=[f"{lb:.2f}×" for lb in out.plateau_lb_scale],
            colorscale="Viridis",
            text=[[f"{v:+.2f}" for v in row] for row in sh_mat],
            texttemplate="%{text}",
            textfont={"size": 12},
            hovertemplate="Lookback %{y} | %{x}: Excess Sharpe %{z:+.3f}<extra></extra>",
        )
    )
    fig_pl.update_layout(
        title="Parameter Plateau — Excess Sharpe Across Top-K × Lookback Scale",
        template="plotly_dark",
        paper_bgcolor="#111827",
        plot_bgcolor="#0f172a",
        height=400,
        margin={"l": 70, "r": 25, "t": 50, "b": 50},
    )

    eq_html = fig_eq.to_html(full_html=False, include_plotlyjs="cdn")
    mo_html = fig_mo.to_html(full_html=False, include_plotlyjs=False)
    rs_html = fig_rs.to_html(full_html=False, include_plotlyjs=False)
    st_html = fig_st.to_html(full_html=False, include_plotlyjs=False)
    pl_html = fig_pl.to_html(full_html=False, include_plotlyjs=False)

    table_rows_html = []
    display_entries = [
        ("CUSUM + Vol-Targeted (3-Pod)", cv),
        ("Equal-Weight (3-Pod)", eq),
        ("Dual Momentum Sleeve (15 ETFs)", ms["sleeves"]["dual_momentum"]),
        ("IBS + RSI(2) Sleeve (12 ETFs)", ms["sleeves"]["ibs_rsi2"]),
        ("CS Pooled Meta Sleeve (30 Stocks)", ms["sleeves"]["cs_meta_selector"]),
        ("T+1 Open-to-Open (CUSUM+VT)", st["scenario_2_t1_open_cusum_vt"]),
        ("2× Cost Shock (CUSUM+VT)", st["scenario_3_2x_cost_cusum_vt"]),
        ("Pure-ETF Only (CUSUM+VT)", st["scenario_4_pure_etf_cusum_vt"]),
        ("Ex-Mega-Winners (CUSUM+VT)", st["scenario_5_ex_mega_cusum_vt"]),
        ("SPY Buy & Hold", spy),
    ]
    for label, m in display_entries:
        table_rows_html.append(
            f"<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{m['cagr_pct']:+.2f}%</td>"
            f"<td>{m['ann_vol_pct']:.2f}%</td>"
            f"<td><strong>{m['excess_sharpe']:+.3f}</strong></td>"
            f"<td>{m['total_sharpe']:+.3f}</td>"
            f"<td>{m['sortino']:+.3f}</td>"
            f"<td>{m['max_dd_pct']:.2f}%</td>"
            f"<td>{m['dsr_pct']:.1f}%</td>"
            f"<td>{m['spy_beta']:+.3f}</td>"
            f"<td>{m['ann_turnover_x']:.1f}×</td>"
            f"<td>{m['ann_total_drag_bps']:.0f} bps</td>"
            f"</tr>"
        )

    pbo_display = f"{cpcv['pbo_pct']:.1f}%" if "pbo_pct" in cpcv else "N/A"
    doc_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>US Equities Multi-Strategy — Interactive Tearsheet</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
      background: #0b1120;
      color: #e2e8f0;
      line-height: 1.5;
    }}
    header {{
      padding: 2rem 2.5rem 1.4rem;
      border-bottom: 1px solid #1e293b;
      background: linear-gradient(135deg, #0f172a 0%, #111827 100%);
    }}
    header h1 {{ margin: 0 0 0.35rem; font-size: 1.75rem; letter-spacing: -0.02em; }}
    header p {{ margin: 0; color: #94a3b8; font-size: 0.96rem; max-width: 960px; }}
    main {{ max-width: 1280px; margin: 0 auto; padding: 1.5rem 1.75rem 3rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.5rem;
    }}
    .kpi {{
      background: #111827;
      border: 1px solid #1e293b;
      border-radius: 10px;
      padding: 1rem 1.1rem;
    }}
    .kpi .label {{ font-size: 0.76rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi .value {{ font-size: 1.45rem; font-weight: 700; margin-top: 0.2rem; color: #f8fafc; }}
    .kpi .sub {{ font-size: 0.78rem; color: #14b8a6; margin-top: 0.15rem; }}
    .card {{
      background: #111827;
      border: 1px solid #1e293b;
      border-radius: 12px;
      padding: 0.9rem;
      margin-bottom: 1.25rem;
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 480px), 1fr));
      gap: 1.1rem;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }}
    th, td {{
      padding: 0.62rem 0.65rem;
      text-align: right;
      border-bottom: 1px solid #1e293b;
    }}
    th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
    th {{ color: #94a3b8; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    tr:hover {{ background: #1e293b55; }}
    .notice {{
      background: #1e293b88;
      border-left: 3px solid #f59e0b;
      padding: 0.85rem 1.1rem;
      border-radius: 6px;
      color: #cbd5e1;
      font-size: 0.86rem;
      margin-top: 1.2rem;
    }}
    a {{ color: #38bdf8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    footer {{ text-align: center; color: #64748b; font-size: 0.8rem; padding: 1.5rem; }}
  </style>
</head>
<body>
  <header>
    <h1>US Equities Multi-Strategy Tearsheet</h1>
    <p>Strictly causal bar-by-bar simulation (2016–2026) with zero backfilling, crypto assets excluded, BIL risk-free excess-return evaluation, exact Bailey–López de Prado DSR (K=30, zero discount), margin &amp; short-borrow financing, and six stress audits. <a href="https://github.com/JASN29/us-equities-multistrat">Source Repository &rarr;</a></p>
  </header>
  <main>
    <section class="kpi-grid">
      <div class="kpi"><div class="label">Excess Sharpe (vs BIL)</div><div class="value">{cv['excess_sharpe']:+.3f}</div><div class="sub">Total Sharpe: {cv['total_sharpe']:+.3f}</div></div>
      <div class="kpi"><div class="label">CAGR (Net of Costs)</div><div class="value">{cv['cagr_pct']:+.2f}%</div><div class="sub">SPY: {spy['cagr_pct']:+.2f}% | BIL: {cv['bil_cagr_pct']:+.2f}%</div></div>
      <div class="kpi"><div class="label">Max Drawdown</div><div class="value">-{cv['max_dd_pct']:.2f}%</div><div class="sub">SPY: -{spy['max_dd_pct']:.2f}% | Underwater: {cv['max_underwater_days']}d</div></div>
      <div class="kpi"><div class="label">Exact DSR (K=30)</div><div class="value">{cv['dsr_pct']:.1f}%</div><div class="sub">PSR(0): {cv['psr_zero_pct']:.1f}% | Zero discount</div></div>
      <div class="kpi"><div class="label">Purged CPCV PBO</div><div class="value">{pbo_display}</div><div class="sub">{cpcv.get('n_splits', 0)} splits | 15d purge / 5d embargo</div></div>
      <div class="kpi"><div class="label">SPY Beta / Alpha</div><div class="value">{cv['spy_beta']:+.3f}</div><div class="sub">Jensen Alpha: {cv['jensens_alpha_pct']:+.2f}%/yr</div></div>
    </section>

    <div class="card">{eq_html}</div>
    <div class="card">{st_html}</div>

    <div class="grid-2">
      <div class="card">{mo_html}</div>
      <div class="card">{pl_html}</div>
    </div>

    <div class="card">{rs_html}</div>

    <div class="card" style="overflow-x:auto;">
      <h3 style="margin:0.2rem 0 0.7rem; font-size:1.05rem;">Full Performance &amp; Stress Summary Table (Net of Fees, Margin &amp; Borrow Carry)</h3>
      <table>
        <thead>
          <tr>
            <th>Strategy / Scenario</th>
            <th>CAGR</th>
            <th>Ann Vol</th>
            <th>Excess SR</th>
            <th>Total SR</th>
            <th>Sortino</th>
            <th>Max DD</th>
            <th>DSR (K=30)</th>
            <th>SPY Beta</th>
            <th>Turnover</th>
            <th>Total Drag</th>
          </tr>
        </thead>
        <tbody>{''.join(table_rows_html)}</tbody>
      </table>
    </div>

    <div class="notice">
      <strong>Methodological Transparency &amp; Survivorship-Bias Disclosure:</strong>
      The <code>2024–2026</code> window is labeled honestly as a <em>Recent Regime Holdout</em>, not a sealed out-of-sample test. The 30-stock <code>CrossSectionalPooledMetaSelector</code> universe reflects contemporary liquid US large-caps selected retroactively and therefore exhibits survivorship bias. See Stress Scenario 4 (<em>Pure-ETF Only</em>: excess Sharpe <strong>{st['scenario_4_pure_etf_cusum_vt']['excess_sharpe']:+.3f}</strong>) and Scenario 5 (<em>Ex-Mega-Winners</em> dropping NVDA, AVGO, LLY, META: excess Sharpe <strong>{st['scenario_5_ex_mega_cusum_vt']['excess_sharpe']:+.3f}</strong>) for direct bias-sensitivity bounds.
    </div>
  </main>
  <footer>Copyright &copy; 2026 Juan Sanchez &middot; MIT License &middot; Reproducible research artifact, not investment advice.</footer>
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc_html, encoding="utf-8")


def _print_console_summary(out: StressSuiteOutput) -> None:
    ms = out.metrics_summary
    print("\n" + "=" * 98)
    print("US EQUITIES MULTI-STRATEGY — HEADLINE RESULTS (EXCESS SHARPE OVER BIL, EXACT DSR K=30)")
    print("=" * 98)
    rows = [
        ("SPY Benchmark", ms["benchmarks"]["SPY"]),
        ("BIL Cash", ms["benchmarks"]["BIL"]),
        ("Sleeve: Dual Momentum (15 ETFs)", ms["sleeves"]["dual_momentum"]),
        ("Sleeve: IBS + RSI(2) (12 ETFs)", ms["sleeves"]["ibs_rsi2"]),
        ("Sleeve: CS Pooled Meta (30 Stk)", ms["sleeves"]["cs_meta_selector"]),
        ("Blend: Equal-Weight (3-Pod)", ms["portfolios"]["equal_weight"]),
        ("Blend: Vol-Targeted (3-Pod)", ms["portfolios"]["vol_targeted"]),
        ("Blend: CUSUM + Vol-Targeted", ms["portfolios"]["cusum_vol_targeted"]),
        ("Blend: CUSUM + VT (1.0x Cash)", ms["portfolios"]["cusum_vol_targeted_1x"]),
        ("Stress 2: T+1 Open (CUSUM+VT)", ms["stress_tests"]["scenario_2_t1_open_cusum_vt"]),
        ("Stress 3: 2x Cost (CUSUM+VT)", ms["stress_tests"]["scenario_3_2x_cost_cusum_vt"]),
        ("Stress 4: Pure-ETF (CUSUM+VT)", ms["stress_tests"]["scenario_4_pure_etf_cusum_vt"]),
        ("Stress 5: Ex-Mega (CUSUM+VT)", ms["stress_tests"]["scenario_5_ex_mega_cusum_vt"]),
    ]
    for label, m in rows:
        print(
            f"  {label:<32s} | CAGR={m['cagr_pct']:+6.2f}% | ExSR={m['excess_sharpe']:+6.3f} "
            f"| TotSR={m['total_sharpe']:+6.3f} | DD={m['max_dd_pct']:5.2f}% "
            f"| DSR={m['dsr_pct']:5.1f}% | Beta={m['spy_beta']:+.3f} | Drag={m['ann_total_drag_bps']:5.0f}bps"
        )
    if out.cpcv_pbo is not None:
        c = out.cpcv_pbo
        print(
            f"\n  Purged CPCV ({c['n_splits']} splits, {c['n_configs']} configs, "
            f"{c['purge_days']}d purge / {c['embargo_days']}d embargo): "
            f"PBO = {c['pbo_pct']:.1f}% | OOS Sharpe Mean = {c['oos_sharpe_mean']:+.3f} "
            f"| Min = {c['oos_sharpe_min']:+.3f} | Max = {c['oos_sharpe_max']:+.3f}"
        )
    print("=" * 98)


def _assert_ci_invariants(out: StressSuiteOutput) -> None:
    cv = out.metrics_summary["portfolios"]["cusum_vol_targeted"]
    for key in ("cagr_pct", "excess_sharpe", "total_sharpe", "max_dd_pct", "dsr_pct", "spy_beta"):
        val = float(cv[key])
        if not math.isfinite(val):
            raise AssertionError(f"Non-finite headline metric {key}={val}")
    if cv["trading_days"] < 2000:
        raise AssertionError(f"Unexpectedly short evaluation sample: {cv['trading_days']} days")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run US equities multi-strategy backtest suite.")
    parser.add_argument("--config", type=Path, default=Path("configs/strategy.yaml"))
    parser.add_argument("--ci-check", action="store_true", help="Fast smoke verification without plateau sweep.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    panel = load_parquet_panel(cfg["data"]["parquet_path"])
    out = run_stress_suite(panel, cfg, run_plateau=not args.ci_check)
    _assert_ci_invariants(out)
    _print_console_summary(out)

    if args.ci_check:
        print("CI smoke check PASSED.")
        return

    reports_dir = Path("reports")
    figs_dir = reports_dir / "figures"
    docs_dir = Path("docs")
    figs_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    summary_path = reports_dir / "summary_metrics.json"
    summary_path.write_text(json.dumps(out.metrics_summary, indent=2), encoding="utf-8")

    _plot_equity_and_drawdown(out, figs_dir / "equity_and_drawdown.png")
    _plot_monthly_heatmap(out, figs_dir / "monthly_returns_heatmap.png")
    _plot_rolling_excess_sharpe(out, figs_dir / "rolling_excess_sharpe.png")
    _plot_stress_comparison(out, figs_dir / "stress_test_comparison.png")
    _plot_parameter_plateau(out, figs_dir / "parameter_plateau.png")
    _build_interactive_tearsheet(out, docs_dir / "index.html")

    print(f"\nSaved metrics  -> {summary_path}")
    print(f"Saved 5 PNGs   -> {figs_dir}/")
    print(f"Saved tearsheet -> {docs_dir / 'index.html'}")


if __name__ == "__main__":
    main()
