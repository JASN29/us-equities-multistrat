"""Leak-free portfolio construction: Per-Pod CUSUM drawdown breaker & Moreira-Muir vol targeting."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from equities_multistrat.data_loader import Float64Array
from equities_multistrat.sleeves import SleeveBacktestResult


def _compute_unified_cash_and_financing(
    gross_exposure: Float64Array,
    short_exposure: Float64Array,
    bil_returns: Float64Array,
    *,
    margin_spread_ann_bps: float,
    short_borrow_ann_bps: float,
) -> tuple[Float64Array, Float64Array]:
    """Compute exact unified-account BIL cash carry, margin interest, and short-borrow carry.

    - Idle capital ``max(0, 1.0 - gross_exposure)`` earns actual ``BIL`` daily return.
    - Borrowed capital ``max(0, gross_exposure - 1.0)`` pays ``max(BIL, 0) + margin_spread_ann_bps``.
    - Short notional ``short_exposure`` pays ``short_borrow_ann_bps`` annualized.
    """
    margin_daily_spread = (float(margin_spread_ann_bps) / 1e4) / 252.0
    short_daily_borrow = (float(short_borrow_ann_bps) / 1e4) / 252.0
    idle_cash_w = np.maximum(0.0, 1.0 - gross_exposure)
    borrowed_w = np.maximum(0.0, gross_exposure - 1.0)
    cash_r = idle_cash_w * bil_returns
    margin_cost = borrowed_w * (np.maximum(bil_returns, 0.0) + margin_daily_spread)
    borrow_cost = np.maximum(0.0, short_exposure) * short_daily_borrow
    fin_r = margin_cost + borrow_cost
    return np.asarray(cash_r, dtype=np.float64), np.asarray(fin_r, dtype=np.float64)


def apply_cusum_breaker(
    result: SleeveBacktestResult,
    *,
    k_slack: float = 0.25,
    h_warn: float = 3.2,
    h_alarm: float = 4.8,
    alarm_scale: float = 0.25,
    recover_window: int = 12,
    vol_window: int = 40,
    vol_min_periods: int = 15,
    margin_spread_ann_bps: float = 150.0,
    short_borrow_ann_bps: float = 50.0,
    rebal_cost_bps: float = 5.0,
) -> SleeveBacktestResult:
    """Strictly causal tabular CUSUM drawdown breaker with ``BIL`` cash sweep.

    Fixes every lookahead and financing defect from legacy implementations:
    - Zero ``.bfill()``: rolling volatility uses strictly trailing observations ``< t``.
    - ``scale[t]`` is chosen strictly BEFORE observing bar ``t`` returns.
    - Cash carry, margin interest, and short-borrow carry are recomputed exactly from
      the scaled ``gross_exposure`` and ``short_exposure`` (zero phantom margin drag).
    - Rebalancing cost is charged on ``|scale[t] - scale[t-1]| * gross_exposure[t]``.
    """
    r = np.nan_to_num(result.net_returns, nan=0.0)
    bil = np.nan_to_num(result.bil_returns, nan=0.0)
    n = r.size

    scales = np.ones(n, dtype=np.float64)
    cusum = 0.0
    in_alarm = False
    shadow_buf: list[float] = []

    for t in range(n):
        # 1. Decide bar t risk scale strictly BEFORE observing bar t return.
        if in_alarm:
            scales[t] = float(alarm_scale)
        elif cusum >= h_alarm:
            in_alarm = True
            scales[t] = float(alarm_scale)
            shadow_buf = []
        elif cusum >= h_warn:
            scales[t] = 0.50
        else:
            scales[t] = 1.00

        # 2. Update CUSUM & shadow-recovery buffer strictly AFTER observing bar t.
        ex_r = float(r[t] - bil[t])
        if in_alarm:
            shadow_buf.append(ex_r)
            if (
                len(shadow_buf) >= recover_window
                and float(np.sum(shadow_buf[-recover_window:])) > 0.0
            ):
                in_alarm = False
                cusum = h_warn * 0.50
                shadow_buf = []
        elif t >= vol_min_periods:
            # Trailing realized volatility strictly excluding bar t ([max(0, t-vol_window):t]).
            hist = r[max(0, t - vol_window) : t]
            if hist.size >= vol_min_periods:
                vol_t = max(float(np.std(hist, ddof=1)), 1e-4)
                z = ex_r / vol_t
                cusum = max(0.0, cusum - z - k_slack)

    d_scale = np.abs(np.diff(scales, prepend=scales[0]))
    scale_to = d_scale * result.gross_exposure
    scale_fee = scale_to * (float(rebal_cost_bps) / 1e4)

    scaled_gross_exp = result.gross_exposure * scales
    scaled_net_exp = result.net_exposure * scales
    scaled_short_exp = result.short_exposure * scales

    asset_r = result.asset_returns * scales
    cash_r, fin_r = _compute_unified_cash_and_financing(
        scaled_gross_exp,
        scaled_short_exp,
        bil,
        margin_spread_ann_bps=margin_spread_ann_bps,
        short_borrow_ann_bps=short_borrow_ann_bps,
    )
    gross_r = asset_r + cash_r
    fee_r = result.trading_fee_returns * scales + scale_fee
    net_r = gross_r - fee_r - fin_r
    long_asset_r = result.long_returns - result.cash_carry_returns

    return SleeveBacktestResult(
        name=f"{result.name}_cusum",
        dates=result.dates,
        symbols=result.symbols,
        weights=result.weights * scales[:, None],
        net_returns=net_r,
        gross_returns=gross_r,
        asset_returns=asset_r,
        cash_carry_returns=cash_r,
        trading_fee_returns=fee_r,
        financing_returns=fin_r,
        long_returns=long_asset_r * scales + cash_r,
        short_returns=result.short_returns * scales,
        gross_exposure=scaled_gross_exp,
        net_exposure=scaled_net_exp,
        short_exposure=scaled_short_exp,
        turnover=result.turnover * scales + scale_to,
        bil_returns=bil,
        fill_mode=result.fill_mode,
        metadata={
            **(result.metadata or {}),
            "cusum_alarm_days": int(np.sum(scales <= float(alarm_scale) + 1e-6)),
            "cusum_warn_days": int(
                np.sum((scales > float(alarm_scale) + 1e-6) & (scales < 0.99))
            ),
            "cusum_avg_scale": round(float(np.mean(scales)), 4),
        },
    )


def build_equal_weight_portfolio(
    pods: Sequence[SleeveBacktestResult],
    *,
    name: str = "equal_weight_blend",
    margin_spread_ann_bps: float = 150.0,
    short_borrow_ann_bps: float = 50.0,
) -> SleeveBacktestResult:
    """Static ``1/N`` equal-weight blend across aligned sleeves with unified cash/margin pooling."""
    if not pods:
        raise ValueError("build_equal_weight_portfolio requires at least 1 sleeve")
    n_p = len(pods)
    n_t = pods[0].net_returns.size
    dates = pods[0].dates
    bil = np.nan_to_num(pods[0].bil_returns, nan=0.0)
    w_eq = 1.0 / float(n_p)

    for p in pods[1:]:
        if p.net_returns.size != n_t or not p.dates.equals(dates):
            raise ValueError("All sleeves must share identical aligned dates")

    asset_r = np.zeros(n_t, dtype=np.float64)
    fee_r = np.zeros(n_t, dtype=np.float64)
    long_asset_r = np.zeros(n_t, dtype=np.float64)
    short_r = np.zeros(n_t, dtype=np.float64)
    g_exp = np.zeros(n_t, dtype=np.float64)
    n_exp = np.zeros(n_t, dtype=np.float64)
    s_exp = np.zeros(n_t, dtype=np.float64)
    turn = np.zeros(n_t, dtype=np.float64)

    for p in pods:
        p_cash = np.nan_to_num(p.cash_carry_returns, nan=0.0)
        asset_r += w_eq * np.nan_to_num(p.asset_returns, nan=0.0)
        fee_r += w_eq * np.nan_to_num(p.trading_fee_returns, nan=0.0)
        long_asset_r += w_eq * (np.nan_to_num(p.long_returns, nan=0.0) - p_cash)
        short_r += w_eq * np.nan_to_num(p.short_returns, nan=0.0)
        g_exp += w_eq * np.nan_to_num(p.gross_exposure, nan=0.0)
        n_exp += w_eq * np.nan_to_num(p.net_exposure, nan=0.0)
        s_exp += w_eq * np.nan_to_num(p.short_exposure, nan=0.0)
        turn += w_eq * np.nan_to_num(p.turnover, nan=0.0)

    cash_r, fin_r = _compute_unified_cash_and_financing(
        g_exp,
        s_exp,
        bil,
        margin_spread_ann_bps=margin_spread_ann_bps,
        short_borrow_ann_bps=short_borrow_ann_bps,
    )
    gross_r = asset_r + cash_r
    net_r = gross_r - fee_r - fin_r

    return SleeveBacktestResult(
        name=name,
        dates=dates,
        symbols=tuple(p.name for p in pods),
        weights=np.full((n_t, n_p), w_eq, dtype=np.float64),
        net_returns=net_r,
        gross_returns=gross_r,
        asset_returns=asset_r,
        cash_carry_returns=cash_r,
        trading_fee_returns=fee_r,
        financing_returns=fin_r,
        long_returns=long_asset_r + cash_r,
        short_returns=short_r,
        gross_exposure=g_exp,
        net_exposure=n_exp,
        short_exposure=s_exp,
        turnover=turn,
        bil_returns=bil,
        fill_mode=pods[0].fill_mode,
        metadata={"pod_names": [p.name for p in pods], "pod_weights": [round(w_eq, 4)] * n_p},
    )


def build_vol_targeted_portfolio(
    pods: Sequence[SleeveBacktestResult],
    *,
    name: str = "vol_targeted_blend",
    target_ann_vol: float = 0.115,
    max_leverage: float = 1.30,
    min_scale: float = 0.35,
    fast_vol_span: int = 10,
    slow_vol_span: int = 40,
    pod_vol_window: int = 40,
    pod_vol_min_periods: int = 15,
    pod_rebal_days: int = 5,
    pod_min_weight: float | None = None,
    pod_max_weight: float | None = None,
    margin_spread_ann_bps: float = 150.0,
    short_borrow_ann_bps: float = 50.0,
    rebal_cost_bps: float = 5.0,
) -> SleeveBacktestResult:
    """Strictly causal inverse-vol risk-parity & Moreira-Muir volatility-targeted combiner.

    Zero ``.bfill()``, zero lookahead, and unified self-financing cash/margin accounting:
    - Pod weights at bar ``t`` use trailing pod return volatilities strictly from ``< t``.
    - Fast/slow portfolio volatility estimates at bar ``t`` update strictly AFTER bar ``t``
      realizes, using online causal EWMA recursion.
    - Idle portfolio capital ``max(0, 1.0 - port_gross_exp)`` earns ``BIL``; borrowed capital
      ``max(0, port_gross_exp - 1.0)`` pays ``max(BIL, 0) + margin_spread_ann_bps``; short
      notional ``port_short_exp`` pays ``short_borrow_ann_bps``.
    - Rebalancing cost is charged on every pod-weight and vol-scale adjustment.
    """
    if not pods:
        raise ValueError("build_vol_targeted_portfolio requires at least 1 sleeve")
    n_p = len(pods)
    n_t = pods[0].net_returns.size
    dates = pods[0].dates
    bil = np.nan_to_num(pods[0].bil_returns, nan=0.0)

    for p in pods[1:]:
        if p.net_returns.size != n_t or not p.dates.equals(dates):
            raise ValueError("All sleeves must share identical aligned dates")

    net_mat = np.column_stack([np.nan_to_num(p.net_returns, nan=0.0) for p in pods])
    asset_mat = np.column_stack([np.nan_to_num(p.asset_returns, nan=0.0) for p in pods])
    cash_mat = np.column_stack([np.nan_to_num(p.cash_carry_returns, nan=0.0) for p in pods])
    fee_mat = np.column_stack([np.nan_to_num(p.trading_fee_returns, nan=0.0) for p in pods])
    long_mat = np.column_stack([np.nan_to_num(p.long_returns, nan=0.0) for p in pods])
    short_mat = np.column_stack([np.nan_to_num(p.short_returns, nan=0.0) for p in pods])
    ge_mat = np.column_stack([np.nan_to_num(p.gross_exposure, nan=0.0) for p in pods])
    ne_mat = np.column_stack([np.nan_to_num(p.net_exposure, nan=0.0) for p in pods])
    se_mat = np.column_stack([np.nan_to_num(p.short_exposure, nan=0.0) for p in pods])
    to_mat = np.column_stack([np.nan_to_num(p.turnover, nan=0.0) for p in pods])

    # Default weight bounds scale naturally with N (for N=3: [0.22, 0.46]; N=2: [0.33, 0.69])
    lo_w = float(pod_min_weight) if pod_min_weight is not None else min(1.0 / n_p, 0.66 / n_p)
    hi_w = float(pod_max_weight) if pod_max_weight is not None else max(1.0 / n_p, min(1.0, 1.38 / n_p))

    alpha_fast = 2.0 / (float(max(2, fast_vol_span)) + 1.0)
    alpha_slow = 2.0 / (float(max(2, slow_vol_span)) + 1.0)
    init_var = (0.12 / math.sqrt(252.0)) ** 2
    fast_mean: float | None = None
    slow_mean: float | None = None
    fast_var = init_var
    slow_var = init_var

    w_pods: Float64Array = np.full((n_t, n_p), 1.0 / float(n_p), dtype=np.float64)
    scales: Float64Array = np.ones(n_t, dtype=np.float64)

    for t in range(n_t):
        # 1. Decide pod weights strictly from returns < t
        if t == 0:
            w_pods[t] = 1.0 / float(n_p)
        elif n_p > 1 and t % pod_rebal_days == 0 and t >= pod_vol_min_periods:
            p_vols = np.empty(n_p, dtype=np.float64)
            for j in range(n_p):
                hist = net_mat[max(0, t - pod_vol_window) : t, j]
                pv = float(np.std(hist, ddof=1) * math.sqrt(252.0))
                p_vols[j] = float(np.clip(pv, 0.05, 0.45))
            inv_v = 1.0 / p_vols
            w_raw = inv_v / (float(np.sum(inv_v)) + 1e-8)
            w_raw = np.clip(w_raw, lo_w, hi_w)
            w_raw = w_raw / (float(np.sum(w_raw)) + 1e-8)
            w_pods[t] = 0.65 * w_raw + 0.35 * w_pods[t - 1]
        else:
            w_pods[t] = w_pods[t - 1]

        # 2. Decide portfolio vol-target scale strictly from EWMA state updated through t-1
        if t < 5:
            scales[t] = min(1.0, float(max_leverage))
        else:
            fast_v = math.sqrt(max(fast_var, 1e-12)) * math.sqrt(252.0)
            slow_v = math.sqrt(max(slow_var, 1e-12)) * math.sqrt(252.0)
            eff_v = float(np.clip(max(fast_v, 0.85 * slow_v), 0.04, 0.65))
            raw_s = float(np.clip(target_ann_vol / eff_v, min_scale, max_leverage))
            # Asymmetric reaction: fast de-risking on spikes, gradual recovery afterward
            alpha_s = 0.75 if raw_s < scales[t - 1] else 0.30
            scales[t] = alpha_s * raw_s + (1.0 - alpha_s) * scales[t - 1]

        # 3. Update online causal vol trackers strictly AFTER observing bar t return
        raw_r_t = float(np.dot(w_pods[t], net_mat[t]))
        if fast_mean is None or slow_mean is None:
            fast_mean = raw_r_t
            slow_mean = raw_r_t
            fast_var = init_var
            slow_var = init_var
        else:
            df = raw_r_t - fast_mean
            fast_mean = (1.0 - alpha_fast) * fast_mean + alpha_fast * raw_r_t
            fast_var = (1.0 - alpha_fast) * fast_var + alpha_fast * (df * df)
            ds = raw_r_t - slow_mean
            slow_mean = (1.0 - alpha_slow) * slow_mean + alpha_slow * raw_r_t
            slow_var = (1.0 - alpha_slow) * slow_var + alpha_slow * (ds * ds)

    eff_w = w_pods * scales[:, None]
    d_w = np.abs(np.diff(eff_w, axis=0, prepend=eff_w[0:1]))
    rebal_to = np.sum(d_w * ge_mat, axis=1)
    rebal_fee = rebal_to * (float(rebal_cost_bps) / 1e4)

    port_ge = np.sum(eff_w * ge_mat, axis=1)
    port_ne = np.sum(eff_w * ne_mat, axis=1)
    port_se = np.sum(eff_w * se_mat, axis=1)
    cash_r, fin_r = _compute_unified_cash_and_financing(
        port_ge,
        port_se,
        bil,
        margin_spread_ann_bps=margin_spread_ann_bps,
        short_borrow_ann_bps=short_borrow_ann_bps,
    )

    asset_r = np.sum(eff_w * asset_mat, axis=1)
    gross_r = asset_r + cash_r
    fee_r = np.sum(eff_w * fee_mat, axis=1) + rebal_fee
    net_r = gross_r - fee_r - fin_r
    long_asset_mat = long_mat - cash_mat

    avg_w = [round(float(np.mean(w_pods[:, j])), 4) for j in range(n_p)]
    return SleeveBacktestResult(
        name=name,
        dates=dates,
        symbols=tuple(p.name for p in pods),
        weights=eff_w,
        net_returns=net_r,
        gross_returns=gross_r,
        asset_returns=asset_r,
        cash_carry_returns=cash_r,
        trading_fee_returns=fee_r,
        financing_returns=fin_r,
        long_returns=np.sum(eff_w * long_asset_mat, axis=1) + cash_r,
        short_returns=np.sum(eff_w * short_mat, axis=1),
        gross_exposure=port_ge,
        net_exposure=port_ne,
        short_exposure=port_se,
        turnover=np.sum(eff_w * to_mat, axis=1) + rebal_to,
        bil_returns=bil,
        fill_mode=pods[0].fill_mode,
        metadata={
            "pod_names": [p.name for p in pods],
            "avg_pod_weights": avg_w,
            "avg_vol_scale": round(float(np.mean(scales)), 4),
            "min_vol_scale": round(float(np.min(scales)), 4),
            "max_vol_scale": round(float(np.max(scales)), 4),
            "target_ann_vol": float(target_ann_vol),
            "max_leverage": float(max_leverage),
        },
    )
