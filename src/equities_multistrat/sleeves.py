"""Strictly causal bar-by-bar US equities & ETF strategy sleeves.

All three sleeves share a unified stateful interface (``reset()``, ``step(bar)``,
``run_backtest(...)``) so historical simulations and live bar-by-bar execution
use the exact same state machine with zero backfilling or lookahead leakage.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from equities_multistrat.data_loader import (
    DEFAULT_SECTOR_MAP,
    IBS_EQUITIES_12,
    MACRO_EQUITIES_15,
    STOCKS_30,
    EquityPanel,
    FillMode,
    Float64Array,
    assert_no_crypto_symbols,
)


@dataclass(frozen=True)
class EquityBarSnapshot:
    """Single daily bar snapshot across a sleeve's investable universe."""

    close: Mapping[str, float]
    high: Mapping[str, float] | None = None
    low: Mapping[str, float] | None = None
    bil_return: float = 0.0
    spy_close: float | None = None


@dataclass(frozen=True)
class SleeveBacktestResult:
    """Standardized return and exposure decomposition for a sleeve or portfolio."""

    name: str
    dates: pd.DatetimeIndex
    symbols: tuple[str, ...]
    weights: Float64Array  # Target weights decided at bar t close, shape (T, N)
    net_returns: Float64Array
    gross_returns: Float64Array  # asset_returns + cash_carry_returns
    asset_returns: Float64Array
    cash_carry_returns: Float64Array
    trading_fee_returns: Float64Array
    financing_returns: Float64Array  # margin interest + short borrow cost
    long_returns: Float64Array
    short_returns: Float64Array
    gross_exposure: Float64Array
    net_exposure: Float64Array
    short_exposure: Float64Array
    turnover: Float64Array
    bil_returns: Float64Array
    fill_mode: FillMode = "close_to_close"
    metadata: dict[str, object] | None = None

    @property
    def excess_returns(self) -> Float64Array:
        """Net return in excess of the BIL risk-free cash benchmark."""
        diff: Float64Array = np.asarray(self.net_returns - self.bil_returns, dtype=np.float64)
        return diff

    @property
    def total_drag_returns(self) -> Float64Array:
        """Sum of explicit trading fees and financing/borrow carry."""
        drag: Float64Array = np.asarray(
            self.trading_fee_returns + self.financing_returns, dtype=np.float64
        )
        return drag


class _CausalEWMAState:
    """Exact online EWMA mean and variance (zero lookahead, zero backfilling)."""

    def __init__(self, span: int, *, init_var: float = 0.0001) -> None:
        self.alpha = 2.0 / (float(max(2, span)) + 1.0)
        self.init_var = float(init_var)
        self.mean: float | None = None
        self.var: float = float(init_var)
        self.count: int = 0

    def update(self, x: float) -> tuple[float, float]:
        if not math.isfinite(x):
            return (self.mean if self.mean is not None else 0.0), math.sqrt(max(self.var, 1e-12))
        self.count += 1
        if self.mean is None:
            self.mean = x
            self.var = self.init_var
        else:
            diff = x - self.mean
            self.mean = (1.0 - self.alpha) * self.mean + self.alpha * x
            self.var = (1.0 - self.alpha) * self.var + self.alpha * (diff * diff)
        return self.mean, math.sqrt(max(self.var, 1e-12))


def _filter_symbols(symbols: Sequence[str], exclude_symbols: Sequence[str] | None) -> tuple[str, ...]:
    excluded = {s.strip().upper() for s in (exclude_symbols or ())}
    filtered = tuple(s for s in symbols if s.strip().upper() not in excluded)
    assert_no_crypto_symbols(filtered)
    return filtered


class DualMomentumSleeve:
    """Causal Antonacci Dual-Momentum sleeve with trailing Moreira-Muir volatility scaling.

    Trades 15 macro & sector ETFs (crypto strictly excluded), measuring absolute momentum
    relative to ``BIL`` T-bills across 1m/3m/6m lookbacks, plus a defensive ``TLT`` short
    only during confirmed rising-rate downtrends.
    """

    sleeve_id = "equities_dual_momentum"

    def __init__(
        self,
        symbols: Sequence[str] = MACRO_EQUITIES_15,
        *,
        exclude_symbols: Sequence[str] | None = None,
        target_vol: float = 0.12,
        top_n: int = 5,
        rebal_days: int = 5,
        lb_scale: float = 1.0,
        gross_cap: float = 1.30,
    ) -> None:
        self.symbols = _filter_symbols(symbols, exclude_symbols)
        if not self.symbols:
            raise ValueError("DualMomentumSleeve requires at least 1 symbol")
        self.target_vol = float(target_vol)
        self.top_n = max(1, int(top_n))
        self.rebal_days = max(1, int(rebal_days))
        self.lb_scale = float(lb_scale)
        self.lb1 = max(10, int(round(21.0 * self.lb_scale)))
        self.lb2 = max(30, int(round(63.0 * self.lb_scale)))
        self.lb3 = max(60, int(round(126.0 * self.lb_scale)))
        self.gross_cap = float(gross_cap)
        self.reset()

    def reset(self) -> None:
        n = len(self.symbols)
        self._step = 0
        self._close_hist: list[list[float]] = [[] for _ in range(n)]
        self._bil_cum: list[float] = [1.0]
        self._vol_ewm = [
            _CausalEWMAState(20, init_var=(0.18 / math.sqrt(252.0)) ** 2) for _ in range(n)
        ]
        self._ema_fast = [_CausalEWMAState(self.lb1) for _ in range(n)]
        self._ema_med = [_CausalEWMAState(self.lb2) for _ in range(n)]
        self._ema_slow = [_CausalEWMAState(self.lb3) for _ in range(n)]
        self._weights: Float64Array = np.zeros(n, dtype=np.float64)
        self._port_ret_hist: list[float] = []

    def step(self, bar: EquityBarSnapshot) -> dict[str, float]:
        """Advance state causally by 1 daily bar and return target weights."""
        n = len(self.symbols)
        r_vec = np.zeros(n, dtype=np.float64)

        for i, sym in enumerate(self.symbols):
            c_val = float(bar.close.get(sym, float("nan")))
            hist = self._close_hist[i]
            if (
                hist
                and math.isfinite(c_val)
                and c_val > 0.0
                and math.isfinite(hist[-1])
                and hist[-1] > 0.0
            ):
                r_vec[i] = (c_val - hist[-1]) / hist[-1]
            hist.append(c_val)
            if math.isfinite(c_val) and c_val > 0.0:
                self._ema_fast[i].update(c_val)
                self._ema_med[i].update(c_val)
                self._ema_slow[i].update(c_val)
            self._vol_ewm[i].update(float(r_vec[i]))

        port_r = float(np.dot(self._weights, r_vec))
        self._port_ret_hist.append(port_r)
        next_bil = self._bil_cum[-1] * (1.0 + float(bar.bil_return))
        self._bil_cum.append(next_bil)

        t = self._step
        self._step += 1

        warmup = self.lb3 + 5
        if t < warmup or (t - warmup) % self.rebal_days != 0:
            return {sym: float(self._weights[i]) for i, sym in enumerate(self.symbols)}

        scores = np.zeros(n, dtype=np.float64)
        vols = np.full(n, 0.18, dtype=np.float64)
        tlt_short = np.zeros(n, dtype=bool)
        bil_now = self._bil_cum[-1]

        for i, sym in enumerate(self.symbols):
            hist = self._close_hist[i]
            c_now = hist[-1]
            c_lb1 = hist[-1 - self.lb1]
            c_lb2 = hist[-1 - self.lb2]
            c_lb3 = hist[-1 - self.lb3]
            if not (
                math.isfinite(c_now)
                and c_now > 0.0
                and math.isfinite(c_lb1)
                and c_lb1 > 0.0
                and math.isfinite(c_lb2)
                and c_lb2 > 0.0
                and math.isfinite(c_lb3)
                and c_lb3 > 0.0
            ):
                continue

            daily_v = math.sqrt(max(self._vol_ewm[i].var, 1e-12))
            ann_v = float(np.clip(daily_v * math.sqrt(252.0), 0.05, 1.40))
            vols[i] = ann_v
            dv = max(ann_v / math.sqrt(252.0), 0.003)

            ex1 = (c_now / c_lb1 - 1.0) - (bil_now / self._bil_cum[-1 - self.lb1] - 1.0)
            ex2 = (c_now / c_lb2 - 1.0) - (bil_now / self._bil_cum[-1 - self.lb2] - 1.0)
            ex3 = (c_now / c_lb3 - 1.0) - (bil_now / self._bil_cum[-1 - self.lb3] - 1.0)
            s_val = (
                0.30 * math.tanh(ex1 / (dv * math.sqrt(float(self.lb1))))
                + 0.40 * math.tanh(ex2 / (dv * math.sqrt(float(self.lb2))))
                + 0.30 * math.tanh(ex3 / (dv * math.sqrt(float(self.lb3))))
            )

            e_fast = self._ema_fast[i].mean or 0.0
            e_med = self._ema_med[i].mean or 0.0
            e_slow = self._ema_slow[i].mean or 0.0

            if c_now > e_med and e_fast > e_slow and s_val > 0.08:
                scores[i] = s_val
            elif sym == "TLT" and c_now < e_slow and ex2 < -0.02 and s_val < -0.20:
                scores[i] = s_val
                tlt_short[i] = True

        w_raw = np.zeros(n, dtype=np.float64)
        pos_idx = [i for i in range(n) if scores[i] > 0.10]
        pos_idx.sort(key=lambda idx: float(scores[idx]), reverse=True)
        chosen = pos_idx[: self.top_n]
        if chosen:
            raw_inv = np.array([scores[i] / vols[i] for i in chosen], dtype=np.float64)
            raw_inv = raw_inv / (float(np.sum(raw_inv)) + 1e-8)
            for k_i, idx_g in enumerate(chosen):
                cap_v = (self.target_vol / math.sqrt(float(len(chosen)))) / vols[idx_g]
                w_raw[idx_g] = float(np.clip(raw_inv[k_i] * 1.15, 0.0, min(0.30, cap_v * 1.35)))

        for i in range(n):
            if tlt_short[i]:
                w_raw[i] = -float(np.clip((0.05 / vols[i]) * abs(float(scores[i])), 0.0, 0.22))

        # Trailing 25-bar realized portfolio volatility scaler (strictly causal)
        recent = np.asarray(self._port_ret_hist[-25:], dtype=np.float64)
        if recent.size >= 10:
            recent_pv = float(np.std(recent, ddof=1) * math.sqrt(252.0))
            if recent_pv > 0.04:
                v_scale = float(np.clip(self.target_vol / recent_pv, 0.55, 1.30))
                w_raw = w_raw * v_scale

        g_now = float(np.sum(np.abs(w_raw)))
        if g_now > self.gross_cap:
            w_raw = w_raw * (self.gross_cap / g_now)

        self._weights = 0.70 * w_raw + 0.30 * self._weights
        return {sym: float(self._weights[i]) for i, sym in enumerate(self.symbols)}

    def run_backtest(
        self,
        panel: EquityPanel,
        *,
        eval_start: str | None = None,
        fill_mode: FillMode = "close_to_close",
        cost_bps: float = 4.0,
        margin_spread_ann_bps: float = 150.0,
        short_borrow_ann_bps: float = 50.0,
    ) -> SleeveBacktestResult:
        return _run_panel_backtest(
            sleeve=self,
            panel=panel,
            eval_start=eval_start,
            fill_mode=fill_mode,
            cost_bps=cost_bps,
            margin_spread_ann_bps=margin_spread_ann_bps,
            short_borrow_ann_bps=short_borrow_ann_bps,
        )


class IBSRSI2Sleeve:
    """Causal Internal Bar Strength (IBS) + Connors RSI(2) liquidity-provision sleeve.

    Trades 12 liquid ETFs, supporting both Close-to-Close and T+1 Open-to-Open execution.
    """

    sleeve_id = "equities_ibs_rsi2"

    def __init__(
        self,
        symbols: Sequence[str] = IBS_EQUITIES_12,
        *,
        exclude_symbols: Sequence[str] | None = None,
        ibs_entry: float = 0.18,
        rsi2_entry: float = 22.0,
        ibs_exit: float = 0.76,
        gross_cap: float = 1.25,
    ) -> None:
        self.symbols = _filter_symbols(symbols, exclude_symbols)
        if not self.symbols:
            raise ValueError("IBSRSI2Sleeve requires at least 1 symbol")
        self.ibs_entry = float(ibs_entry)
        self.rsi2_entry = float(rsi2_entry)
        self.ibs_exit = float(ibs_exit)
        self.gross_cap = float(gross_cap)
        self.reset()

    def reset(self) -> None:
        n = len(self.symbols)
        self._step = 0
        self._close_hist: list[list[float]] = [[] for _ in range(n)]
        self._prev_high: Float64Array = np.full(n, np.nan, dtype=np.float64)
        self._prev_low: Float64Array = np.full(n, np.nan, dtype=np.float64)
        self._ema150 = [_CausalEWMAState(150) for _ in range(n)]
        self._vol_ewm = [
            _CausalEWMAState(20, init_var=(0.18 / math.sqrt(252.0)) ** 2) for _ in range(n)
        ]
        self._rsi_up: Float64Array = np.zeros(n, dtype=np.float64)
        self._rsi_dn: Float64Array = np.zeros(n, dtype=np.float64)
        self._state: Float64Array = np.zeros(n, dtype=np.float64)
        self._hold_days: NDArray[np.int64] = np.zeros(n, dtype=np.int64)
        self._weights: Float64Array = np.zeros(n, dtype=np.float64)

    def step(self, bar: EquityBarSnapshot) -> dict[str, float]:
        """Advance IBS + RSI(2) state machine causally by 1 daily bar."""
        n = len(self.symbols)
        t = self._step
        self._step += 1

        vols = np.full(n, 0.18, dtype=np.float64)
        for i, sym in enumerate(self.symbols):
            c_t = float(bar.close.get(sym, float("nan")))
            h_t = float((bar.high or {}).get(sym, c_t))
            l_t = float((bar.low or {}).get(sym, c_t))
            valid = math.isfinite(c_t) and c_t > 0.0 and math.isfinite(h_t) and math.isfinite(l_t)

            hist = self._close_hist[i]
            prev_c = hist[-1] if hist else float("nan")
            hist.append(c_t)

            if valid and math.isfinite(prev_c) and prev_c > 0.0:
                ret = (c_t - prev_c) / prev_c
                diff = c_t - prev_c
            else:
                ret = 0.0
                diff = 0.0

            if valid:
                self._ema150[i].update(c_t)
            self._vol_ewm[i].update(ret)
            ann_v = float(
                np.clip(math.sqrt(max(self._vol_ewm[i].var, 1e-12)) * math.sqrt(252.0), 0.07, 0.65)
            )
            vols[i] = ann_v

            # Causal Connors RSI(2) with Wilder-style smoothing alpha=0.5
            up = max(diff, 0.0)
            dn = max(-diff, 0.0)
            self._rsi_up[i] = 0.5 * self._rsi_up[i] + 0.5 * up
            self._rsi_dn[i] = 0.5 * self._rsi_dn[i] + 0.5 * dn
            rs = float(self._rsi_up[i]) / (float(self._rsi_dn[i]) + 1e-8)
            rsi2 = 100.0 - 100.0 / (1.0 + rs)

            if (
                t >= 150
                and valid
                and math.isfinite(self._prev_high[i])
                and math.isfinite(self._prev_low[i])
            ):
                rng = max(h_t - l_t, c_t * 1e-5)
                ibs = float(np.clip((c_t - l_t) / rng, 0.0, 1.0))
                ma5_vals = [x for x in hist[-5:] if math.isfinite(x)]
                ma5 = float(np.mean(ma5_vals)) if ma5_vals else c_t
                ema150 = self._ema150[i].mean or c_t
                is_bull = c_t >= ema150 * 0.96
                is_bear = c_t < ema150 * 0.97

                if self._state[i] > 0.0:
                    self._hold_days[i] += 1
                    if ibs >= self.ibs_exit or c_t > self._prev_high[i] or self._hold_days[i] >= 6:
                        self._state[i] = 0.0
                        self._hold_days[i] = 0
                elif self._state[i] < 0.0:
                    self._hold_days[i] += 1
                    if (
                        ibs <= (1.0 - self.ibs_exit)
                        or c_t < self._prev_low[i]
                        or self._hold_days[i] >= 5
                    ):
                        self._state[i] = 0.0
                        self._hold_days[i] = 0
                else:
                    if (
                        is_bull
                        and ibs <= self.ibs_entry
                        and rsi2 <= self.rsi2_entry
                        and c_t < ma5
                    ):
                        self._state[i] = 1.0
                        self._hold_days[i] = 0
                    elif (
                        is_bear
                        and ibs >= (1.0 - self.ibs_entry)
                        and rsi2 >= (100.0 - self.rsi2_entry)
                        and c_t > ma5
                    ):
                        self._state[i] = -0.65
                        self._hold_days[i] = 0
            elif not valid:
                self._state[i] = 0.0
                self._hold_days[i] = 0

            if valid:
                self._prev_high[i] = h_t
                self._prev_low[i] = l_t

        w_raw = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if abs(self._state[i]) > 0.0:
                w_raw[i] = self._state[i] * float(np.clip(0.055 / vols[i], 0.08, 0.30))
        g_now = float(np.sum(np.abs(w_raw)))
        if g_now > self.gross_cap:
            w_raw = w_raw * (self.gross_cap / g_now)

        self._weights = w_raw
        return {sym: float(self._weights[i]) for i, sym in enumerate(self.symbols)}

    def run_backtest(
        self,
        panel: EquityPanel,
        *,
        eval_start: str | None = None,
        fill_mode: FillMode = "close_to_close",
        cost_bps: float = 4.0,
        margin_spread_ann_bps: float = 150.0,
        short_borrow_ann_bps: float = 50.0,
    ) -> SleeveBacktestResult:
        return _run_panel_backtest(
            sleeve=self,
            panel=panel,
            eval_start=eval_start,
            fill_mode=fill_mode,
            cost_bps=cost_bps,
            margin_spread_ann_bps=margin_spread_ann_bps,
            short_borrow_ann_bps=short_borrow_ann_bps,
        )


class CrossSectionalPooledMetaSelector:
    """Causal 30-stock pooled L2-regularized logistic meta-selector.

    Scans 30 large-cap US equities across 6 sectors, extracts 5 standardized causal
    features per stock, periodically refits a pooled L2-regularized logistic model
    strictly on purged history ``[..t - purge_gap_days]`` (default 15-day purge gap
    for a 10-day forward relative-outperformance label), and allocates inverse-vol
    weights to the Top-K setups capped at ``max_per_sector`` per sector.
    """

    sleeve_id = "equities_cs_pooled_meta"

    def __init__(
        self,
        symbols: Sequence[str] = STOCKS_30,
        *,
        exclude_symbols: Sequence[str] | None = None,
        sector_map: Mapping[str, str] | None = None,
        top_k: int = 6,
        max_per_sector: int = 2,
        rebal_days: int = 10,
        refit_every_days: int = 63,
        purge_gap_days: int = 15,
        label_horizon_days: int = 10,
        lb_scale: float = 1.0,
        l2_penalty: float = 0.35,
        learning_rate: float = 0.08,
        n_iter: int = 45,
    ) -> None:
        self.symbols = _filter_symbols(symbols, exclude_symbols)
        if len(self.symbols) < 2:
            raise ValueError("CrossSectionalPooledMetaSelector requires at least 2 symbols")
        self.sector_map = dict(sector_map or DEFAULT_SECTOR_MAP)
        self.top_k = max(1, int(top_k))
        self.max_per_sector = max(1, int(max_per_sector))
        self.rebal_days = max(1, int(rebal_days))
        self.refit_every_days = max(10, int(refit_every_days))
        self.label_horizon_days = max(1, int(label_horizon_days))
        self.purge_gap_days = max(self.label_horizon_days + 1, int(purge_gap_days))
        self.lb_scale = float(lb_scale)
        self.lb_short = max(35, int(round(63.0 * self.lb_scale)))
        self.lb_long = max(70, int(round(126.0 * self.lb_scale)))
        self.l2_penalty = float(l2_penalty)
        self.learning_rate = float(learning_rate)
        self.n_iter = max(1, int(n_iter))
        self._prior_w: Float64Array = np.array([0.30, 0.30, 0.12, 0.15, 0.05], dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        n = len(self.symbols)
        self._step = 0
        self._close_hist: list[list[float]] = [[] for _ in range(n)]
        self._spy_hist: list[float] = []
        self._spy_ema200 = _CausalEWMAState(200)
        self._spy_vol = _CausalEWMAState(20, init_var=(0.16 / math.sqrt(252.0)) ** 2)
        self._ema100 = [_CausalEWMAState(100) for _ in range(n)]
        self._vol30 = [
            _CausalEWMAState(30, init_var=(0.24 / math.sqrt(252.0)) ** 2) for _ in range(n)
        ]
        self._feat_hist: list[Float64Array] = []
        self._ema100_hist: list[Float64Array] = []
        self._meta_w: Float64Array = np.array([0.35, 0.35, 0.15, 0.15, 0.05], dtype=np.float64)
        self._meta_b = 0.0
        self._last_fit_step = -999
        self._weights: Float64Array = np.zeros(n, dtype=np.float64)

    def _refit_purged_meta_model(self, t: int) -> None:
        """Refit L2-regularized logistic model strictly on purged past ``[..t - purge_gap]``."""
        n = len(self.symbols)
        start_tr = max(self.lb_long + 10, t - 750)
        end_tr = t - self.purge_gap_days
        if end_tr <= start_tr:
            return

        x_rows: list[Float64Array] = []
        y_rows: list[float] = []
        h = self.label_horizon_days
        for tau in range(start_tr, end_tr, 5):
            if tau + h >= t:
                break
            spy_now = self._spy_hist[tau]
            spy_fut_p = self._spy_hist[tau + h]
            if not (math.isfinite(spy_now) and spy_now > 0.0 and math.isfinite(spy_fut_p)):
                continue
            spy_fut = (spy_fut_p / spy_now) - 1.0
            f_tau = self._feat_hist[tau]
            ema_tau = self._ema100_hist[tau]
            for i in range(n):
                c0 = self._close_hist[i][tau]
                c1 = self._close_hist[i][tau + h]
                if math.isfinite(c0) and c0 > 0.0 and math.isfinite(c1) and c0 > float(ema_tau[i]):
                    fv = f_tau[i]
                    if np.any(fv != 0.0):
                        x_rows.append(fv)
                        y_rows.append(1.0 if ((c1 / c0 - 1.0) > spy_fut) else 0.0)

        if len(x_rows) < 60:
            return

        x_tr = np.vstack(x_rows)
        y_tr = np.asarray(y_rows, dtype=np.float64)
        w_opt = self._prior_w.copy()
        b_opt = 0.0
        n_obs = float(y_tr.size)
        for _ in range(self.n_iter):
            lg = np.clip(x_tr @ w_opt + b_opt, -10.0, 10.0)
            pr = 1.0 / (1.0 + np.exp(-lg))
            err = pr - y_tr
            grad_w = (x_tr.T @ err) / n_obs + self.l2_penalty * (w_opt - self._prior_w)
            w_opt = np.clip(w_opt - self.learning_rate * grad_w, -1.0, 1.0)
            b_opt -= self.learning_rate * float(np.mean(err))
        self._meta_w = w_opt
        self._meta_b = b_opt
        self._last_fit_step = t

    def step(self, bar: EquityBarSnapshot) -> dict[str, float]:
        """Advance Cross-Sectional Pooled Meta-Selector causally by 1 daily bar."""
        n = len(self.symbols)
        t = self._step
        self._step += 1

        if bar.spy_close is not None:
            spy_c = float(bar.spy_close)
        elif "SPY" in bar.close:
            spy_c = float(bar.close["SPY"])
        else:
            finite_vals = [float(v) for v in bar.close.values() if math.isfinite(float(v))]
            spy_c = float(np.mean(finite_vals)) if finite_vals else float("nan")

        prev_spy = self._spy_hist[-1] if self._spy_hist else spy_c
        spy_r = (
            (spy_c - prev_spy) / prev_spy
            if math.isfinite(prev_spy) and prev_spy > 0.0 and math.isfinite(spy_c)
            else 0.0
        )
        self._spy_hist.append(spy_c)
        if math.isfinite(spy_c) and spy_c > 0.0:
            self._spy_ema200.update(spy_c)
        self._spy_vol.update(spy_r)
        spy_rv20 = math.sqrt(max(self._spy_vol.var, 1e-12)) * math.sqrt(252.0)

        vols = np.full(n, 0.25, dtype=np.float64)
        emas = np.zeros(n, dtype=np.float64)
        feat_t = np.zeros((n, 5), dtype=np.float64)

        spy_lb_p = self._spy_hist[-1 - self.lb_short] if t >= self.lb_short else float("nan")
        spy_63 = (
            (spy_c / spy_lb_p) - 1.0
            if (
                t >= self.lb_short
                and math.isfinite(spy_c)
                and math.isfinite(spy_lb_p)
                and spy_lb_p > 0.0
            )
            else 0.0
        )

        for i, sym in enumerate(self.symbols):
            c_t = float(bar.close.get(sym, float("nan")))
            hist = self._close_hist[i]
            prev_c = hist[-1] if hist else float("nan")
            hist.append(c_t)
            valid = math.isfinite(c_t) and c_t > 0.0
            ret = (
                (c_t - prev_c) / prev_c
                if (valid and math.isfinite(prev_c) and prev_c > 0.0)
                else 0.0
            )
            if valid:
                self._ema100[i].update(c_t)
            self._vol30[i].update(ret)
            ann_v = float(
                np.clip(math.sqrt(max(self._vol30[i].var, 1e-12)) * math.sqrt(252.0), 0.12, 1.10)
            )
            vols[i] = ann_v
            emas[i] = self._ema100[i].mean or 0.0

            if valid and t >= self.lb_long:
                c_s = hist[-1 - self.lb_short]
                c_l = hist[-1 - self.lb_long]
                c_5 = hist[-6]
                if (
                    math.isfinite(c_s)
                    and c_s > 0.0
                    and math.isfinite(c_l)
                    and c_l > 0.0
                    and math.isfinite(c_5)
                    and c_5 > 0.0
                ):
                    ret63 = (c_t / c_s) - 1.0
                    ret126 = (c_t / c_l) - 1.0
                    ret5 = (c_t / c_5) - 1.0
                    sh63 = ret63 / max(ann_v * math.sqrt(self.lb_short / 252.0), 0.04)
                    sh126 = ret126 / max(ann_v * math.sqrt(self.lb_long / 252.0), 0.05)
                    dist_ema = (c_t - float(emas[i])) / max(float(emas[i]) * ann_v * 0.5, 1e-6)
                    rel_spy = (ret63 - spy_63) / max(ann_v * 0.5, 0.04)
                    feat_t[i, 0] = float(np.clip(sh63, -3.5, 3.5))
                    feat_t[i, 1] = float(np.clip(sh126, -3.5, 3.5))
                    feat_t[i, 2] = float(np.clip(dist_ema, -3.0, 3.0))
                    feat_t[i, 3] = float(np.clip(rel_spy, -3.5, 3.5))
                    feat_t[i, 4] = float(
                        np.clip(-ret5 / max(ann_v * math.sqrt(5.0 / 252.0), 0.02), -3.0, 3.0)
                    )

        self._feat_hist.append(feat_t)
        self._ema100_hist.append(emas)

        warmup = self.lb_long + 20
        if t < warmup:
            return {sym: float(self._weights[i]) for i, sym in enumerate(self.symbols)}

        if (t - self._last_fit_step) >= self.refit_every_days and t >= self.lb_long + 90:
            self._refit_purged_meta_model(t)

        if (t - warmup) % self.rebal_days != 0:
            return {sym: float(self._weights[i]) for i, sym in enumerate(self.symbols)}

        spy_e200 = self._spy_ema200.mean or spy_c
        macro_scale = 1.0
        if spy_c < spy_e200:
            macro_scale = 0.25 if spy_rv20 > 0.22 else 0.50
        elif spy_rv20 > 0.28:
            macro_scale = 0.60

        cands: list[tuple[float, int, str]] = []
        for i, sym in enumerate(self.symbols):
            c_t = self._close_hist[i][-1]
            if math.isfinite(c_t) and c_t > float(emas[i]):
                fv = feat_t[i]
                logit = float(np.clip(float(fv @ self._meta_w + self._meta_b), -10.0, 10.0))
                score_p = 1.0 / (1.0 + math.exp(-logit))
                if fv[0] > 0.15 and fv[1] > 0.15 and score_p >= 0.50:
                    cands.append((score_p, i, self.sector_map.get(sym, "OTHER")))

        cands.sort(key=lambda item: item[0], reverse=True)
        sec_counts: dict[str, int] = {}
        chosen: list[int] = []
        for _, idx_g, sec_n in cands:
            if sec_counts.get(sec_n, 0) < self.max_per_sector:
                chosen.append(idx_g)
                sec_counts[sec_n] = sec_counts.get(sec_n, 0) + 1
            if len(chosen) >= self.top_k:
                break

        w_raw = np.zeros(n, dtype=np.float64)
        if chosen:
            inv_v = np.array([1.0 / vols[idx_g] for idx_g in chosen], dtype=np.float64)
            inv_v = inv_v / (float(np.sum(inv_v)) + 1e-8)
            for k_i, idx_g in enumerate(chosen):
                w_raw[idx_g] = float(np.clip(inv_v[k_i] * macro_scale, 0.0, 0.22))

        self._weights = 0.70 * w_raw + 0.30 * self._weights
        return {sym: float(self._weights[i]) for i, sym in enumerate(self.symbols)}

    def run_backtest(
        self,
        panel: EquityPanel,
        *,
        eval_start: str | None = None,
        fill_mode: FillMode = "close_to_close",
        cost_bps: float = 5.0,
        margin_spread_ann_bps: float = 150.0,
        short_borrow_ann_bps: float = 50.0,
    ) -> SleeveBacktestResult:
        return _run_panel_backtest(
            sleeve=self,
            panel=panel,
            eval_start=eval_start,
            fill_mode=fill_mode,
            cost_bps=cost_bps,
            margin_spread_ann_bps=margin_spread_ann_bps,
            short_borrow_ann_bps=short_borrow_ann_bps,
        )


AnySleeve = DualMomentumSleeve | IBSRSI2Sleeve | CrossSectionalPooledMetaSelector


def _safe_bar_returns(prev_p: Float64Array, cur_p: Float64Array) -> Float64Array:
    valid = np.isfinite(prev_p) & np.isfinite(cur_p) & (prev_p > 0.0) & (cur_p > 0.0)
    safe_prev = np.where(valid, prev_p, 1.0)
    out: Float64Array = np.where(valid, (cur_p - prev_p) / safe_prev, 0.0)
    return out


def _run_sleeve_arrays(
    *,
    sleeve: AnySleeve,
    dates: pd.DatetimeIndex,
    closes: Mapping[str, ArrayLike],
    opens: Mapping[str, ArrayLike] | None,
    highs: Mapping[str, ArrayLike] | None,
    lows: Mapping[str, ArrayLike] | None,
    bil_returns: ArrayLike | None,
    spy_closes: ArrayLike | None,
    eval_start: str | None,
    fill_mode: FillMode,
    cost_bps: float,
    margin_spread_ann_bps: float,
    short_borrow_ann_bps: float,
) -> SleeveBacktestResult:
    """Execute identical causal ``step()`` loop with exact cash/margin/short-borrow accounting."""
    syms = sleeve.symbols
    assert_no_crypto_symbols(syms)
    if fill_mode == "next_open" and opens is None:
        raise ValueError("fill_mode='next_open' requires open price series")

    c_mat = np.column_stack([np.asarray(closes[s], dtype=np.float64).reshape(-1) for s in syms])
    n_t, n_s = c_mat.shape
    o_mat = (
        np.column_stack([np.asarray(opens[s], dtype=np.float64).reshape(-1) for s in syms])
        if opens is not None
        else c_mat
    )
    h_mat = (
        np.column_stack([np.asarray(highs[s], dtype=np.float64).reshape(-1) for s in syms])
        if highs is not None
        else c_mat
    )
    l_mat = (
        np.column_stack([np.asarray(lows[s], dtype=np.float64).reshape(-1) for s in syms])
        if lows is not None
        else c_mat
    )
    bil_arr = (
        np.zeros(n_t, dtype=np.float64)
        if bil_returns is None
        else np.asarray(bil_returns, dtype=np.float64).reshape(-1)
    )
    spy_arr = (
        np.asarray(spy_closes, dtype=np.float64).reshape(-1) if spy_closes is not None else None
    )

    sleeve.reset()
    w_mat = np.zeros((n_t, n_s), dtype=np.float64)
    net_ret = np.zeros(n_t, dtype=np.float64)
    gross_ret = np.zeros(n_t, dtype=np.float64)
    asset_ret = np.zeros(n_t, dtype=np.float64)
    cash_carry = np.zeros(n_t, dtype=np.float64)
    fee_ret = np.zeros(n_t, dtype=np.float64)
    fin_ret = np.zeros(n_t, dtype=np.float64)
    long_ret = np.zeros(n_t, dtype=np.float64)
    short_ret = np.zeros(n_t, dtype=np.float64)
    gross_exp = np.zeros(n_t, dtype=np.float64)
    net_exp = np.zeros(n_t, dtype=np.float64)
    short_exp = np.zeros(n_t, dtype=np.float64)
    turnover = np.zeros(n_t, dtype=np.float64)

    cost_rate = float(cost_bps) / 1e4
    margin_daily_spread = (float(margin_spread_ann_bps) / 1e4) / 252.0
    short_daily_borrow = (float(short_borrow_ann_bps) / 1e4) / 252.0

    zeros_s = np.zeros(n_s, dtype=np.float64)
    for t in range(n_t):
        bil_t = float(bil_arr[t])
        # Compute bar t return strictly from weights already decided before execution
        if fill_mode == "close_to_close":
            w_hold = w_mat[t - 1] if t >= 1 else zeros_s
            r_bar = _safe_bar_returns(c_mat[t - 1], c_mat[t]) if t >= 1 else zeros_s
        else:
            # next_open: signal w[t-1] (decided at close t-1) executes at open t,
            # so return from open t-1 to open t is earned by w[t-2].
            w_hold = w_mat[t - 2] if t >= 2 else zeros_s
            r_bar = _safe_bar_returns(o_mat[t - 1], o_mat[t]) if t >= 1 else zeros_s

        g_h = float(np.sum(np.abs(w_hold)))
        n_h = float(np.sum(w_hold))
        s_h = float(np.sum(np.abs(np.minimum(w_hold, 0.0))))
        l_r = float(np.dot(np.maximum(w_hold, 0.0), r_bar))
        s_r = float(np.dot(np.minimum(w_hold, 0.0), r_bar))
        a_r = l_r + s_r

        idle_cash_w = max(0.0, 1.0 - g_h)
        borrowed_w = max(0.0, g_h - 1.0)
        c_carry = idle_cash_w * bil_t
        margin_cost = borrowed_w * (max(bil_t, 0.0) + margin_daily_spread)
        borrow_cost = s_h * short_daily_borrow
        f_cost = margin_cost + borrow_cost

        # Advance state machine causally using bar t OHLC (available at close t)
        snap = EquityBarSnapshot(
            close={s: float(c_mat[t, i]) for i, s in enumerate(syms)},
            high={s: float(h_mat[t, i]) for i, s in enumerate(syms)},
            low={s: float(l_mat[t, i]) for i, s in enumerate(syms)},
            bil_return=bil_t,
            spy_close=float(spy_arr[t]) if spy_arr is not None else None,
        )
        w_dict = sleeve.step(snap)
        w_now = np.array([w_dict[s] for s in syms], dtype=np.float64)
        w_mat[t] = w_now

        if fill_mode == "close_to_close":
            w_prev = w_mat[t - 1] if t >= 1 else zeros_s
            dw = float(np.sum(np.abs(w_now - w_prev)))
        else:
            # At open t, rebalance from w[t-2] into w[t-1] (already known at close t-1)
            w_target_open = w_mat[t - 1] if t >= 1 else zeros_s
            w_prev_open = w_mat[t - 2] if t >= 2 else zeros_s
            dw = float(np.sum(np.abs(w_target_open - w_prev_open)))

        t_fee = dw * cost_rate
        g_r = a_r + c_carry
        asset_ret[t] = a_r
        cash_carry[t] = c_carry
        gross_ret[t] = g_r
        fee_ret[t] = t_fee
        fin_ret[t] = f_cost
        net_ret[t] = g_r - t_fee - f_cost
        long_ret[t] = l_r + c_carry
        short_ret[t] = s_r
        gross_exp[t] = g_h
        net_exp[t] = n_h
        short_exp[t] = s_h
        turnover[t] = dw

    if eval_start is not None:
        mask = np.asarray(dates >= pd.Timestamp(eval_start), dtype=bool)
    else:
        mask = np.ones(n_t, dtype=bool)

    return SleeveBacktestResult(
        name=sleeve.sleeve_id,
        dates=dates[mask],
        symbols=syms,
        weights=w_mat[mask],
        net_returns=net_ret[mask],
        gross_returns=gross_ret[mask],
        asset_returns=asset_ret[mask],
        cash_carry_returns=cash_carry[mask],
        trading_fee_returns=fee_ret[mask],
        financing_returns=fin_ret[mask],
        long_returns=long_ret[mask],
        short_returns=short_ret[mask],
        gross_exposure=gross_exp[mask],
        net_exposure=net_exp[mask],
        short_exposure=short_exp[mask],
        turnover=turnover[mask],
        bil_returns=bil_arr[mask],
        fill_mode=fill_mode,
        metadata={
            "n_symbols": len(syms),
            "cost_bps_one_way": float(cost_bps),
            "margin_spread_ann_bps": float(margin_spread_ann_bps),
            "short_borrow_ann_bps": float(short_borrow_ann_bps),
            "fill_mode": fill_mode,
        },
    )


def _run_panel_backtest(
    *,
    sleeve: AnySleeve,
    panel: EquityPanel,
    eval_start: str | None,
    fill_mode: FillMode,
    cost_bps: float,
    margin_spread_ann_bps: float,
    short_borrow_ann_bps: float,
) -> SleeveBacktestResult:
    spy_closes = panel.close.get("SPY")
    return _run_sleeve_arrays(
        sleeve=sleeve,
        dates=panel.dates,
        closes=panel.close,
        opens=panel.open,
        highs=panel.high,
        lows=panel.low,
        bil_returns=panel.bil_returns(fill_mode=fill_mode),
        spy_closes=spy_closes,
        eval_start=eval_start,
        fill_mode=fill_mode,
        cost_bps=cost_bps,
        margin_spread_ann_bps=margin_spread_ann_bps,
        short_borrow_ann_bps=short_borrow_ann_bps,
    )
