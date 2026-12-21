# us-equities-multistrat

[![CI](https://github.com/JASN29/us-equities-multistrat/actions/workflows/ci.yml/badge.svg)](https://github.com/JASN29/us-equities-multistrat/actions/workflows/ci.yml)
[![Interactive Tearsheet](https://img.shields.io/badge/GitHub%20Pages-Interactive%20Tearsheet-0f766e)](https://jasn29.github.io/us-equities-multistrat/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-3776ab.svg)](pyproject.toml)

A strictly causal, bar-by-bar multi-strategy US equities & ETF portfolio engine evaluated honestly against **excess returns over `BIL` T-bills**, exact **Bailey–López de Prado Deflated Sharpe Ratio (DSR)** with zero arbitrary discount ($K = 30$), explicit **margin financing (`BIL + 150 bps`)** and **short-borrow carry (`50 bps`)**, and a **six-scenario stress-test battery** including T+1 Open-to-Open execution, 2× cost shock, Pure-ETF zero-stock-selection mode, Ex-Mega-Winners sensitivity, and Purged CPCV / PBO.

> **Interactive Tearsheet (GitHub Pages):** **[https://jasn29.github.io/us-equities-multistrat/](https://jasn29.github.io/us-equities-multistrat/)**

---

## Executive Summary & Key Findings

1. **Equal-Weight 3-Pod outperforms on net risk-adjusted basis:** Over `2016-01-04` to `2026-12-01` (2,744 trading days, net of commissions, slippage, unified-account margin interest, and short borrow), the static `1/3` Equal-Weight blend delivers **+10.42% CAGR**, **+0.825 Excess Sharpe over `BIL`** (`+1.036` Total Sharpe), **-12.99% Max Drawdown** (vs `-33.72%` for `SPY`), **0.361 SPY Beta**, **+3.65%/yr Jensen's Alpha**, and **73.6% exact DSR ($K=30$)** (`99.6%` PSR vs zero).
2. **Transparent risk-parity & turnover finding:** Applying inverse-volatility risk parity + Moreira–Muir 11.5% volatility targeting (`max_leverage = 1.30x`) + Per-Pod CUSUM reduces Max Drawdown to **-11.74%** (`-9.18%` unlevered `1.0x Cash`), **but** lowers Excess Sharpe to **+0.593** (`+0.635` unlevered). Why? Two measurable economic reasons:
   - `IBSRSI2Sleeve` sits in cash ~62% of the time, giving it the lowest realized volatility (`9.08%`) despite carrying **82.2× annual turnover** (`328.7 bps/yr` fee drag). Inverse-vol weighting allocates **42.4%** to it vs **26.7%** to the low-turnover `CS Pooled Meta` sleeve (`60.0 bps/yr` fee drag), pushing combiner + sleeve trading fees to **248.6 bps/yr** (vs `159.8 bps/yr` for Equal-Weight).
   - Under unified self-financing cash/margin accounting (`mean gross = 0.769x`, exceeding `1.0x` on ~21% of days), explicit margin + short-borrow financing drag is **22.1 bps/yr** (not zero, because `avg_vol_scale = 1.21x` leverages high-gross periods). Removing leverage (`1.0x Cash`) lifts Excess Sharpe from `+0.593` to `+0.635`, cuts drawdown to `-9.18%`, and reduces total drag from `271 bps/yr` to `199 bps/yr`.
3. **Survivorship-bias & overfitting honesty:**
   - **Pure-ETF Only** (dropping all 30 single stocks): Excess Sharpe is **+0.552** (`Equal-Weight`) / **+0.395** (`CUSUM+VT`), proving a material portion of headline return originates from single-stock selection.
   - **Ex-Mega-Winners** (dropping `NVDA`, `AVGO`, `LLY`, `META`): Standalone `CS Pooled Meta` drops from `+17.36%` CAGR (`+0.976` Excess SR) to `+13.73%` CAGR (`+0.815` Excess SR); the 3-Pod Equal-Weight blend remains `+9.24%` CAGR (`+0.733` Excess SR).
   - **Flat Parameter Plateau & High Local PBO:** Across all 25 `(top_k × lb_scale)` configurations, Excess Sharpe lies in a tight band **`[+0.581, +0.755]`** (median `+0.659`). Because neighboring cells differ mostly by sampling noise, Purged CPCV (`15` splits, `15d` purge / `5d` embargo) yields **PBO = 66.7%**, mean OOS Sharpe **`+0.640`** (range `[+0.080, +1.204]`) — illustrating why parameter tuning inside a flat plateau fails to beat simple defaults out of sample.

---

## Strategy Sleeves & Economic Thesis

| Sleeve | Universe | Economic Thesis | Rebalance & Turnover |
| --- | --- | --- | --- |
| **`DualMomentumSleeve`** | 15 macro & sector ETFs (`SPY`, `QQQ`, `IWM`, 7 sectors, `GLD`, `SLV`, `DBC`, `UUP`, `TLT`) | **Cross-asset trend persistence & cash timing:** Ranks risk-adjusted 1m/3m/6m excess returns over `BIL` T-bills; holds up to Top-5 positive trends with trailing 25d realized-vol scaling and initiates a defensive `TLT` short only in confirmed rising-rate breakdowns. | Every 5 trading days; `22.7×/yr` |
| **`IBSRSI2Sleeve`** | 12 liquid ETFs (`SPY`, `QQQ`, `IWM`, `DIA`, 6 sectors, `GLD`, `TLT`) | **Short-horizon liquidity provision:** Captures mean reversion after multi-day selling climaxes inside intact long-term trends (`IBS <= 0.18`, Connors `RSI(2) <= 22`, `Close < MA(5)`), exiting on intraday rebound or max holding window. Asymmetric short entry only in confirmed bear trends. | Daily state machine; `82.2×/yr` |
| **`CrossSectionalPooledMetaSelector`** | 30 large-cap US equities across 6 sectors (5/sector; crypto strictly excluded) | **Pooled relative-strength meta-labeling:** Extracts 5 standardized causal features (63d/126d Sharpe momentum, distance to 100d EMA, SPY-residual strength, 5d reversal) and refits a quarterly L2-regularized pooled logistic model strictly on purged past history (`15d` purge gap for `10d` forward labels). Holds Top-K (`max 2/sector`), scaling down in `SPY < EMA(200)` / high-vol regimes. | Every 10 trading days; `12.0×/yr` |

*All cryptocurrency tickers (`BTC-USD`, `BTC_USD`, `ETH-USD`, etc.) are strictly excluded from data and rejected at load time via `assert_no_crypto_symbols()`.*

---

## System Architecture

```mermaid
flowchart LR
    D[(Frozen Parquet Panel\n47 US Equities & ETFs\n2015–2026)] --> G[data_loader.py\nOHLCV Integrity &\nCrypto Purge Guard]
    G --> S1[DualMomentumSleeve\n15 Macro/Sector ETFs]
    G --> S2[IBSRSI2Sleeve\n12 Liquid ETFs]
    G --> S3[CrossSectionalPooled\nMetaSelector 30 Stocks]
    S1 --> C1[Per-Pod Causal\nCUSUM Breaker\n+ BIL Cash Sweep]
    S2 --> C2[Per-Pod Causal\nCUSUM Breaker\n+ BIL Cash Sweep]
    S3 --> C3[Per-Pod Causal\nCUSUM Breaker\n+ BIL Cash Sweep]
    C1 & C2 & C3 --> P[Moreira–Muir Vol-Target\n& Inverse-Vol Combiner\nBIL Carry / Margin / Borrow]
    S1 & S2 & S3 --> EW[Static 1/3\nEqual-Weight Blend]
    P & EW --> E[evaluation.py\nExcess SR vs BIL\nExact DSR & Purged CPCV]
    E --> T[summary_metrics.json\n5 High-DPI PNGs\ndocs/index.html]
```

---

## Mathematical Specification

### 1. Excess-Return Sharpe Ratio (over `BIL`)

Let $r_t$ be the daily net portfolio return (after trading fees, margin interest, and short-borrow carry) and $r_t^{\text{BIL}}$ the daily return of the 1–3 month T-bill ETF (`BIL`). Defining excess return $e_t = r_t - r_t^{\text{BIL}}$:

$$\widehat{\text{SR}}_{\text{excess}} = \frac{\bar{e}}{s_e} \sqrt{252}, \qquad \bar{e} = \frac{1}{T}\sum_{t=1}^{T} e_t, \qquad s_e = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T}(e_t - \bar{e})^2}$$

### 2. Exact Bailey–López de Prado Deflated Sharpe Ratio (DSR)

With zero arbitrary discounting, honest trial count $K = 30$, Euler–Mascheroni constant $\gamma \approx 0.5772$, daily excess Sharpe $\widehat{\text{SR}}_d = \bar{e}/s_e$, sample skewness $\hat{\gamma}_3$, and Pearson kurtosis $\hat{\gamma}_4$ (normal $= 3$):

$$\text{SR}_0 = \sqrt{V[\{\widehat{\text{SR}}_k\}]} \left[ (1 - \gamma)\,\Phi^{-1}\!\left(1 - \frac{1}{K}\right) + \gamma\,\Phi^{-1}\!\left(1 - \frac{1}{Ke}\right) \right]$$

$$\text{DSR} = \Phi\!\left( \frac{(\widehat{\text{SR}}_d - \text{SR}_0)\sqrt{T - 1}}{\sqrt{1 - \hat{\gamma}_3\,\widehat{\text{SR}}_d + \frac{\hat{\gamma}_4 - 1}{4}\,\widehat{\text{SR}}_d^2}} \right)$$

Under the theoretical i.i.d. null benchmark, $V[\{\widehat{\text{SR}}_k\}] = 1 / (T - 1)$.

### 3. Causal Moreira–Muir Volatility Targeting

Using strictly trailing online EWMA variances updated **after** bar $t$ realizes ($\sigma_{\text{fast}}$: span 10, $\sigma_{\text{slow}}$: span 40):

$$\sigma_{\text{eff}, t} = \text{clip}\!\left(\max\!\left(\sigma_{\text{fast}, t-1},\; 0.85\,\sigma_{\text{slow}, t-1}\right),\; 0.04,\; 0.65\right)$$

$$s_t^{\text{raw}} = \text{clip}\!\left(\frac{\sigma_{\text{target}}}{\sigma_{\text{eff}, t}},\; s_{\min},\; L_{\max}\right), \qquad s_t = \alpha_t s_t^{\text{raw}} + (1 - \alpha_t) s_{t-1}$$

with asymmetric responsiveness $\alpha_t = 0.75$ when de-risking ($s_t^{\text{raw}} < s_{t-1}$) and $\alpha_t = 0.30$ when recovering.

### 4. Causal Per-Pod Tabular CUSUM Drawdown Breaker

Risk scale $\lambda_t \in \{\lambda_{\text{alarm}}, 0.50, 1.00\}$ is decided **before** observing bar $t$ return, and the standardized excess-return statistic updates **after** bar $t$ using strictly lagged trailing 40-day volatility $s_{t-1}^{(40)}$:

$$z_t = \frac{r_t - r_t^{\text{BIL}}}{\max\!\left(s_{t-1}^{(40)},\; 10^{-4}\right)}, \qquad C_t = \max\!\left(0,\; C_{t-1} - z_t - k\right)$$

with $k = 0.25$, warning threshold $h_{\text{warn}} = 3.2$, alarm threshold $h_{\text{alarm}} = 4.8$, alarm scale $\lambda_{\text{alarm}} = 0.25$, and shadow recovery after 12 consecutive bars with positive cumulative excess return. Uninvested capital $(1 - \lambda_t)$ sweeps directly into `BIL`.

---

## Execution, Cost & Financing Model

| Parameter | Base Setting | 2× Shock Scenario | Implementation Detail |
| --- | --- | --- | --- |
| ETF one-way cost | `4.0 bps` | `8.0 bps` | Commission + spread/slippage on `turnover` |
| Single-stock one-way cost | `5.0 bps` | `10.0 bps` | Commission + spread/slippage on `turnover` |
| Combiner rebalance cost | `5.0 bps` | `10.0 bps` | Charged on every pod-weight & vol-scale change |
| Uninvested cash carry | `BIL` daily | `BIL` daily | Earned on `max(0, 1.0 - gross_exposure)` |
| Margin financing cost | `BIL + 150 bps/yr` | `BIL + 150 bps/yr` | Charged daily on `max(0, gross_exposure - 1.0)` |
| Short-borrow carry | `50 bps/yr` | `50 bps/yr` | Charged daily on short notional `sum(abs(min(w, 0)))` |
| Default fill timing | Close-to-Close | Close-to-Close | Stress Scenario 2 shifts fills to **T+1 Open-to-Open** |

Exact daily accounting identity verified by unit tests:

$$r_t^{\text{net}} = r_t^{\text{asset}} + r_t^{\text{cash\_carry}} - c_t^{\text{trading\_fee}} - c_t^{\text{financing}}$$

---

## Headline Performance (2016-01-04 to 2026-12-01, Net of All Costs)

All values below are copied verbatim from [`reports/summary_metrics.json`](reports/summary_metrics.json).

| Strategy / Sleeve / Benchmark | CAGR | Ann Vol | Excess SR (vs `BIL`) | Total SR | Sortino | Max DD | Underwater | DSR ($K=30$) | SPY Beta | Total Drag |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SPY` Buy & Hold | +14.36% | 17.81% | **+0.723** | +0.843 | +1.015 | 33.72% | 488d | 99.09%* | +1.000 | 0 bps |
| `BIL` Cash (Risk-Free) | +2.15% | 0.28% | **+0.000** | +7.725 | +0.000 | 0.31% | 595d | 0.00% | +0.000 | 0 bps |
| `DualMomentumSleeve` (15 ETFs) | +7.22% | 11.90% | **+0.467** | +0.646 | +0.613 | 19.68% | 762d | 30.10% | +0.329 | 163 bps |
| `IBSRSI2Sleeve` (12 ETFs) | +5.81% | 9.08% | **+0.433** | +0.668 | +0.624 | 15.76% | 743d | 26.13% | +0.189 | 345 bps |
| `CS Pooled Meta` (30 Stocks)† | +17.36% | 15.44% | **+0.976** | +1.114 | +1.369 | 18.43% | 286d | 87.05% | +0.564 | 60 bps |
| **Equal-Weight Blend (3-Pod)** | **+10.42%** | **10.06%** | **+0.825** | **+1.036** | **+1.125** | **12.99%** | **472d** | **73.61%** | **+0.361** | **169 bps** |
| Vol-Targeted Blend (1.3× max) | +7.96% | 10.03% | **+0.602** | +0.814 | +0.811 | 15.44% | 511d | 46.60% | +0.326 | 270 bps |
| CUSUM + Vol-Targeted (1.3× max) | +7.33% | 9.04% | **+0.593** | +0.828 | +0.797 | 11.74% | 492d | 45.37% | +0.270 | 271 bps |
| CUSUM + Vol-Targeted (1.0× Cash) | +6.69% | 7.27% | **+0.635** | +0.928 | +0.856 | 9.18% | 485d | 50.91% | +0.219 | 199 bps |

*\*Benchmark DSR uses $K=1$, reducing identically to $\text{PSR}(0)$. †Includes 30-stock survivorship bias; see Stress Scenarios 4 & 5.*

### Chronological Regime Breakdown (Honest Sub-Period Audit)

| Strategy | 2016–2021 (Low-Rate / COVID) | 2022–2023 (Rate-Hike Bear / Recovery) | 2024–2026 (`Recent Regime Holdout`) |
| --- | --- | --- | --- |
| `SPY` Buy & Hold | +17.28% CAGR, ExSR +0.931, DD 33.72% | +1.62% CAGR, ExSR +0.019, DD 24.50% | +17.71% CAGR, ExSR +0.834, DD 18.76% |
| Equal-Weight (3-Pod) | +11.56% CAGR, ExSR +1.015, DD 12.99% | +5.46% CAGR, ExSR +0.299, DD 7.69% | +11.56% CAGR, ExSR +0.728, DD 11.88% |
| CUSUM + Vol-Targeted (1.3×) | +7.46% CAGR, ExSR +0.750, DD 11.74% | +1.97% CAGR, ExSR -0.090, DD 9.14% | +10.86% CAGR, ExSR +0.719, DD 6.99% |
| Pure-ETF (CUSUM + VT) | +3.62% CAGR, ExSR +0.368, DD 15.24% | +4.97% CAGR, ExSR +0.239, DD 9.27% | +8.87% CAGR, ExSR +0.565, DD 8.38% |

---

## Six-Scenario Stress-Test Battery

| Scenario | Variant | CAGR | Excess SR | Total SR | Max DD | DSR ($K=30$) | Total Drag |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Base (Close-to-Close, 1× cost)** | Equal-Weight | +10.42% | **+0.825** | +1.036 | 12.99% | 73.61% | 169 bps |
| **1. Base (Close-to-Close, 1× cost)** | CUSUM + VT | +7.33% | **+0.593** | +0.828 | 11.74% | 45.37% | 271 bps |
| **2. T+1 Open-to-Open Execution** | `IBSRSI2Sleeve` | +5.83% | **+0.418** | +0.640 | 20.09% | 24.43% | 344 bps |
| **2. T+1 Open-to-Open Execution** | Equal-Weight | +11.15% | **+0.861** | +1.065 | 14.28% | 77.31% | 169 bps |
| **2. T+1 Open-to-Open Execution** | CUSUM + VT | +8.04% | **+0.664** | +0.899 | 12.19% | 54.56% | 269 bps |
| **3. 2× Cost & Slippage Shock** | Equal-Weight | +8.67% | **+0.666** | +0.877 | 14.34% | 54.78% | 329 bps |
| **3. 2× Cost & Slippage Shock** | CUSUM + VT | +4.70% | **+0.319** | +0.554 | 14.37% | 15.59% | 518 bps |
| **4. Pure-ETF Only (No Single Stocks)** | Equal-Weight | +6.85% | **+0.552** | +0.791 | 16.93% | 40.21% | 225 bps |
| **4. Pure-ETF Only (No Single Stocks)** | CUSUM + VT | +5.24% | **+0.395** | +0.646 | 15.24% | 22.29% | 329 bps |
| **5. Ex-Mega-Winners (`-NVDA/AVGO/LLY/META`)** | `CS Pooled Meta` | +13.73% | **+0.815** | +0.963 | 17.89% | 72.80% | 57 bps |
| **5. Ex-Mega-Winners (`-NVDA/AVGO/LLY/META`)** | Equal-Weight | +9.24% | **+0.733** | +0.950 | 13.72% | 63.20% | 168 bps |
| **5. Ex-Mega-Winners (`-NVDA/AVGO/LLY/META`)** | CUSUM + VT | +6.99% | **+0.565** | +0.804 | 11.64% | 41.83% | 269 bps |
| **6. Parameter Plateau (25 configs)** | `top_k ∈ [4..10] × lb ∈ [0.75..1.30]` | +7.18% to +8.76% | **[+0.581, +0.755]** | — | 10.22%–13.52% | — | — |

**Purged CPCV & Local PBO (15 splits, 6 groups, 2 test blocks, 15d purge / 5d embargo):** `PBO = 66.67%` | `IS Sharpe Mean = +0.784` | `OOS Sharpe Mean = +0.640` | `OOS Sharpe Median = +0.674` | `OOS Sharpe Range = [+0.080, +1.204]`.

---

## Visual Diagnostics

### Cumulative Growth & Underwater Drawdown (Log Scale)
![Equity Curve and Drawdown](reports/figures/equity_and_drawdown.png)

### Six-Scenario Stress Comparison
![Stress Test Comparison](reports/figures/stress_test_comparison.png)

### Monthly Net Returns Heatmap (CUSUM + Vol-Targeted 3-Pod)
![Monthly Returns Heatmap](reports/figures/monthly_returns_heatmap.png)

### Rolling 12-Month Excess-Return Sharpe Ratio (over `BIL`)
![Rolling Excess Sharpe](reports/figures/rolling_excess_sharpe.png)

### Parameter Plateau Heatmap & Purged CPCV PBO
![Parameter Plateau Heatmap](reports/figures/parameter_plateau.png)

---

## Limitations & Survivorship-Bias Disclosure

1. **Retrospective 30-Stock Universe (Survivorship Bias):** `CrossSectionalPooledMetaSelector` trades 30 contemporary liquid large-cap US stocks selected retroactively. Delisted, acquired, bankrupt, or downgraded firms from 2015–2026 are absent. Readers should treat the **Pure-ETF Only** and **Ex-Mega-Winners** rows as realistic sensitivity bounds rather than assuming single-stock alpha persists unadjusted.
2. **Not a Sealed Out-of-Sample Test:** The `2024–2026` window is explicitly labeled as a **Recent Regime Holdout**. All architectural choices, features, and risk modules were studied with awareness of historical US market regimes through 2026.
3. **Yahoo Finance Data Caveats:** Daily bars use retrospective dividend/split adjustments (`auto_adjust=True`). Indicative consolidated opens/closes differ slightly from official auction prints (MOO/MOC), and `BIL` dividend adjustments introduce minor daily mark noise.
4. **Statistical Significance After Multiple Testing:** With zero arbitrary discount and $K=30$, none of the blended portfolios clear a 95% DSR threshold (`Equal-Weight`: **73.6%**, `CUSUM+VT`: **45.4%**). That is a sober, realistic result over a 10.9-year daily sample.
5. **High CPCV PBO on Flat Plateau:** The `66.7%` local PBO reflects noise-chasing across 25 nearly indistinguishable cells (`[+0.581, +0.755]` Excess Sharpe). It should be interpreted as strong evidence **against** optimizing `top_k` or lookback multipliers aggressively.

See [`data/PROVENANCE.md`](data/PROVENANCE.md) for the complete 47-ticker list, overlaps, and data validation rules.

---

## 2-Minute Quickstart

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.12 or 3.13:

```bash
git clone https://github.com/JASN29/us-equities-multistrat.git
cd us-equities-multistrat

# Install runtime + dev dependencies
uv sync --all-groups

# Lint, type-check, and run causality/unit tests
uv run ruff check src tests scripts
uv run mypy src
uv run pytest -v

# Fast smoke verification (same check run in GitHub Actions CI)
uv run python scripts/run_backtest.py --ci-check

# Full run (regenerates reports/summary_metrics.json, 5 PNGs, and docs/index.html)
uv run python scripts/run_backtest.py
```

---

## License

MIT License — Copyright (c) 2026 Juan Sanchez. This repository is a reproducible quantitative research artifact and does **not** constitute investment advice.
