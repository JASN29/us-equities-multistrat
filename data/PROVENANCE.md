# Dataset Provenance — `us_equities_etfs_2015_2026.parquet`

## Summary

- **File:** `data/us_equities_etfs_2015_2026.parquet` (Apache Parquet, ZSTD compressed)
- **Schema:** `date (Date)`, `symbol (String)`, `open (Float64)`, `high (Float64)`, `low (Float64)`, `close (Float64)`, `volume (Float64)`
- **Unique Instruments:** **47** US-listed equities & ETFs
- **Excluded Instruments:** All cryptocurrency tickers (e.g., `BTC-USD` / `BTC_USD`, `ETH-USD`) are strictly excluded and rejected at load time via `assert_no_crypto_symbols()`.
- **Source:** Daily dividend/split-adjusted OHLCV bars originally pulled from Yahoo Finance (`auto_adjust=True`).
- **Date Range & Row Count:** `2015-01-02` through `2026-12-01` (**140,812 rows** across 47 symbols; 2,996 trading days per symbol).

## Universe Breakdown (47 Unique Symbols)

### 1. Macro / Sector ETFs — `DualMomentumSleeve` (15 symbols)

| Group | Tickers |
| --- | --- |
| Equity Indices (3) | `SPY`, `QQQ`, `IWM` |
| US Sector ETFs (7) | `XLK`, `XLE`, `XLF`, `XLV`, `XLI`, `XLU`, `XLP` |
| Real Assets / FX / Bonds (5) | `GLD`, `SLV`, `DBC`, `UUP`, `TLT` |

### 2. Liquid ETFs — `IBSRSI2Sleeve` (12 symbols; 11 overlap with Macro 15)

| Group | Tickers |
| --- | --- |
| Overlapping with Macro 15 (11) | `SPY`, `QQQ`, `IWM`, `XLK`, `XLF`, `XLE`, `XLV`, `XLI`, `XLP`, `GLD`, `TLT` |
| Added only in IBS 12 (1) | `DIA` |

### 3. Cash / Risk-Free & Benchmark ETFs

| Role | Ticker | Notes |
| --- | --- | --- |
| Cash / Risk-Free Rate | `BIL` | SPDR Bloomberg 1–3 Month T-Bill ETF (excess-return hurdle & idle cash sweep) |
| Equity Benchmark | `SPY` | SPDR S&P 500 ETF Trust (overlaps Macro 15 & IBS 12) |

*Unique ETF subtotal: `15 + 1 (DIA) + 1 (BIL) = 17`.*

### 4. Large-Cap US Equities — `CrossSectionalPooledMetaSelector` (30 symbols)

| Sector | Tickers (5 per sector) |
| --- | --- |
| `SEMIS` | `NVDA`, `AMD`, `AVGO`, `TSM`, `QCOM` |
| `MEGA_TECH` | `MSFT`, `META`, `GOOGL`, `AMZN`, `AAPL` |
| `FINANCIALS` | `JPM`, `BAC`, `GS`, `MS`, `V` |
| `ENERGY` | `XOM`, `CVX`, `COP`, `SLB`, `EOG` |
| `HEALTHCARE` | `LLY`, `JNJ`, `UNH`, `ABBV`, `MRK` |
| `CONSUMER_IND` | `COST`, `WMT`, `HD`, `CAT`, `GE` |

*Total unique instruments: `17 ETFs + 30 stocks = 47`.*

## Data Integrity & Preprocessing Rules

1. **Zero Backfilling:** Pre-inception missing values (if any) remain `NaN`; `.bfill()` and `.interpolate()` are strictly prohibited.
2. **Causal Alignment:** All series are aligned onto the `SPY` NYSE/NASDAQ trading calendar; post-inception single-day gaps (if any) are forward-filled strictly from the last observed close.
3. **Validation Checks:** `validate_ohlcv_frame()` enforces unique `(date, symbol)` keys, strictly positive finite OHLC prices, `high >= low`, non-negative volume, and zero crypto tickers.

## Caveats & Limitations

1. **Yahoo Finance Adjusted-Close Caveats:** Historical OHLCV prices reflect retrospective total-return adjustments (`auto_adjust=True`). Retroactive dividend/split adjustments can introduce minor rounding differences relative to historical point-in-time unadjusted quotes (especially on high-dividend ETFs like `BIL`, `TLT`, `XLE`, and `XLU`). Additionally, Yahoo Finance daily bars are indicative consolidated prints rather than official exchange auction prints (MOO/MOC).
2. **Survivorship & Selection Bias Disclosure:** The 30-stock `CrossSectionalPooledMetaSelector` universe comprises contemporary liquid US large-cap winners selected retroactively as of 2025–2026. Delisted, bankrupt, acquired, or downgraded firms from 2015–2026 are absent. Consequently, **single-stock returns overstate true point-in-time investable alpha**. To quantify this bias explicitly:
   - **Stress Scenario 4 (`Pure-ETF Only`)** removes all 30 single stocks and trades exclusively liquid macro/sector ETFs (`DualMomentumSleeve` + `IBSRSI2Sleeve`).
   - **Stress Scenario 5 (`Ex-Mega-Winners`)** drops `NVDA`, `AVGO`, `LLY`, and `META` from the 30-stock sleeve and reports standalone and blended impact.
3. **No Sealed Out-of-Sample Claim:** The `2024–2026` evaluation window is labeled honestly as the **Recent Regime Holdout** because architectural research and diagnostics span the 2015–2026 history.
