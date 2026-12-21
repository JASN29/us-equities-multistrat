"""Data loading, universe definitions, OHLCV integrity checks, and crypto exclusion guards."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import polars as pl
import yaml
from numpy.typing import NDArray

Float64Array = NDArray[np.float64]
FillMode = Literal["close_to_close", "next_open"]

CASH_TICKER = "BIL"
BENCHMARK_TICKER = "SPY"

# 15-instrument Macro/Sector ETF universe (no crypto assets).
MACRO_EQUITIES_15: tuple[str, ...] = (
    "QQQ",
    "SPY",
    "IWM",
    "XLK",
    "XLE",
    "XLF",
    "XLV",
    "XLI",
    "XLU",
    "XLP",
    "GLD",
    "SLV",
    "DBC",
    "UUP",
    "TLT",
)

# 12-instrument liquid ETF universe for short-horizon mean reversion.
IBS_EQUITIES_12: tuple[str, ...] = (
    "SPY",
    "QQQ",
    "IWM",
    "DIA",
    "XLK",
    "XLF",
    "XLE",
    "XLV",
    "XLI",
    "XLP",
    "GLD",
    "TLT",
)

# 30 large-cap US equities grouped evenly into 6 economic sectors.
STOCKS_BY_SECTOR_30: dict[str, tuple[str, ...]] = {
    "SEMIS": ("NVDA", "AMD", "AVGO", "TSM", "QCOM"),
    "MEGA_TECH": ("MSFT", "META", "GOOGL", "AMZN", "AAPL"),
    "FINANCIALS": ("JPM", "BAC", "GS", "MS", "V"),
    "ENERGY": ("XOM", "CVX", "COP", "SLB", "EOG"),
    "HEALTHCARE": ("LLY", "JNJ", "UNH", "ABBV", "MRK"),
    "CONSUMER_IND": ("COST", "WMT", "HD", "CAT", "GE"),
}

STOCKS_30: tuple[str, ...] = tuple(
    symbol for sector_symbols in STOCKS_BY_SECTOR_30.values() for symbol in sector_symbols
)

DEFAULT_SECTOR_MAP: dict[str, str] = {
    symbol: sector
    for sector, sector_symbols in STOCKS_BY_SECTOR_30.items()
    for symbol in sector_symbols
}

ALL_UNIVERSE_47: tuple[str, ...] = tuple(
    sorted(set((BENCHMARK_TICKER, CASH_TICKER, *MACRO_EQUITIES_15, *IBS_EQUITIES_12, *STOCKS_30)))
)

BANNED_CRYPTO_PREFIXES: tuple[str, ...] = ("BTC", "ETH", "SOL", "DOGE", "XRP")
_CRYPTO_SUFFIXES: tuple[str, ...] = ("-USD", "_USD", "-USDT", "_USDT", "-USDC", "_USDC", "-PERP")


def assert_no_crypto_symbols(symbols: Sequence[str]) -> None:
    """Raise ``ValueError`` if any cryptocurrency ticker appears in ``symbols``."""
    offending: list[str] = []
    for raw in symbols:
        sym = raw.strip().upper()
        if any(suffix in sym for suffix in _CRYPTO_SUFFIXES) or any(
            sym == prefix
            or sym == f"{prefix}USD"
            or sym == f"{prefix}USDT"
            or sym == f"{prefix}USDC"
            or sym.startswith(f"{prefix}-")
            or sym.startswith(f"{prefix}_")
            or sym.startswith(f"{prefix}/")
            for prefix in BANNED_CRYPTO_PREFIXES
        ):
            offending.append(raw)
    if offending:
        raise ValueError(
            f"Cryptocurrency symbols are strictly prohibited in this universe: {offending}"
        )


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML strategy configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {path}")
    return data


def _compute_simple_returns(prices: Float64Array) -> Float64Array:
    """Compute bar-to-bar simple returns with safe handling for NaN/non-positive entries."""
    n = prices.size
    out = np.zeros(n, dtype=np.float64)
    if n < 2:
        return out
    prev = prices[:-1]
    curr = prices[1:]
    valid = np.isfinite(prev) & np.isfinite(curr) & (prev > 0.0) & (curr > 0.0)
    out[1:] = np.where(valid, (curr - prev) / np.where(valid, prev, 1.0), 0.0)
    return out


@dataclass(frozen=True)
class EquityPanel:
    """Aligned daily OHLCV panel for US equities & ETFs (no backfill before inception)."""

    dates: pd.DatetimeIndex
    tickers: tuple[str, ...]
    open: dict[str, Float64Array]
    high: dict[str, Float64Array]
    low: dict[str, Float64Array]
    close: dict[str, Float64Array]
    volume: dict[str, Float64Array]

    def __post_init__(self) -> None:
        assert_no_crypto_symbols(self.tickers)

    @property
    def n_bars(self) -> int:
        return len(self.dates)

    def bil_returns(self, fill_mode: FillMode = "close_to_close") -> Float64Array:
        """Daily BIL risk-free cash returns aligned with the panel."""
        if CASH_TICKER not in self.close:
            return np.zeros(self.n_bars, dtype=np.float64)
        prices = self.open[CASH_TICKER] if fill_mode == "next_open" else self.close[CASH_TICKER]
        return _compute_simple_returns(prices)

    def spy_returns(self, fill_mode: FillMode = "close_to_close") -> Float64Array:
        """Daily SPY benchmark returns aligned with the panel."""
        if BENCHMARK_TICKER not in self.close:
            return np.zeros(self.n_bars, dtype=np.float64)
        prices = (
            self.open[BENCHMARK_TICKER]
            if fill_mode == "next_open"
            else self.close[BENCHMARK_TICKER]
        )
        return _compute_simple_returns(prices)

    def eval_mask(self, eval_start: str) -> NDArray[np.bool_]:
        """Boolean mask selecting bars on or after ``eval_start``."""
        mask: NDArray[np.bool_] = np.asarray(self.dates >= pd.Timestamp(eval_start), dtype=bool)
        return mask


def validate_ohlcv_frame(df: pl.DataFrame) -> None:
    """Validate schema, duplicate keys, crypto exclusion, and basic OHLCV invariants."""
    required = {"date", "symbol", "open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Parquet panel missing required columns: {sorted(missing)}")
    if df.is_empty():
        raise ValueError("Parquet panel is empty")

    symbols = sorted(df.get_column("symbol").unique().to_list())
    assert_no_crypto_symbols(symbols)

    dup_count = df.height - df.select(["date", "symbol"]).n_unique()
    if dup_count > 0:
        raise ValueError(f"Found {dup_count} duplicate (date, symbol) rows in parquet panel")

    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        bad = df.filter(pl.col(col).is_null() | pl.col(col).is_nan() | (pl.col(col) <= 0.0)).height
        if bad > 0:
            raise ValueError(f"Column '{col}' has {bad} null/NaN/non-positive entries")

    bad_hl = df.filter(pl.col("high") + 1e-6 < pl.col("low")).height
    if bad_hl > 0:
        raise ValueError(f"Found {bad_hl} bars where high < low")

    bad_vol = df.filter(pl.col("volume").is_null() | (pl.col("volume") < 0.0)).height
    if bad_vol > 0:
        raise ValueError(f"Found {bad_vol} bars with null or negative volume")


def load_parquet_panel(
    parquet_path: str | Path,
    *,
    start: str | None = None,
    end: str | None = None,
) -> EquityPanel:
    """Load the frozen US equities & ETF parquet panel without any backfilling.

    Each symbol is aligned strictly onto the ``SPY`` trading calendar. Pre-inception
    missing values remain ``NaN`` (zero backfill). Post-inception holiday/trading gaps
    are forward-filled strictly causally from the last observed session.
    """
    path = Path(parquet_path)
    df = pl.read_parquet(path)
    validate_ohlcv_frame(df)

    if start is not None:
        df = df.filter(pl.col("date") >= pd.Timestamp(start))
    if end is not None:
        df = df.filter(pl.col("date") <= pd.Timestamp(end))

    pdf = df.to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"]).dt.normalize()

    tickers = tuple(sorted(pdf["symbol"].unique().tolist()))
    assert_no_crypto_symbols(tickers)
    if BENCHMARK_TICKER not in tickers:
        raise ValueError(f"Benchmark ticker '{BENCHMARK_TICKER}' missing from panel")

    spy_dates = (
        pdf.loc[pdf["symbol"] == BENCHMARK_TICKER, "date"]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )
    base_idx = pd.DatetimeIndex(spy_dates)

    open_map: dict[str, Float64Array] = {}
    high_map: dict[str, Float64Array] = {}
    low_map: dict[str, Float64Array] = {}
    close_map: dict[str, Float64Array] = {}
    vol_map: dict[str, Float64Array] = {}

    grouped = {sym: grp.set_index("date").sort_index() for sym, grp in pdf.groupby("symbol")}
    for sym in tickers:
        sub = grouped[sym].reindex(base_idx)
        first_valid = sub["close"].first_valid_index()
        if first_valid is not None:
            # Causal forward-fill ONLY after inception; pre-inception stays NaN.
            post_mask = np.asarray(sub.index >= first_valid, dtype=bool)
            for col in ("open", "high", "low", "close"):
                filled = sub[col].ffill()
                sub[col] = np.where(post_mask, filled.to_numpy(dtype=np.float64), np.nan)
            vol_filled = sub["volume"].fillna(0.0)
            sub["volume"] = np.where(post_mask, vol_filled.to_numpy(dtype=np.float64), np.nan)
        open_map[sym] = sub["open"].to_numpy(dtype=np.float64)
        high_map[sym] = sub["high"].to_numpy(dtype=np.float64)
        low_map[sym] = sub["low"].to_numpy(dtype=np.float64)
        close_map[sym] = sub["close"].to_numpy(dtype=np.float64)
        vol_map[sym] = sub["volume"].to_numpy(dtype=np.float64)

    return EquityPanel(
        dates=base_idx,
        tickers=tickers,
        open=open_map,
        high=high_map,
        low=low_map,
        close=close_map,
        volume=vol_map,
    )
