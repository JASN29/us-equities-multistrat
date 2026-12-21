"""Consolidate raw per-ticker daily CSV files into the frozen US equities parquet panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import polars as pl

from equities_multistrat.data_loader import (
    ALL_UNIVERSE_47,
    assert_no_crypto_symbols,
    validate_ohlcv_frame,
)


def build_parquet_from_csv_dir(source_dir: Path, output_path: Path) -> None:
    """Read the 47 US equities & ETF CSVs (excluding any crypto files) and write parquet."""
    frames: list[pd.DataFrame] = []
    missing: list[str] = []

    for sym in ALL_UNIVERSE_47:
        csv_path = source_dir / f"{sym}_10y.csv"
        if not csv_path.is_file():
            missing.append(sym)
            continue
        df = pd.read_csv(csv_path)
        col_map = {c: c.strip().lower() for c in df.columns}
        df = df.rename(columns=col_map)
        date_col = "date" if "date" in df.columns else df.columns[0]
        parsed = pd.DataFrame(
            {
                "date": pd.to_datetime(df[date_col]).dt.normalize(),
                "symbol": sym,
                "open": pd.to_numeric(df["open"], errors="raise").astype("float64"),
                "high": pd.to_numeric(df["high"], errors="raise").astype("float64"),
                "low": pd.to_numeric(df["low"], errors="raise").astype("float64"),
                "close": pd.to_numeric(df["close"], errors="raise").astype("float64"),
                "volume": pd.to_numeric(df["volume"], errors="raise").astype("float64"),
            }
        )
        # Ensure high >= max(open, close, low) and low <= min(open, close, high) against tiny float rounding
        raw_high = parsed["high"]
        raw_low = parsed["low"]
        parsed["high"] = pd.concat([parsed["open"], parsed["close"], raw_high, raw_low], axis=1).max(axis=1)
        parsed["low"] = pd.concat([parsed["open"], parsed["close"], raw_high, raw_low], axis=1).min(axis=1)
        parsed = parsed.drop_duplicates(subset=["date", "symbol"], keep="last")
        frames.append(parsed)

    if missing:
        raise FileNotFoundError(f"Missing expected universe CSV files: {missing}")

    combined = pd.concat(frames, ignore_index=True).sort_values(["date", "symbol"])
    symbols = sorted(combined["symbol"].unique().tolist())
    assert_no_crypto_symbols(symbols)

    pl_df = pl.from_pandas(combined).with_columns(pl.col("date").cast(pl.Date))
    validate_ohlcv_frame(pl_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pl_df.write_parquet(output_path, compression="zstd")
    min_d = pl_df.get_column("date").min()
    max_d = pl_df.get_column("date").max()
    print(f"Wrote {pl_df.height:,} rows across {len(symbols)} symbols ({min_d} to {max_d}) -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen US equities & ETF parquet dataset.")
    parser.add_argument("--source-dir", type=Path, required=True, help="Directory with *_10y.csv files.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/us_equities_etfs_2015_2026.parquet"),
        help="Output parquet file path.",
    )
    args = parser.parse_args()
    build_parquet_from_csv_dir(args.source_dir, args.output)


if __name__ == "__main__":
    main()
