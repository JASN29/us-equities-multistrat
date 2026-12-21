"""Causal multi-strategy US equities & ETF portfolio engine."""

from equities_multistrat.data_loader import (
    BANNED_CRYPTO_PREFIXES,
    BENCHMARK_TICKER,
    CASH_TICKER,
    DEFAULT_SECTOR_MAP,
    IBS_EQUITIES_12,
    MACRO_EQUITIES_15,
    STOCKS_30,
    STOCKS_BY_SECTOR_30,
    EquityPanel,
    assert_no_crypto_symbols,
    load_config,
    load_parquet_panel,
)
from equities_multistrat.evaluation import (
    compute_dsr,
    compute_purged_cpcv_pbo,
    evaluate_performance,
    slice_result_by_date,
)
from equities_multistrat.portfolio import (
    apply_cusum_breaker,
    build_equal_weight_portfolio,
    build_vol_targeted_portfolio,
)
from equities_multistrat.sleeves import (
    CrossSectionalPooledMetaSelector,
    DualMomentumSleeve,
    EquityBarSnapshot,
    IBSRSI2Sleeve,
    SleeveBacktestResult,
)

__all__ = [
    "BANNED_CRYPTO_PREFIXES",
    "BENCHMARK_TICKER",
    "CASH_TICKER",
    "DEFAULT_SECTOR_MAP",
    "IBS_EQUITIES_12",
    "MACRO_EQUITIES_15",
    "STOCKS_30",
    "STOCKS_BY_SECTOR_30",
    "CrossSectionalPooledMetaSelector",
    "DualMomentumSleeve",
    "EquityBarSnapshot",
    "EquityPanel",
    "IBSRSI2Sleeve",
    "SleeveBacktestResult",
    "apply_cusum_breaker",
    "assert_no_crypto_symbols",
    "build_equal_weight_portfolio",
    "build_vol_targeted_portfolio",
    "compute_dsr",
    "compute_purged_cpcv_pbo",
    "evaluate_performance",
    "load_config",
    "load_parquet_panel",
    "slice_result_by_date",
]
