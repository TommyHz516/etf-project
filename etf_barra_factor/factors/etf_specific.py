"""
ETF-Specific Factors

OrderImbalance    : 主动买卖不平衡 (BSPV.bid_amt_sum vs ask_amt_sum)
IntradayVolatility: 日内已实现波动率 (Interval5mTickStats)

Note:
  ETFT0/ETFT1/ETFNST/ETFTOP are boolean flags (is this ETF T+0 eligible, etc.)
  They are NOT creation/redemption flow data — used only as universe filters.
"""
import numpy as np
import pandas as pd
from factor_utils import winsorize_standardize


# ─── Order Imbalance ──────────────────────────────────────────────────────────

def compute_order_imbalance(
    bid_amt: pd.DataFrame,   # (date × code) 主动买金额  BSPV.bid_amt_sum
    ask_amt: pd.DataFrame,   # (date × code) 主动卖金额  BSPV.ask_amt_sum
    window: int = 21,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Order Imbalance = rolling mean of (bid - ask) / (bid + ask).

    Range: [-1, 1]. Positive = net buying pressure.
    Uses a 21-day rolling window to reduce daily noise.
    """
    common_dates = bid_amt.index.intersection(ask_amt.index)
    common_codes = bid_amt.columns.intersection(ask_amt.columns)

    bid = bid_amt.loc[common_dates, common_codes].replace(0, np.nan)
    ask = ask_amt.loc[common_dates, common_codes].replace(0, np.nan)

    total = bid + ask
    daily_imb = (bid - ask) / total.replace(0, np.nan)

    oi = daily_imb.rolling(window=window, min_periods=window // 2).mean()

    if normalize:
        oi = oi.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=common_codes)

    return oi


# ─── Intraday Volatility ──────────────────────────────────────────────────────

def compute_intraday_volatility(
    intraday_dict: dict,     # {date_str: DataFrame(n_intervals × n_codes)}
    window: int = 21,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Intraday Realized Volatility = rolling mean of daily RV.

    Daily RV = sqrt( Σ r_{t,i}² ) over all 5-min log returns on day d.

    Input: intraday_dict from loader.load_intraday()
      keys  : date strings 'YYYYMMDD'
      values: DataFrame shape (n_intervals, n_codes)

    Returns: (date × code) panel
    """
    rv_rows = {}
    for date_str, df in sorted(intraday_dict.items()):
        # df: (n_intervals, n_codes); compute log returns along interval axis
        prices = df.values.astype(float)  # (n_intervals, n_codes)
        with np.errstate(divide='ignore', invalid='ignore'):
            log_ret = np.log(prices[1:] / prices[:-1])  # (n_intervals-1, n_codes)
        # Realized vol = sqrt(sum of squared log returns), ignoring NaN
        rv = np.sqrt(np.nansum(log_ret ** 2, axis=0))   # (n_codes,)
        rv_rows[date_str] = pd.Series(rv, index=df.columns)

    if not rv_rows:
        return pd.DataFrame()

    rv_panel = pd.DataFrame(rv_rows).T  # (date, code)
    rv_panel.index = pd.to_datetime(rv_panel.index, format='%Y%m%d')
    rv_panel.index.name = 'date'
    rv_panel = rv_panel.astype(float)

    iv = rv_panel.rolling(window=window, min_periods=window // 2).mean()

    if normalize:
        iv = iv.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=rv_panel.columns)

    return iv
