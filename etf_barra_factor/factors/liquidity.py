"""
Liquidity Factor (CNE5 Style: Liquidity)

Liquidity = 0.35·STOM + 0.35·STOQ + 0.30·STOA

STOM = ln(Σ_{t=1}^{21} V_t/S_t)         — 1-month share turnover
STOQ = ln(1/3 · Σ_{τ=1}^{3} exp(STOM_τ)) — 3-month avg turnover
STOA = ln(1/12 · Σ_{τ=1}^{12} exp(STOM_τ))— 12-month avg turnover

V_t = trading volume (shares or CNY amount / price)
S_t = shares outstanding
"""
import numpy as np
import pandas as pd
from factor_utils import winsorize_standardize


def _compute_monthly_stom(
    volume: pd.DataFrame,   # (date × code) daily volume (share units)
    shares: pd.DataFrame,   # (date × code) shares outstanding
    days: int = 21,
) -> pd.DataFrame:
    """
    Compute STOM for every trailing 21-day window.
    Returns (date × code) panel where each date = ln(sum_turnover over past 21 days).
    """
    # Daily turnover rate
    common_dates = volume.index.intersection(shares.index)
    common_codes = volume.columns.intersection(shares.columns)
    vol = volume.loc[common_dates, common_codes]
    shr = shares.loc[common_dates, common_codes]

    turnover = vol / shr.replace(0, np.nan)

    dates = turnover.index
    codes = turnover.columns
    result = pd.DataFrame(np.nan, index=dates, columns=codes)

    for i in range(days, len(dates) + 1):
        current_date = dates[i - 1]
        chunk = turnover.iloc[i - days: i]
        stom_row = np.log(chunk.sum(axis=0).replace(0, np.nan))
        result.loc[current_date] = stom_row

    return result


def compute_liquidity(
    volume: pd.DataFrame,   # (date × code) daily trading volume
    shares: pd.DataFrame,   # (date × code) shares outstanding
    days_per_month: int = 21,
    w_stom: float = 0.35,
    w_stoq: float = 0.35,
    w_stoa: float = 0.30,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Compute Liquidity factor = 0.35·STOM + 0.35·STOQ + 0.30·STOA.

    Returns (date × code) panel.
    """
    # Step 1: monthly STOM for each trailing 21-day window
    stom_panel = _compute_monthly_stom(volume, shares, days=days_per_month)

    common_codes = stom_panel.columns
    dates = stom_panel.index
    n = len(dates)

    stom_vals = pd.DataFrame(np.nan, index=dates, columns=common_codes)
    stoq_vals = pd.DataFrame(np.nan, index=dates, columns=common_codes)
    stoa_vals = pd.DataFrame(np.nan, index=dates, columns=common_codes)

    for i, current_date in enumerate(dates):
        # STOM: most recent 21-day window (already computed above)
        stom_vals.loc[current_date] = stom_panel.iloc[i]

        # STOQ: average of last 3 monthly STOMs
        if i >= 2:
            # 3 consecutive monthly windows = last 3 × 21 days
            months = []
            for m in range(3):
                if i - m >= 0:
                    months.append(stom_panel.iloc[i - m])
            if months:
                stoq_vals.loc[current_date] = np.log(
                    np.mean([np.exp(m) for m in months], axis=0)
                )

        # STOA: average of last 12 monthly STOMs
        if i >= 11:
            months = []
            for m in range(12):
                if i - m >= 0:
                    months.append(stom_panel.iloc[i - m])
            if months:
                stoa_vals.loc[current_date] = np.log(
                    np.mean([np.exp(m) for m in months], axis=0)
                )

    def _std(df):
        return df.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=common_codes)

    stom_std = _std(stom_vals)
    stoq_std = _std(stoq_vals)
    stoa_std = _std(stoa_vals)

    liquidity = w_stom * stom_std + w_stoq * stoq_std + w_stoa * stoa_std

    if normalize:
        liquidity = liquidity.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=common_codes)

    return liquidity
