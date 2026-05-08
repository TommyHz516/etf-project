"""
Residual Volatility Factor (CNE5 Style: Residual Volatility)

ResVol = 0.74 · DASTD + 0.16 · CMRA + 0.10 · HSIGMA

DASTD : Daily std of excess returns, trailing 252 days, half-life 42
CMRA  : Cumulative Range over 12 months (each month = 21 trading days)
HSIGMA: Std of Beta regression residuals (computed in beta.py)

Note: ResVol is orthogonalized to Beta to reduce collinearity.
"""
import numpy as np
import pandas as pd
from typing import Optional
from factor_utils import exp_weights, winsorize_standardize, orthogonalize_panel


def compute_dastd(
    returns: pd.DataFrame,
    rf: Optional[pd.Series] = None,
    window: int = 252,
    half_life: int = 42,
) -> pd.DataFrame:
    """
    DASTD: exponentially-weighted daily std of excess returns.
    """
    if rf is None:
        rf = pd.Series(0.0, index=returns.index)

    common = returns.index.intersection(rf.index)
    excess = returns.loc[common].sub(rf.loc[common], axis=0)

    dates = excess.index
    codes = excess.columns
    result = pd.DataFrame(np.nan, index=dates, columns=codes)
    w = exp_weights(window, half_life)

    for i in range(window, len(dates) + 1):
        current_date = dates[i - 1]
        chunk = excess.iloc[i - window: i]
        for code in codes:
            col = chunk[code].values
            valid = ~np.isnan(col)
            if valid.sum() < window // 2:
                continue
            wv = exp_weights(valid.sum(), half_life)
            mean_v = np.average(col[valid], weights=wv)
            var_v = np.average((col[valid] - mean_v) ** 2, weights=wv)
            result.loc[current_date, code] = np.sqrt(var_v)

    return result


def compute_cmra(
    returns: pd.DataFrame,
    rf: Optional[pd.Series] = None,
    n_months: int = 12,
    days_per_month: int = 21,
) -> pd.DataFrame:
    """
    CMRA: Cumulative Range.

    Z(T) = Σ_{τ=1}^{T} [ln(1+r_τ) - ln(1+rf_τ)]   (monthly compounded)
    CMRA = Z_max - Z_min   over T = 1..12 months
    """
    if rf is None:
        rf = pd.Series(0.0, index=returns.index)

    common = returns.index.intersection(rf.index)
    log_excess = np.log1p(returns.loc[common]).sub(np.log1p(rf.loc[common]), axis=0)

    total_window = n_months * days_per_month
    dates = log_excess.index
    codes = log_excess.columns
    result = pd.DataFrame(np.nan, index=dates, columns=codes)

    for i in range(total_window, len(dates) + 1):
        current_date = dates[i - 1]
        chunk = log_excess.iloc[i - total_window: i]

        for code in codes:
            col = chunk[code].values
            # Compute monthly log-excess returns (sum over each 21-day block)
            monthly = []
            for m in range(n_months):
                block = col[m * days_per_month: (m + 1) * days_per_month]
                if np.isnan(block).any():
                    monthly.append(np.nan)
                else:
                    monthly.append(block.sum())

            if any(np.isnan(v) for v in monthly):
                continue

            # Cumulative sums Z(1), Z(2), ..., Z(12)
            z = np.cumsum(monthly)
            result.loc[current_date, code] = z.max() - z.min()

    return result


def compute_residual_volatility(
    dastd: pd.DataFrame,          # DASTD panel (date × code)
    cmra: pd.DataFrame,           # CMRA panel
    hsigma: pd.DataFrame,         # HSIGMA panel (from beta.py)
    beta_panel: pd.DataFrame,     # BETA panel (for orthogonalization)
    w_dastd: float = 0.74,
    w_cmra: float = 0.16,
    w_hsigma: float = 0.10,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Combine DASTD, CMRA, HSIGMA into ResidualVolatility factor.
    Orthogonalize against Beta.
    """
    # Standardize each descriptor individually before combining
    def _std(df):
        return df.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=df.columns)

    dastd_std = _std(dastd)
    cmra_std = _std(cmra)
    hsigma_std = _std(hsigma)

    # Composite: align on common dates/codes
    common_dates = dastd_std.index.intersection(cmra_std.index).intersection(hsigma_std.index)
    common_codes = (
        dastd_std.columns
        .intersection(cmra_std.columns)
        .intersection(hsigma_std.columns)
    )

    resvol = (
        w_dastd * dastd_std.loc[common_dates, common_codes]
        + w_cmra * cmra_std.loc[common_dates, common_codes]
        + w_hsigma * hsigma_std.loc[common_dates, common_codes]
    )

    # Orthogonalize to Beta
    beta_aligned = beta_panel.reindex(index=common_dates, columns=common_codes)
    resvol = orthogonalize_panel(resvol, beta_aligned)

    if normalize:
        resvol = resvol.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=common_codes)

    return resvol
