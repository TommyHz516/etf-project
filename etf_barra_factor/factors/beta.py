"""
Beta Factor (CNE5 Style: Beta)

BETA = slope of regression: (r_t - rf_t) = α + β·R_t + e_t
  - Trailing 252 trading days
  - Half-life 63 days (exponential weighting)
  - R_t = cap-weighted excess return of the ETF universe
  - rf_t = risk-free rate (use 0 or 1-year Treasury / overnight rate)
"""
import numpy as np
import pandas as pd
from typing import Optional
from factor_utils import exp_weights, winsorize_standardize


def _compute_beta_single(
    excess_returns: np.ndarray,   # shape (252,), ETF excess returns
    market_returns: np.ndarray,   # shape (252,), universe excess returns
    half_life: int = 63,
) -> tuple[float, np.ndarray]:
    """
    WLS regression with exponential weights.
    Returns (beta, residuals).
    """
    n = len(excess_returns)
    w = exp_weights(n, half_life)
    sqrt_w = np.sqrt(w)

    y = excess_returns * sqrt_w
    x = np.column_stack([np.ones(n), market_returns]) * sqrt_w[:, None]

    coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    alpha, beta = coef
    fitted = alpha + beta * market_returns
    residuals = excess_returns - fitted
    return beta, residuals


def compute_beta(
    returns: pd.DataFrame,          # (date × code) ETF daily returns
    market_returns: pd.Series,      # (date,) cap-weighted ETF universe return
    rf: Optional[pd.Series] = None, # (date,) risk-free rate; defaults to 0
    window: int = 252,
    half_life: int = 63,
    normalize: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Beta factor for all ETFs on all dates.

    Returns
    -------
    beta_panel   : (date × code) DataFrame of BETA values
    hsigma_panel : (date × code) DataFrame of residual σ (used in ResidVol)
    """
    if rf is None:
        rf = pd.Series(0.0, index=returns.index)

    # Align
    common_dates = returns.index.intersection(market_returns.index).intersection(rf.index)
    ret = returns.loc[common_dates]
    mkt = market_returns.loc[common_dates]
    rfr = rf.loc[common_dates]

    # Excess returns
    excess_ret = ret.sub(rfr, axis=0)
    excess_mkt = mkt - rfr

    dates = ret.index
    codes = ret.columns

    beta_vals = pd.DataFrame(np.nan, index=dates, columns=codes)
    hsigma_vals = pd.DataFrame(np.nan, index=dates, columns=codes)

    for i in range(window, len(dates) + 1):
        current_date = dates[i - 1]
        er_window = excess_ret.iloc[i - window: i]
        em_window = excess_mkt.iloc[i - window: i].values

        for code in codes:
            col = er_window[code].values
            valid = ~np.isnan(col) & ~np.isnan(em_window)
            if valid.sum() < window // 2:
                continue
            beta, resid = _compute_beta_single(
                col[valid], em_window[valid], half_life=half_life
            )
            beta_vals.loc[current_date, code] = beta
            # HSIGMA: exp-weighted std of residuals
            w = exp_weights(valid.sum(), half_life)
            mean_r = np.average(resid, weights=w)
            var_r = np.average((resid - mean_r) ** 2, weights=w)
            hsigma_vals.loc[current_date, code] = np.sqrt(var_r)

    if normalize:
        beta_vals = beta_vals.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=codes)

    return beta_vals, hsigma_vals
