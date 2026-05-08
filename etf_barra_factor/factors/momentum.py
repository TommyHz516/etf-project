"""
Momentum Factor (CNE5 Style: Momentum)

RSTR = Σ w_t · [ln(1+r_t) - ln(1+rf_t)]   for t = L..T+L
  - T = 504 trading days lookback
  - L = 21 trading days lag (skip most recent month)
  - w_t = exponential weight, half-life = 126 days
"""
import numpy as np
import pandas as pd
from typing import Optional
from factor_utils import exp_weights, winsorize_standardize


def compute_momentum(
    returns: pd.DataFrame,          # (date × code) daily returns
    rf: Optional[pd.Series] = None, # (date,) risk-free rate
    T: int = 504,
    L: int = 21,
    half_life: int = 126,
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Compute RSTR momentum factor.

    The total lookback is T + L = 525 days.
    The most recent L=21 days are skipped (short-term reversal exclusion).

    Returns
    -------
    rstr_panel : (date × code) DataFrame
    """
    if rf is None:
        rf = pd.Series(0.0, index=returns.index)

    common_dates = returns.index.intersection(rf.index)
    ret = returns.loc[common_dates]
    rfr = rf.loc[common_dates]

    # Log excess returns
    log_excess = np.log1p(ret).sub(np.log1p(rfr), axis=0)

    total_window = T + L
    dates = ret.index
    codes = ret.columns
    weights = exp_weights(T, half_life)  # weights for the T-day window (no lag)

    rstr_vals = pd.DataFrame(np.nan, index=dates, columns=codes)

    for i in range(total_window, len(dates) + 1):
        current_date = dates[i - 1]
        # Window: [i - T - L, i - L)  (skip the most recent L days)
        window_slice = log_excess.iloc[i - total_window: i - L]  # shape (T, n_codes)

        for code in codes:
            col = window_slice[code].values
            valid = ~np.isnan(col)
            if valid.sum() < T // 2:
                continue
            # Use exp weights aligned to valid observations
            w = exp_weights(valid.sum(), half_life)
            rstr_vals.loc[current_date, code] = np.dot(w, col[valid])

    if normalize:
        rstr_vals = rstr_vals.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=codes)

    return rstr_vals
