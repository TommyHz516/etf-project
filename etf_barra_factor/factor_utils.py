"""
ETF Barra Factor - Utility functions
Standardization, winsorizing, orthogonalization, exponential weighting
"""
import numpy as np
import pandas as pd
from typing import Optional


# ─── Weighting ────────────────────────────────────────────────────────────────

def exp_weights(n: int, half_life: int) -> np.ndarray:
    """
    Exponential decay weights for the most recent n observations.
    Weight[0] is the oldest, Weight[n-1] is the most recent.
    """
    decay = 0.5 ** (1.0 / half_life)
    w = decay ** np.arange(n - 1, -1, -1)  # most recent = highest weight
    return w / w.sum()


# ─── Standardization ──────────────────────────────────────────────────────────

def winsorize(series: pd.Series, n_mad: float = 3.0) -> pd.Series:
    """
    Winsorize by ±n_mad × MAD (median absolute deviation).
    Standard in Barra risk models.
    """
    med = series.median()
    mad = (series - med).abs().median()
    if mad == 0:
        return series
    lower = med - n_mad * mad
    upper = med + n_mad * mad
    return series.clip(lower=lower, upper=upper)


def standardize(series: pd.Series) -> pd.Series:
    """Z-score standardize: (x - mean) / std."""
    mean = series.mean()
    std = series.std()
    if std == 0 or np.isnan(std):
        return series * np.nan
    return (series - mean) / std


def winsorize_standardize(series: pd.Series, n_mad: float = 3.0) -> pd.Series:
    """Winsorize then standardize — standard Barra factor normalization."""
    return standardize(winsorize(series, n_mad))


def cross_section_normalize(df: pd.DataFrame, n_mad: float = 3.0) -> pd.DataFrame:
    """
    Apply winsorize + standardize cross-sectionally (each date independently).
    Input: (date × code) DataFrame.
    Output: same shape, normalized.
    """
    return df.apply(lambda row: winsorize_standardize(row.dropna()), axis=1).reindex(
        columns=df.columns
    )


# ─── Orthogonalization ────────────────────────────────────────────────────────

def orthogonalize(
    factor: pd.Series,
    target: pd.Series,
    weights: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Regress factor on target (with optional weights) and return residuals.
    Used e.g. to orthogonalize ResidualVolatility against Beta.

    Both series must be aligned by index (ETF codes on a given date).
    """
    common = factor.index.intersection(target.index)
    if len(common) < 5:
        return factor

    y = factor.loc[common].values
    x = target.loc[common].values
    x = np.column_stack([np.ones(len(x)), x])

    if weights is not None:
        w = weights.loc[common].values
        w = w / w.sum()
        # WLS via sqrt(w) weighting
        sqrt_w = np.sqrt(w)
        y_w = y * sqrt_w
        x_w = x * sqrt_w[:, None]
        coef, _, _, _ = np.linalg.lstsq(x_w, y_w, rcond=None)
    else:
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)

    resid = y - x @ coef
    result = factor.copy()
    result.loc[common] = resid
    return result


def orthogonalize_panel(
    factor_panel: pd.DataFrame,
    target_panel: pd.DataFrame,
    mktcap_panel: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Orthogonalize factor_panel against target_panel, cross-sectionally each date.
    """
    result = pd.DataFrame(index=factor_panel.index, columns=factor_panel.columns,
                          dtype=float)
    for date in factor_panel.index:
        f = factor_panel.loc[date].dropna()
        t = target_panel.loc[date].dropna()
        if mktcap_panel is not None:
            w = mktcap_panel.loc[date].dropna()
        else:
            w = None
        result.loc[date] = orthogonalize(f, t, w)
    return result


# ─── Rolling helpers ──────────────────────────────────────────────────────────

def rolling_exp_std(returns: pd.Series, window: int, half_life: int) -> float:
    """
    Exponentially-weighted standard deviation over trailing `window` days.
    """
    if len(returns) < window:
        return np.nan
    r = returns.iloc[-window:].values
    w = exp_weights(window, half_life)
    mean_w = np.average(r, weights=w)
    var_w = np.average((r - mean_w) ** 2, weights=w)
    return np.sqrt(var_w)


def panel_rolling_exp_std(
    panel: pd.DataFrame, window: int, half_life: int
) -> pd.DataFrame:
    """Apply rolling_exp_std across all codes in a (date × code) panel."""
    result = pd.DataFrame(index=panel.index, columns=panel.columns, dtype=float)
    for code in panel.columns:
        s = panel[code].dropna()
        vals = []
        dates = []
        for i in range(window, len(s) + 1):
            v = rolling_exp_std(s.iloc[i - window: i], window, half_life)
            vals.append(v)
            dates.append(s.index[i - 1])
        result.loc[dates, code] = vals
    return result


# ─── Market return ────────────────────────────────────────────────────────────

def cap_weighted_return(
    returns: pd.DataFrame,
    mktcap: pd.DataFrame,
) -> pd.Series:
    """
    Compute cap-weighted market return (used as Rt in Beta regression).
    Both inputs are (date × code) panels.
    """
    common_dates = returns.index.intersection(mktcap.index)
    r = returns.loc[common_dates]
    m = mktcap.loc[common_dates]

    def _wavg(row_r, row_m):
        valid = row_r.notna() & row_m.notna() & (row_m > 0)
        if valid.sum() == 0:
            return np.nan
        w = row_m[valid] / row_m[valid].sum()
        return (row_r[valid] * w).sum()

    return pd.Series(
        [_wavg(r.loc[d], m.loc[d]) for d in common_dates],
        index=common_dates,
    )
