"""
Size Factor (CNE5 Style: Size) and Non-linear Size

LNCAP = ln(market_cap) = ln(close_price × shares_outstanding)

NLSIZE:
  1. Standardize Size → z
  2. Cube: z³
  3. Orthogonalize to Size
  4. Winsorize + Standardize
"""
import numpy as np
import pandas as pd
from factor_utils import winsorize_standardize, orthogonalize_panel


def compute_size(
    close: pd.DataFrame,   # (date × code) close price
    shares: pd.DataFrame,  # (date × code) shares outstanding (万份 or 份)
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Compute LNCAP = ln(total market cap).

    Aligns close and shares by date and code.
    """
    common_dates = close.index.intersection(shares.index)
    common_codes = close.columns.intersection(shares.columns)

    price = close.loc[common_dates, common_codes]
    shr = shares.loc[common_dates, common_codes]

    mktcap = price * shr  # total market cap (in whatever currency unit)
    lncap = np.log(mktcap.replace(0, np.nan))

    if normalize:
        lncap = lncap.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=common_codes)

    return lncap


def compute_nonlinear_size(
    size_factor: pd.DataFrame,   # already-standardized LNCAP panel
    normalize: bool = True,
) -> pd.DataFrame:
    """
    Compute NLSIZE = cube of standardized Size, orthogonalized to Size.

    Steps:
      1. z = standardized Size (input)
      2. nlsize_raw = z³
      3. orthogonalize nlsize_raw vs z (market-cap weighted; use equal weights here)
      4. Winsorize + Standardize
    """
    nlsize_raw = size_factor ** 3

    # Orthogonalize row-by-row (cross-section each date)
    nlsize_orth = orthogonalize_panel(nlsize_raw, size_factor, mktcap_panel=None)

    if normalize:
        nlsize_orth = nlsize_orth.apply(
            lambda row: winsorize_standardize(row.dropna()), axis=1
        ).reindex(columns=size_factor.columns)

    return nlsize_orth
