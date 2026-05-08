"""
ETF Barra Factor Pipeline
Runs all factors end-to-end and saves to output directory.

Usage:
    python factor_pipeline.py --start 20200101 --end 20241231 --output ./output
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

from data_loader import ETFDataLoader, get_loader
from factor_utils import cap_weighted_return, cross_section_normalize
from factors.beta import compute_beta
from factors.momentum import compute_momentum
from factors.size import compute_size, compute_nonlinear_size
from factors.residual_volatility import compute_dastd, compute_cmra, compute_residual_volatility
from factors.liquidity import compute_liquidity
from factors.etf_specific import compute_order_imbalance, compute_intraday_volatility


def run_pipeline(
    start: int,
    end: int,
    output_dir: str,
    rf_rate: float = 0.02,
    save_format: str = 'parquet',
    directory: str = None,
) -> dict:
    """
    Compute all ETF Barra factors for [start, end].

    Parameters
    ----------
    start/end   : integer YYYYMMDD
    output_dir  : where to save factor parquet files
    rf_rate     : annualized risk-free rate (default 2%)
    save_format : 'parquet' | 'csv'
    directory   : commoncache path (uses default if None)
    """
    from data_loader import DIRECTORY_ETF
    loader = ETFDataLoader(directory or DIRECTORY_ETF)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    daily_rf_val = rf_rate / 252

    # ── Load base data ────────────────────────────────────────────────────────
    print("[1/8] Loading base data...")
    returns     = loader.load_returns(start, end)
    close       = loader.load_close(start, end)
    volume      = loader.load_volume(start, end)
    shares      = loader.load_shares(start, end, kind='float')
    cap         = loader.load_cap(start, end)
    tradable    = loader.get_tradable_mask(start, end)

    # Mask non-tradable days with NaN
    returns = returns.where(tradable)
    close   = close.where(tradable)
    volume  = volume.where(tradable)

    # Daily risk-free rate series
    daily_rf = pd.Series(daily_rf_val, index=returns.index)

    # Cap-weighted market return (ETF universe)
    market_ret = cap_weighted_return(returns, cap)

    factors = {}

    # ── Beta ──────────────────────────────────────────────────────────────────
    print("[2/8] Computing Beta...")
    beta_panel, hsigma_panel = compute_beta(
        returns=returns,
        market_returns=market_ret,
        rf=daily_rf,
        window=252,
        half_life=63,
    )
    factors['Beta'] = beta_panel
    _save(beta_panel, out / f'Beta.{save_format}', save_format)

    # ── Momentum ──────────────────────────────────────────────────────────────
    print("[3/8] Computing Momentum...")
    momentum = compute_momentum(
        returns=returns,
        rf=daily_rf,
        T=504, L=21, half_life=126,
    )
    factors['Momentum'] = momentum
    _save(momentum, out / f'Momentum.{save_format}', save_format)

    # ── Size + NonlinearSize ──────────────────────────────────────────────────
    print("[4/8] Computing Size...")
    size = compute_size(close=close, shares=shares)
    nlsize = compute_nonlinear_size(size)
    factors['Size'] = size
    factors['NonlinearSize'] = nlsize
    _save(size,   out / f'Size.{save_format}',          save_format)
    _save(nlsize, out / f'NonlinearSize.{save_format}', save_format)

    # ── Residual Volatility ───────────────────────────────────────────────────
    print("[5/8] Computing Residual Volatility...")
    dastd  = compute_dastd(returns=returns, rf=daily_rf, window=252, half_life=42)
    cmra   = compute_cmra(returns=returns, rf=daily_rf, n_months=12)
    resvol = compute_residual_volatility(
        dastd=dastd, cmra=cmra,
        hsigma=hsigma_panel, beta_panel=beta_panel,
    )
    factors['ResidualVolatility'] = resvol
    _save(resvol, out / f'ResidualVolatility.{save_format}', save_format)

    # ── Liquidity ─────────────────────────────────────────────────────────────
    print("[6/8] Computing Liquidity...")
    liquidity = compute_liquidity(volume=volume, shares=shares)
    factors['Liquidity'] = liquidity
    _save(liquidity, out / f'Liquidity.{save_format}', save_format)

    # ── Order Imbalance (ETF-specific) ────────────────────────────────────────
    print("[7/8] Computing Order Imbalance...")
    try:
        bid_amt, ask_amt = loader.load_order_imbalance_raw(start, end)
        # Align to same universe as returns
        common_codes = returns.columns.intersection(bid_amt.columns)
        oi = compute_order_imbalance(
            bid_amt=bid_amt[common_codes],
            ask_amt=ask_amt[common_codes],
        )
        factors['OrderImbalance'] = oi
        _save(oi, out / f'OrderImbalance.{save_format}', save_format)
    except Exception as e:
        print(f"  [SKIP] OrderImbalance: {e}")

    # ── Intraday Volatility (ETF-specific) ────────────────────────────────────
    print("[8/8] Computing Intraday Volatility...")
    try:
        intraday = loader.load_intraday(
            'Interval5mTickStats.BidAmountMax_1', start, end
        )
        iv = compute_intraday_volatility(intraday_dict=intraday)
        common_codes = returns.columns.intersection(iv.columns)
        iv = iv[common_codes]
        factors['IntradayVolatility'] = iv
        _save(iv, out / f'IntradayVolatility.{save_format}', save_format)
    except Exception as e:
        print(f"  [SKIP] IntradayVolatility: {e}")

    print(f"\nDone. Saved to: {out}")
    print(f"Factors: {list(factors.keys())}")
    return factors


def _save(df: pd.DataFrame, path: Path, fmt: str) -> None:
    if fmt == 'parquet':
        df.to_parquet(path)
    else:
        df.to_csv(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ETF Barra Factor Pipeline')
    parser.add_argument('--start',  type=int, default=20200101)
    parser.add_argument('--end',    type=int, default=20241231)
    parser.add_argument('--output', type=str, default='./output')
    parser.add_argument('--rf',     type=float, default=0.02)
    parser.add_argument('--format', type=str,   default='parquet',
                        choices=['parquet', 'csv'])
    args = parser.parse_args()

    run_pipeline(
        start=args.start,
        end=args.end,
        output_dir=args.output,
        rf_rate=args.rf,
        save_format=args.format,
    )
