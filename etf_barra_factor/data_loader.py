"""
ETF Barra Factor - Data Loader
Wraps CacheReader for clean pandas panel access.

CacheReader API:
    r = CacheReader(directory_etf)
    arr_list = r.get_raw_data('TableName.field', start_int, end_int)
    # arr_list: list of np.ndarray, one per trading day
    # arr_list[i]: shape (n_etf,) for daily data, (n_etf, n_intervals) for intraday

Field naming convention: 'TableName.fieldname'
  e.g. 'BaseData.close', 'Returns.returns', 'Shares.shares_float'

Date format: integer YYYYMMDD  e.g. 20240101
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path
from typing import Optional, Union

# ── CacheReader import ────────────────────────────────────────────────────────
# Add paths used by the server notebook environment
_SERVER_PATHS = [
    '/dfs/dataset/139-1648525648551/data/data/zsimrelease/research/zsim/core/',
    '/dfs/data/AlphaSparks',
    '/dfs/data/alphasparkrelease',
    '/dfs/data/AlphaSparkGit/alphasparkplatform',
    '/dfs/dataset/139-1648525648551/data/data2/research/ksimrelease/KsimVersion/ksim_latest_py3/ksimrelease/simlib/',
    '/dfs/dataset/139-1648525648551/data/data2/research/ksimrelease/KsimVersion/ksim_latest_py3/ksimrelease/zsim/core',
]
for _p in _SERVER_PATHS:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from commoncachereader import CacheReader

DIRECTORY_ETF = '/dfs/dataset/31-1772692466690/data/data_etf/datacache/commoncache'

# ── Confirmed field names (from explore_data.py output) ──────────────────────
FIELDS = {
    # BaseData (N=1712)
    'close':        'BaseData.close',
    'open':         'BaseData.open',
    'high':         'BaseData.high',
    'low':          'BaseData.low',
    'volume':       'BaseData.volume',
    'vwap':         'BaseData.vwap',
    'cap':          'BaseData.cap',           # 总市值
    'sharesout':    'BaseData.sharesout',      # 总份额
    'liquidity':    'BaseData.liquidity',
    'trade_status': 'BaseData.trade_status',  # 0=normal, nonzero=suspended

    # Returns (N=1712)
    'returns':      'Returns.returns',

    # Shares (N=1712)
    'shares_float': 'Shares.shares_float',
    'shares_free':  'Shares.shares_free',
    'cap_float':    'Shares.cap_float',
    'cap_free':     'Shares.cap_free',

    # Limits (N=1712)
    'up_limit':     'Limits.UpLimPrice',
    'dn_limit':     'Limits.DnLimPrice',

    # BSDU - Buy/Sell Deal Units (N=1744)
    'bsdu_bid_count':  'BSDU.bid_count',
    'bsdu_ask_count':  'BSDU.ask_count',
    'bsdu_bid_duavg':  'BSDU.bid_duavg',
    'bsdu_ask_duavg':  'BSDU.ask_duavg',

    # BSPV - Buy/Sell Price-Volume stats (N=1744)
    'bspv_bid_amt_sum':  'BSPV.bid_amt_sum',
    'bspv_ask_amt_sum':  'BSPV.ask_amt_sum',
    'bspv_bid_vol_sum':  'BSPV.bid_vol_sum',
    'bspv_ask_vol_sum':  'BSPV.ask_vol_sum',
    'bspv_bid_prs_avg':  'BSPV.bid_prs_avg',
    'bspv_ask_prs_avg':  'BSPV.ask_prs_avg',
    'bspv_bid_amt_skew': 'BSPV.bid_amt_skew',
    'bspv_ask_amt_skew': 'BSPV.ask_amt_skew',

    # ActDU - Active Deal Units (N=1744)
    'actdu_bid_count': 'ActDU.bid_count',
    'actdu_ask_count': 'ActDU.ask_count',
    'actdu_bid_duavg': 'ActDU.bid_duavg',
    'actdu_ask_duavg': 'ActDU.ask_duavg',

    # ActPV - Active Price-Volume (N=1744)
    'actpv_bid_amt_sum': 'ActPV.bid_amt_sum',
    'actpv_ask_amt_sum': 'ActPV.ask_amt_sum',
    'actpv_bid_vol_sum': 'ActPV.bid_vol_sum',
    'actpv_ask_vol_sum': 'ActPV.ask_vol_sum',

    # ABDU - Active Buy Deal Units (N=1744)
    'abdu_bid_count': 'ABDU.bid_count',
    'abdu_ask_count': 'ABDU.ask_count',
    'abdu_bid_duavg': 'ABDU.bid_duavg',
    'abdu_ask_duavg': 'ABDU.ask_duavg',

    # ETF type flags (boolean, N=1744)
    # True = this ETF supports the corresponding mechanism
    'is_t0':    'ETFT0',    # T+0 申购赎回
    'is_t1':    'ETFT1',    # T+1 申购赎回
    'is_nst':   'ETFNST',   # 非标准（现金）赎回
    'is_top':   'ETFTOP',   # 是否为主力 ETF
}


def _to_int_date(date) -> int:
    """Convert various date formats to integer YYYYMMDD."""
    if isinstance(date, int):
        return date
    d = pd.Timestamp(date)
    return int(d.strftime('%Y%m%d'))


class ETFDataLoader:
    """
    Thin wrapper around CacheReader that returns aligned pandas DataFrames.

    Usage
    -----
    loader = ETFDataLoader()
    close   = loader.load('close', '2023-01-01', '2024-12-31')
    returns = loader.load('returns', 20230101, 20241231)
    # Returns (date × code) DataFrame where columns are ETF codes (str)
    """

    def __init__(self, directory: str = DIRECTORY_ETF):
        self.reader = CacheReader(directory)
        self._codes: Optional[list] = None
        self._dates_cache: dict = {}

    # ── Code / Universe ───────────────────────────────────────────────────────

    @property
    def codes(self) -> list:
        """ETF code list (positional index → code string)."""
        if self._codes is None:
            try:
                self._codes = list(self.reader.get_codes())
            except AttributeError:
                try:
                    self._codes = list(self.reader.codes)
                except AttributeError:
                    # Fall back: read universe field
                    uni = self.reader.get_raw_data('__universe',
                                                   20240101, 20240102)
                    self._codes = list(uni[0])
        return self._codes

    def get_trading_dates(self, start, end) -> list[int]:
        """Return list of integer trading dates in [start, end]."""
        key = (_to_int_date(start), _to_int_date(end))
        if key not in self._dates_cache:
            try:
                dates = self.reader.get_dates(_to_int_date(start),
                                              _to_int_date(end))
            except TypeError:
                dates = self.reader.get_dates()
                dates = [d for d in dates
                         if key[0] <= d <= key[1]]
            self._dates_cache[key] = list(dates)
        return self._dates_cache[key]

    # ── Core loader ───────────────────────────────────────────────────────────

    def load(
        self,
        field: str,
        start,
        end,
        as_percent: bool = False,
    ) -> pd.DataFrame:
        """
        Load a daily field as a (date × code) DataFrame.

        Parameters
        ----------
        field       : short name from FIELDS dict, or raw 'Table.subfield' string
        start/end   : YYYYMMDD int or 'YYYY-MM-DD' string
        as_percent  : if True, multiply by 100 (useful for returns stored as 0.01)

        Returns
        -------
        pd.DataFrame with DatetimeIndex and ETF-code columns
        """
        raw_field = FIELDS.get(field, field)
        start_i = _to_int_date(start)
        end_i   = _to_int_date(end)

        arr_list = self.reader.get_raw_data(raw_field, start_i, end_i)
        dates    = self.get_trading_dates(start_i, end_i)

        if len(arr_list) != len(dates):
            # Trim to shorter length
            n = min(len(arr_list), len(dates))
            arr_list = arr_list[:n]
            dates    = dates[:n]

        # Build matrix
        n_codes = len(arr_list[0]) if arr_list else 0
        codes   = self.codes[:n_codes] if len(self.codes) >= n_codes else self.codes

        matrix = np.stack([np.asarray(a, dtype=float) for a in arr_list])
        # matrix: shape (n_days, n_codes)

        df = pd.DataFrame(
            matrix,
            index=pd.to_datetime([str(d) for d in dates], format='%Y%m%d'),
            columns=codes,
        )
        df.index.name = 'date'

        if as_percent:
            df = df * 100

        return df

    def load_intraday(
        self,
        field: str,
        start,
        end,
    ) -> dict[str, pd.DataFrame]:
        """
        Load intraday (5-min interval) data.

        Returns dict of {date_str: DataFrame(n_intervals × n_codes)}.
        e.g. field = 'Interval5mTickStats.BidAmountMax_1'
        """
        raw_field = FIELDS.get(field, field)
        start_i   = _to_int_date(start)
        end_i     = _to_int_date(end)

        arr_list = self.reader.get_raw_data(raw_field, start_i, end_i)
        dates    = self.get_trading_dates(start_i, end_i)

        result = {}
        for d, arr in zip(dates, arr_list):
            a = np.asarray(arr, dtype=float)
            date_str = str(d)
            # a: shape (n_etf, n_intervals) or (n_intervals, n_etf)
            # Assume (n_etf, n_intervals) based on first screenshot shape (1537, 49)
            n_codes = a.shape[0]
            codes = self.codes[:n_codes]
            result[date_str] = pd.DataFrame(a.T, columns=codes)
        return result

    # ── Convenience loaders ───────────────────────────────────────────────────

    def load_returns(self, start, end) -> pd.DataFrame:
        return self.load('returns', start, end)

    def load_close(self, start, end) -> pd.DataFrame:
        return self.load('close', start, end)

    def load_cap(self, start, end) -> pd.DataFrame:
        """Total market cap."""
        return self.load('cap', start, end)

    def load_volume(self, start, end) -> pd.DataFrame:
        return self.load('volume', start, end)

    def load_shares(self, start, end, kind: str = 'float') -> pd.DataFrame:
        """kind: 'float' | 'free' | 'out'"""
        field_map = {
            'float': 'shares_float',
            'free':  'shares_free',
            'out':   'sharesout',
        }
        return self.load(field_map[kind], start, end)

    def load_trade_status(self, start, end) -> pd.DataFrame:
        """0 = normal trading; nonzero = suspended/limit."""
        return self.load('trade_status', start, end)

    def get_tradable_mask(self, start, end) -> pd.DataFrame:
        """Boolean panel: True = ETF is normally tradable that day."""
        status = self.load_trade_status(start, end)
        return status == 0

    def load_order_imbalance_raw(self, start, end) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Raw bid/ask amounts for order imbalance computation.
        Returns (bid_amt, ask_amt) panels from BSPV.
        """
        bid = self.load('bspv_bid_amt_sum', start, end)
        ask = self.load('bspv_ask_amt_sum', start, end)
        return bid, ask

    def load_etf_flags(self, start, end) -> pd.DataFrame:
        """
        Load ETF mechanism flags as a multi-column panel.
        Returns DataFrame with MultiIndex columns (flag_name, code).
        """
        flags = {}
        for flag in ['is_t0', 'is_t1', 'is_nst', 'is_top']:
            try:
                flags[flag] = self.load(flag, start, end)
            except Exception:
                pass
        return flags


# ── Module-level singleton ────────────────────────────────────────────────────
_loader: Optional[ETFDataLoader] = None

def get_loader(directory: str = DIRECTORY_ETF) -> ETFDataLoader:
    """Get or create the module-level loader singleton."""
    global _loader
    if _loader is None:
        _loader = ETFDataLoader(directory)
    return _loader
