import numpy as np
import pandas as pd
from data_loader import ETFDataLoader

loader = ETFDataLoader()
START, END = 20240101, 20240228

checks = [
    ('returns',          'returns'),
    ('close',            'close'),
    ('volume',           'volume'),
    ('cap',              'cap'),
    ('shares_float',     'shares_float'),
    ('trade_status',     'trade_status'),
    ('bspv_bid_amt_sum', 'bspv_bid_amt_sum'),
    ('bspv_ask_amt_sum', 'bspv_ask_amt_sum'),
    ('is_t0',            'is_t0'),
    ('is_t1',            'is_t1'),
]

for name, field in checks:
    try:
        df = loader.load(field, START, END)
        pct_nan = 100 * df.isna().sum().sum() / df.size
        sample = df.iloc[0].dropna().values[:3]
        print(f"[OK] {name:<25} shape={str(df.shape):<15} NaN={pct_nan:.1f}%  sample={sample}")
    except Exception as e:
        print(f"[FAIL] {name}: {e}")

print("\ncodes[:5]:", loader.codes[:5])
dates = loader.get_trading_dates(START, END)
print(f"dates: {len(dates)} days, {dates[0]}~{dates[-1]}")
