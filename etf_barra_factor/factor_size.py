# %% [Cell 1] 工具函数（粘一次，后面所有因子复用）

import numpy as np
import pandas as pd
from pathlib import Path

BARRA_DIR = Path('/dfs/data/etf/barra')
BARRA_DIR.mkdir(parents=True, exist_ok=True)

directory_etf = '/dfs/dataset/31-1772692466690/data/data_etf/datacache/commoncache'
r = CacheReader(directory_etf)

PREFIX = 'ETF_CNE5'
N_ETF  = 1744
UIDS   = list(r.uids)

def load_panel(field, start, end):
    """CacheReader 字段 → (date × etf) DataFrame"""
    dates  = r.get_tradays(start, end)
    arrays = r.get_raw_data(field, start, end)
    n      = min(len(dates), len(arrays))
    mat    = np.stack([np.asarray(a, dtype=float) for a in arrays[:n]])
    idx    = pd.to_datetime([str(d) for d in dates[:n]], format='%Y%m%d')
    cols   = UIDS[:mat.shape[1]]
    return pd.DataFrame(mat, index=idx, columns=cols)

def winsorize_std(df, n_mad=3.0):
    """逐日截面 MAD 去极值 + Z-score 标准化"""
    def _ws(row):
        v = row.dropna()
        if len(v) < 5:
            return row
        med = v.median()
        mad = (v - med).abs().median()
        if mad == 0:
            return row
        lo, hi = med - n_mad * mad, med + n_mad * mad
        v2  = v.clip(lo, hi)
        std = v2.std()
        if std == 0:
            return row
        return row.clip(lo, hi).subtract(v2.mean()).divide(std)
    return df.apply(_ws, axis=1)

def save_factor(df, factor_name, prefix=PREFIX, out_dir=BARRA_DIR):
    """
    每个因子单独一个文件夹，按年份分子目录，每天一个 CSV：
    {out_dir}/{prefix}.{factor_name}/{YYYY}/{YYYYMMDD}.csv
    """
    import json
    factor_dir = Path(out_dir) / f'{prefix}.{factor_name}'
    factor_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "separator": ",",
        "symbol": "ticker",
        "kind": "daily",
        "fields": {f'{prefix}.{factor_name}': {"dtype": "float32"}}
    }
    with open(factor_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=4)

    for date in df.index:
        year_dir = factor_dir / str(date.year)
        year_dir.mkdir(exist_ok=True)
        row = df.loc[date].dropna()
        row.index.name = 'ticker'
        row.name = f'{prefix}.{factor_name}'
        row.to_csv(year_dir / f'{date.strftime("%Y%m%d")}.csv', header=True)

    print(f'[saved] {factor_name} → {factor_dir}  ({len(df)} days)')


# %% [Cell 2] 加载数据

START = r.startdate
END   = r.enddate

close     = load_panel('close',     START, END)
sharesout = load_panel('sharesout', START, END)

assert close.shape[0] == len(r.get_tradays(START, END)), 'dates 长度不一致'
print(f'close     : {close.shape}  NaN%={round(100*close.isna().mean().mean(),2)}')
print(f'sharesout : {sharesout.shape}  NaN%={round(100*sharesout.isna().mean().mean(),2)}')
print(f'date range: {close.index[0].date()} ~ {close.index[-1].date()}')


# %% [Cell 3] Size 因子 = ln(总市值)

mktcap = close * sharesout.replace(0, np.nan)
lncap  = np.log(mktcap.replace(0, np.nan))
size   = winsorize_std(lncap)

print('shape:', size.shape)
print('NaN% :', round(100 * size.isna().mean().mean(), 2))
print(size.iloc[:3, :5])


# %% [Cell 4] 保存 SIZE

save_factor(size, 'SIZE')


# %% [Cell 5] NonlinearSize = Size³ 正交化到 Size
# size 变量直接从 Cell 3 继承，不需要重新加载

def compute_nlsize(size_df):
    cube   = size_df ** 3
    result = size_df.copy() * np.nan

    for date in size_df.index:
        s      = size_df.loc[date].dropna()
        c      = cube.loc[date].dropna()
        common = s.index.intersection(c.index)
        if len(common) < 10:
            continue
        x    = np.column_stack([np.ones(len(common)), s.loc[common].values])
        y    = c.loc[common].values
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        result.loc[date, common] = y - x @ coef

    return winsorize_std(result)

nlsize = compute_nlsize(size)

print('shape:', nlsize.shape)
print('NaN% :', round(100 * nlsize.isna().mean().mean(), 2))
print(nlsize.iloc[:3, :5])


# %% [Cell 6] 保存 SIZENL

save_factor(nlsize, 'SIZENL')
