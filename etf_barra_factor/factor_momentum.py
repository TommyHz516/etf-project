# %% [Cell 1] 工具函数（与 factor_size.py 相同，粘一次复用）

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
        row.name = factor_name
        row.to_csv(year_dir / f'{date.strftime("%Y%m%d")}.csv', header=True)

    print(f'[saved] {factor_name} → {factor_dir}  ({len(df)} days)')


# %% [Cell 2] 加载收益率数据

# CNE5 Momentum (RSTR) 参数
T        = 504   # 回望窗口（交易日）≈ 24 个月
LAG      = 21    # 跳过最近 LAG 天（短期反转修正）≈ 1 个月
HALFLIFE = 126   # 指数半衰期（交易日）≈ 6 个月

START = r.startdate
END   = r.enddate

all_dates = r.get_tradays(START, END)
returns   = load_panel('returns', START, END)

# 检查数据长度与日期是否对齐
assert returns.shape[0] == len(all_dates), f'日期不一致: {returns.shape[0]} vs {len(all_dates)}'

print(f'returns  : {returns.shape}  NaN%={round(100*returns.isna().mean().mean(),2)}')
print(f'date range: {returns.index[0].date()} ~ {returns.index[-1].date()}')
print(f'预热期需要 T+LAG={T+LAG} 个交易日')
print(f'实际可输出因子天数: {max(0, len(all_dates) - T - LAG)}')


# %% [Cell 3] 计算 RSTR Momentum

def compute_rstr(ret_df, T=504, lag=21, half_life=126):
    """
    RSTR（Relative Strength）= 指数加权累计对数收益率

    对日期 t：
        RSTR_t = Σ_{k=lag+1}^{lag+T} w_k * ln(1 + r_{t-k})
        w_k = 0.5^((k-1)/half_life)，归一化后使用

    窗口 [t-lag-T, t-lag-1] 共 T 个交易日，最近的权重最大。
    前 lag+T 个日期因数据不足输出 NaN。
    """
    log_ret = np.log1p(ret_df.values.astype(float))  # (n_days, n_etf)
    n_days, n_etf = log_ret.shape

    # 预计算窗口内每个位置的权重
    # j=0 → 最旧 (t-lag-T), j=T-1 → 最新 (t-lag-1)
    # 对应 k = lag+T-j，权重 w_k = 0.5^((k-1)/half_life)
    j   = np.arange(T, dtype=float)
    w_j = 0.5 ** ((lag + T - j - 1) / half_life)
    w_j /= w_j.sum()                              # 归一化, shape (T,)

    result = np.full((n_days, n_etf), np.nan)
    for i in range(lag + T, n_days):
        window     = log_ret[i - lag - T : i - lag]  # (T, n_etf)
        result[i]  = w_j @ window                     # (T,) @ (T, n_etf) → (n_etf,)

    return pd.DataFrame(result, index=ret_df.index, columns=ret_df.columns)


rstr = compute_rstr(returns, T=T, lag=LAG, half_life=HALFLIFE)
mom  = winsorize_std(rstr)

print('shape:', mom.shape)
print('NaN% :', round(100 * mom.isna().mean().mean(), 2))
print(mom.dropna(how='all').iloc[:3, :5])   # 跳过预热期的 NaN 行再展示


# %% [Cell 4] 保存 MOMENTUM

# 只保存已有足够回望期的日期（即 rstr 非全 NaN 的行）
mom_out = mom.loc[rstr.notna().any(axis=1)]
save_factor(mom_out, 'MOMENTUM')
