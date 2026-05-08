# %% [Cell 1] 初始化

import numpy as np
import pandas as pd
import json
from pathlib import Path

LARGECACHE_DIR = '/dfs/dataset/414-1715069392069/data/LargeCache'
ETF_CACHE_DIR  = '/dfs/dataset/31-1772692466690/data/data_etf/datacache/commoncache'

r_stk = CacheReader(LARGECACHE_DIR)
r_etf = CacheReader(ETF_CACHE_DIR)

BARRA_DIR = Path('/dfs/data/etf/barra')
BARRA_DIR.mkdir(parents=True, exist_ok=True)
PREFIX = 'ETF_CNE5'

N_STK    = 5760
N_ETF    = 1744
STK_UIDS = list(r_stk.uids)[:N_STK]
ETF_UIDS = list(r_etf.uids)[:N_ETF]

print(f'A股宇宙大小: {N_STK}  (实际codes: {len(list(r_stk.uids))})')
print(f'ETF宇宙大小: {N_ETF}  (实际codes: {len(list(r_etf.uids))})')
print(f'A股代码示例: {STK_UIDS[:5]}')
print(f'ETF代码示例: {ETF_UIDS[:5]}')
print('权重文件ETF代码格式示例: 159601.SZ')
print('r_etf.uids格式示例:', ETF_UIDS[:5])


# %% [Cell 2] 验证 CNE5D_RISK 字段可以正常读取

sample = r_stk.get_raw_data('CNE5D_RISK.SIZE', r_stk.startdate, r_stk.startdate)
print(type(sample), len(sample))
print(type(sample[0]))
print(sample[0].shape, sample[0].dtype)
print('SIZE 前5值:', sample[0][:5])


# %% [Cell 3] 工具函数

def load_stk_factor(field, start, end):
    """从 LargeCache 读取 A股因子暴露 → (date × stock) DataFrame"""
    dates  = r_stk.get_tradays(start, end)
    arrays = r_stk.get_raw_data(field, start, end)
    n      = min(len(dates), len(arrays))
    mat    = np.stack([np.asarray(a, dtype=float) for a in arrays[:n]])
    idx    = pd.to_datetime([str(d) for d in dates[:n]], format='%Y%m%d')
    cols   = STK_UIDS[:mat.shape[1]]
    return pd.DataFrame(mat, index=idx, columns=cols)


def save_factor(df, factor_name, prefix=PREFIX, out_dir=BARRA_DIR):
    """保存为 CSV，按年份分目录。config.json 的 field key = factor_name（不带前缀）"""
    factor_dir = Path(out_dir) / f'{prefix}.{factor_name}'
    factor_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "separator": ",",
        "symbol": "ticker",
        "kind": "daily",
        "fields": {factor_name: {"dtype": "float32"}}   # ← 只用裸字段名，不带 prefix
    }
    with open(factor_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=4)

    for date in df.index:
        year_dir = factor_dir / str(date.year)
        year_dir.mkdir(exist_ok=True)
        row = df.loc[date].dropna()
        row.index.name = 'ticker'
        row.name = factor_name   # CSV 表头也只用裸字段名
        row.to_csv(year_dir / f'{date.strftime("%Y%m%d")}.csv', header=True)

    print(f'[saved] {factor_name} → {factor_dir}  ({len(df)} days)')


# %% [Cell 4] 加载 ETF 成分股权重

WEIGHT_DIR = Path('/dfs/share-read-write/liuyibo/20260331/data/etf_weight')

USE_DUMMY_WEIGHTS = False
DUMMY_N_ETF  = 5
DUMMY_N_STK  = 50

def _make_dummy_weights() -> pd.DataFrame:
    etfs = ETF_UIDS[:DUMMY_N_ETF]
    stks = STK_UIDS[:DUMMY_N_STK]
    return pd.DataFrame(1.0 / DUMMY_N_STK, index=etfs, columns=stks)

_dummy_w = _make_dummy_weights()

def load_weights_for_date(date: pd.Timestamp) -> pd.DataFrame:
    if USE_DUMMY_WEIGHTS:
        return _dummy_w

    date_str = date.strftime('%Y%m%d')
    fpath = WEIGHT_DIR / str(date.year) / f'{date_str}.csv'
    if not fpath.exists():
        return pd.DataFrame()

    raw = pd.read_csv(fpath, usecols=['etf_symbol', 'stock_symbol', 'weight'])
    raw['weight'] /= 100.0
    pivot = raw.pivot_table(
        index='etf_symbol', columns='stock_symbol',
        values='weight', aggfunc='sum'
    ).fillna(0.0)
    return pivot


# %% [Cell 5] 核心计算：ETF因子暴露 = Σ(w_i × 成分股因子暴露_i)

CNE5_FACTORS = [
    'CNE5D_RISK.SIZE',
    'CNE5D_RISK.SIZENL',
    'CNE5D_RISK.MOMENTUM',
    'CNE5D_RISK.BETA',
    'CNE5D_RISK.HBETA',
    'CNE5D_RISK.PBETA',
    'CNE5D_RISK.RESVOL',
    'CNE5D_RISK.LIQUIDTY',
    'CNE5D_RISK.BTOP',
    'CNE5D_RISK.EARNYILD',
    'CNE5D_RISK.GROWTH',
    'CNE5D_RISK.LEVERAGE',
    'CNE5D_RISK.COUNTRY',
    # 'CNE5D_RISK.IND',     # 行业标签（整数），单独处理
    # 'CNE5D_RISK.SRISK',   # 特异风险，不是暴露，暂不加权
    # 'CNE5D_RISK.TRISK',   # 总风险，同上
]

START = r_stk.startdate
END   = r_stk.enddate
dates = pd.to_datetime(
    [str(d) for d in r_stk.get_tradays(START, END)], format='%Y%m%d'
)

print(f'计算区间: {dates[0].date()} ~ {dates[-1].date()}  ({len(dates)} 天)')
print(f'因子数量: {len(CNE5_FACTORS)}')


def compute_etf_exposures(factor_field: str) -> pd.DataFrame:
    """
    对单个因子字段，计算所有 ETF 的加权暴露。
    返回 (date × etf) DataFrame。
    """
    stk_expo = load_stk_factor(factor_field, START, END)  # (date × stk)

    result = pd.DataFrame(index=stk_expo.index, columns=ETF_UIDS, dtype=float)
    result[:] = np.nan

    for date in stk_expo.index:
        try:
            w_df = load_weights_for_date(date)
        except NotImplementedError:
            break

        if w_df.empty:
            continue

        stk_row    = stk_expo.loc[date]
        common_stk = w_df.columns.intersection(stk_row.dropna().index)

        if len(common_stk) == 0:
            continue

        w_sub    = w_df[common_stk].values             # (n_etf, n_stk)
        e_sub    = stk_row.loc[common_stk].values      # (n_stk,)
        etf_expo = w_sub @ e_sub                       # (n_etf,)

        w_sum = w_sub.sum(axis=1)
        valid = w_sum > 0
        etf_expo[valid]  /= w_sum[valid]
        etf_expo[~valid]  = np.nan

        result.loc[date, w_df.index] = etf_expo
        result.loc[date] = result.loc[date].fillna(0)

    return result


# %% [Cell 6] 运行并保存 CNE5 所有因子

for field in CNE5_FACTORS:
    factor_name = field.split('.')[-1]   # 'CNE5D_RISK.SIZE' → 'SIZE'
    print(f'\n计算 {factor_name} ...')
    expo_df = compute_etf_exposures(field)
    save_factor(expo_df, factor_name, prefix='ETF_CNE5')

print(f'\nCNE5 全部完成，输出目录: {BARRA_DIR}')


# %% [Cell 7] CNE6_EXP_1d 因子列表
#
# 来自 LargeCache/CNE6_EXP_1d/ 目录，字段格式：CNE6_EXP_1d.XXX
# 与 CNE5 的差异：
#   新增：ANALSENTI / DIVYILD / EARNQLTY / EARNVAR / INDMOM
#         INVSQLTY / LTREVRSL / MIDCAP / PROFIT / SEASON / STREVRSL
#   同名但更新：BETA / BTOP / EARNYILD / GROWTH / LEVERAGE
#               LIQUIDTY / MOMENTUM / RESVOL / SIZE

CNE6_FACTORS = [
    'CNE6_EXP_1d.ANALSENTI',
    'CNE6_EXP_1d.BETA',
    'CNE6_EXP_1d.BTOP',
    'CNE6_EXP_1d.DIVYILD',
    'CNE6_EXP_1d.EARNQLTY',
    'CNE6_EXP_1d.EARNVAR',
    'CNE6_EXP_1d.EARNYILD',
    'CNE6_EXP_1d.GROWTH',
    'CNE6_EXP_1d.INDMOM',
    'CNE6_EXP_1d.INVSQLTY',
    'CNE6_EXP_1d.LEVERAGE',
    'CNE6_EXP_1d.LIQUIDTY',
    'CNE6_EXP_1d.LTREVRSL',
    'CNE6_EXP_1d.MIDCAP',
    'CNE6_EXP_1d.MOMENTUM',
    'CNE6_EXP_1d.PROFIT',
    'CNE6_EXP_1d.RESVOL',
    'CNE6_EXP_1d.SEASON',
    'CNE6_EXP_1d.SIZE',
    'CNE6_EXP_1d.STREVRSL',
]

print(f'CNE6 因子数量: {len(CNE6_FACTORS)}')

# ── 诊断：确认 CNE6_EXP_1d 字段的实际情况 ──────────────────────
print('\n=== CNE6 字段诊断 ===')

# 1. r_stk 的日期范围
print(f'r_stk.startdate = {r_stk.startdate}')
print(f'r_stk.enddate   = {r_stk.enddate}')

# 2. 用 r_stk 的 startdate 读一天
sample6 = r_stk.get_raw_data('CNE6_EXP_1d.SIZE', r_stk.startdate, r_stk.startdate)
arr = np.asarray(sample6[0], dtype=float)
print(f'\nCNE6_EXP_1d.SIZE @ startdate:')
print(f'  shape = {arr.shape}')
print(f'  dtype = {arr.dtype}')
print(f'  前20值 = {arr[:20]}')
print(f'  非nan数量 = {np.sum(~np.isnan(arr))} / {len(arr)}')
print(f'  非零非nan数量 = {np.sum((~np.isnan(arr)) & (arr != 0))} / {len(arr)}')

# 3. 找第一个有数据的天：从近期往前扫，CNE6 必然比 CNE5 晚
print('\n从近期向前扫描，找 CNE6 第一个有数据的天:')
all_dates = r_stk.get_tradays(r_stk.startdate, r_stk.enddate)

# 从近期锚点往前扫，找 CNE6 实际起始日
# get_raw_data 对无数据日期返回空列表，需要判断 len > 0
def _probe_cne6(date_int) -> int:
    """返回该日期的非nan数量；日期不存在或无数据返回 -1"""
    try:
        res = r_stk.get_raw_data('CNE6_EXP_1d.SIZE', date_int, date_int)
        if len(res) == 0:
            return -1
        arr = np.asarray(res[0], dtype=float)
        return int(np.sum(~np.isnan(arr)))
    except Exception:
        return -1

print('近期锚点扫描:')
for anchor in [20240103, 20230103, 20220103, 20210104, 20200102, 20190102]:
    n = _probe_cne6(anchor)
    status = f'非nan={n}' if n >= 0 else '无数据(空列表)'
    print(f'  {anchor}: {status}')

# 在已知有数据(2023)和无数据(2022)之间，按年份精确定位起始年
print('\n按年份精确定位 CNE6 起始年:')
cne6_start_year = None
for year in range(2023, 2019, -1):
    anchor = int(f'{year}0103')
    n = _probe_cne6(anchor)
    print(f'  {anchor}: {"非nan="+str(n) if n >= 0 else "无数据"}')
    if n > 0:
        cne6_start_year = year

# 在 cne6_start_year 年内找精确的第一天
if cne6_start_year:
    all_dates_arr = r_stk.get_tradays(r_stk.startdate, r_stk.enddate)
    year_dates = [d for d in all_dates_arr if str(d).startswith(str(cne6_start_year))]
    cne6_start = None
    for d in year_dates:
        n = _probe_cne6(d)
        if n > 0:
            cne6_start = d
            print(f'\nCNE6 精确起始日: {d}，非nan={n}')
            break
else:
    cne6_start = 20230103
    print('未能精确定位，默认使用 20230103')

# 4. 对比 CNE5D_RISK.SIZE 同一天，确认 r_stk 本身没问题
sample5 = r_stk.get_raw_data('CNE5D_RISK.SIZE', r_stk.startdate, r_stk.startdate)
arr5 = np.asarray(sample5[0], dtype=float)
print(f'\n对比 CNE5D_RISK.SIZE @ startdate:')
print(f'  非nan数量 = {np.sum(~np.isnan(arr5))} / {len(arr5)}')
print(f'  前5值 = {arr5[:5]}')

# 5. 如果 CNE6 有单独的 CacheReader 路径，试试直接列目录
import os
cne6_dir = Path(LARGECACHE_DIR) / 'CNE6_EXP_1d'
print(f'\nCNE6_EXP_1d 目录是否存在: {cne6_dir.exists()}')
if cne6_dir.exists():
    files = sorted(cne6_dir.iterdir())
    print(f'  目录内容 (前10): {[f.name for f in files[:10]]}')
    # 看 SIZE 文件的第一条记录
    size_files = sorted((cne6_dir / 'SIZE').iterdir()) if (cne6_dir / 'SIZE').exists() else []
    if size_files:
        print(f'  SIZE 子目录文件数: {len(size_files)}, 第一个: {size_files[0].name}')


# %% [Cell 8] 运行并保存 CNE6 所有因子
#
# CNE6 数据起始日晚于 CNE5（CNE5 从 2006 年，CNE6 从 cne6_start）
# compute_etf_exposures_cne6 用 cne6_start 而非 r_stk.startdate

def compute_etf_exposures_cne6(factor_field: str) -> pd.DataFrame:
    """CNE6 专用：用 cne6_start 作为起始日，其余逻辑与 compute_etf_exposures 完全相同"""
    stk_expo = load_stk_factor(factor_field, cne6_start, END)  # ← 只从有数据的日期开始

    result = pd.DataFrame(index=stk_expo.index, columns=ETF_UIDS, dtype=float)
    result[:] = np.nan

    for date in stk_expo.index:
        try:
            w_df = load_weights_for_date(date)
        except NotImplementedError:
            break

        if w_df.empty:
            continue

        stk_row    = stk_expo.loc[date]
        common_stk = w_df.columns.intersection(stk_row.dropna().index)

        if len(common_stk) == 0:
            continue

        w_sub    = w_df[common_stk].values
        e_sub    = stk_row.loc[common_stk].values
        etf_expo = w_sub @ e_sub

        w_sum = w_sub.sum(axis=1)
        valid = w_sum > 0
        etf_expo[valid]  /= w_sum[valid]
        etf_expo[~valid]  = np.nan

        result.loc[date, w_df.index] = etf_expo
        result.loc[date] = result.loc[date].fillna(0)

    return result


print(f'CNE6 计算区间: {cne6_start} ~ {END}')

for field in CNE6_FACTORS:
    factor_name = field.split('.')[-1]   # 'CNE6_EXP_1d.SIZE' → 'SIZE'
    print(f'\n计算 CNE6 {factor_name} ...')
    expo_df = compute_etf_exposures_cne6(field)
    save_factor(expo_df, factor_name, prefix='ETF_CNE6')

print(f'\nCNE6 全部完成，输出目录: {BARRA_DIR}')
print('\n所有因子输出汇总:')
print(f'  ETF_CNE5.*  {len(CNE5_FACTORS)} 个因子')
print(f'  ETF_CNE6.*  {len(CNE6_FACTORS)} 个因子')


# %% [Cell 探测] 搜索 r_etf 里的 return / status 相关字段

keywords = ['return', 'ret', 'close', 'status', 'tradable', 'active', 'estu', 'trade', 'cap', 'aum', 'asset']

try:
    all_fields = list(r_etf.fields)
    print(f'r_etf 共 {len(all_fields)} 个字段\n')
    for kw in keywords:
        matched = [f for f in all_fields if kw.lower() in f.lower()]
        if matched:
            print(f'  [{kw}] → {matched}')
except AttributeError:
    # fields 属性不存在，用探测法：直接尝试读几个常见名称
    print('r_etf.fields 不可用，改用探测法\n')
    candidates = [
        'returns', 'ret', 'daily_ret', 'close_ret', 'pct_chg',
        'return', 'dailyReturn', 'closeReturn',
        'status', 'tradable', 'trade_status', 'etf_status', 'is_tradable',
        'cap', 'aum', 'totalasset', 'nav', 'total_asset',
    ]
    d = r_etf.startdate
    for name in candidates:
        try:
            res = r_etf.get_raw_data(name, d, d)
            if len(res) > 0:
                arr = np.asarray(res[0], dtype=float)
                n_valid = int(np.sum(~np.isnan(arr)))
                print(f'  ✅ {name:20s}  shape={arr.shape}  非nan={n_valid}  前3值={arr[:3]}')
        except Exception as e:
            pass   # 字段不存在，跳过


# %% [Cell 9] 修复所有 config.json：field key 只保留 . 后面的裸字段名
#
# 问题：之前 save_factor 写的 config.json 里 field key 是 "ETF_CNE6.EARNVAR"
# 正确：应该是 "EARNVAR"（dmgrcommon 用 Module id 注册，不需要前缀）
# 本 Cell 扫描 BARRA_DIR 下所有 config.json，发现带 . 的 key 就修正

fixed = 0
skipped = 0

for config_path in sorted(BARRA_DIR.rglob('config.json')):
    with open(config_path, 'r') as f:
        cfg = json.load(f)

    fields = cfg.get('fields', {})
    new_fields = {}
    changed = False

    for key, val in fields.items():
        if '.' in key:
            new_key = key.split('.')[-1]   # "ETF_CNE6.EARNVAR" → "EARNVAR"
            new_fields[new_key] = val
            changed = True
        else:
            new_fields[key] = val

    if changed:
        cfg['fields'] = new_fields
        with open(config_path, 'w') as f:
            json.dump(cfg, f, indent=4)
        print(f'[fixed]   {config_path.parent.name}/config.json  {list(fields.keys())} → {list(new_fields.keys())}')
        fixed += 1
    else:
        skipped += 1

print(f'\n完成：修复 {fixed} 个，已正确跳过 {skipped} 个')
