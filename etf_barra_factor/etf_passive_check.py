# ============================================================
# etf_passive_check.py  —  ETF 主/被动属性诊断
#
# 核心逻辑：
#   被动 ETF：每日权重变化 ≈ 0（价格漂移），季度调仓日才有跳跃
#   主动 ETF：每日换手率高且随机
#
# 输出三张表：
#   1. 每只 ETF 的换手率分布（median/p95/max）
#   2. 成分股数量稳定性
#   3. 因子暴露自相关（被动 ETF > 0.99 / 主动 ETF < 0.95）
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path

WEIGHT_DIR = Path('/dfs/share-read-write/liuyibo/20260331/data/etf_weight')
BARRA_DIR  = Path('/dfs/data/etf/barra')

# 抽样诊断：取最近 N_DAYS 个交易日（不用全跑）
ETF_CACHE_DIR = '/dfs/dataset/31-1772692466690/data/data_etf/datacache/commoncache'
r_etf = CacheReader(ETF_CACHE_DIR)

N_DAYS   = 120    # 最近约半年权重数据
TURN_THR = 0.02   # 日换手率阈值：>2% 算"活跃调仓日"

# ── 1. 收集权重文件 ──────────────────────────────────────────
all_dates = sorted([
    pd.to_datetime(f.stem, format='%Y%m%d')
    for year_dir in sorted(WEIGHT_DIR.iterdir()) if year_dir.is_dir()
    for f in sorted(year_dir.glob('*.csv'))
])
sample_dates = all_dates[-N_DAYS:]
print(f'诊断区间: {sample_dates[0].date()} ~ {sample_dates[-1].date()}  ({len(sample_dates)} 天)')


def load_w(date: pd.Timestamp) -> pd.DataFrame:
    fpath = WEIGHT_DIR / str(date.year) / f'{date.strftime("%Y%m%d")}.csv'
    if not fpath.exists():
        return pd.DataFrame()
    raw = pd.read_csv(fpath, usecols=['etf_symbol', 'stock_symbol', 'weight'])
    raw['weight'] /= 100.0
    return raw.pivot_table(
        index='etf_symbol', columns='stock_symbol',
        values='weight', aggfunc='sum'
    ).fillna(0.0)


# ── 2. 计算日换手率 & 成分股数 ───────────────────────────────
# 换手率定义：Σ|w_t - w_{t-1}| / 2  （买入+卖出的单边）
turnover_records = []    # (date, etf, turnover)
n_stk_records    = []    # (date, etf, n_stocks)

prev_w = None
for date in sample_dates:
    curr_w = load_w(date)
    if curr_w.empty:
        prev_w = None
        continue

    # 成分股数（权重>0.1%的股票）
    for etf in curr_w.index:
        n = (curr_w.loc[etf] > 0.001).sum()
        n_stk_records.append({'date': date, 'etf': etf, 'n_stocks': n})

    if prev_w is not None:
        # 对齐
        all_stk = curr_w.columns.union(prev_w.columns)
        c = curr_w.reindex(columns=all_stk, fill_value=0.0)
        p = prev_w.reindex(columns=all_stk, fill_value=0.0)
        common_etf = c.index.intersection(p.index)
        if len(common_etf) > 0:
            diff = (c.loc[common_etf] - p.loc[common_etf]).abs().sum(axis=1) / 2.0
            for etf, to in diff.items():
                turnover_records.append({'date': date, 'etf': etf, 'turnover': to})

    prev_w = curr_w
    if date.day == 1:
        print(f'  {date.date()}  ETF数={len(curr_w)}')

turn_df  = pd.DataFrame(turnover_records)
nstk_df  = pd.DataFrame(n_stk_records)
print(f'\n换手率记录: {len(turn_df)}  成分股记录: {len(nstk_df)}')


# ── 3. 换手率分布（按 ETF 汇总）───────────────────────────────
if not turn_df.empty:
    stats = turn_df.groupby('etf')['turnover'].agg(
        median='median',
        p95=lambda x: x.quantile(0.95),
        active_days=lambda x: (x > TURN_THR).sum(),
        total_days='count',
    )
    stats['active_rate'] = stats['active_days'] / stats['total_days']

    # 分类
    stats['type'] = '被动'
    stats.loc[stats['active_rate'] > 0.3, 'type'] = '主动/增强'
    stats.loc[(stats['active_rate'] > 0.1) & (stats['type'] == '被动'), 'type'] = '疑似增强'

    print('\n' + '='*60)
    print('换手率诊断（按 ETF）')
    print('='*60)
    print(stats.sort_values('active_rate', ascending=False).to_string())

    type_summary = stats['type'].value_counts()
    print(f'\n汇总: {type_summary.to_dict()}')
    print(f'主动/增强 ETF 占比: {(stats["type"] != "被动").mean():.1%}')


# ── 4. 成分股数稳定性 ─────────────────────────────────────────
if not nstk_df.empty:
    nstk_stats = nstk_df.groupby('etf')['n_stocks'].agg(
        mean='mean', std='std', min='min', max='max'
    )
    nstk_stats['cv'] = nstk_stats['std'] / nstk_stats['mean'].clip(lower=1)
    print('\n' + '='*60)
    print('成分股数稳定性（前20，按变动系数降序）')
    print('='*60)
    print(nstk_stats.sort_values('cv', ascending=False).head(20).to_string())


# ── 5. 因子暴露自相关（被动 >0.99，主动 <0.95）─────────────────
print('\n' + '='*60)
print('因子暴露日自相关（BTOP 为例）')
print('='*60)

factor_dir = BARRA_DIR / 'ETF_CNE5.BTOP'
btop_rows = []
for year_dir in sorted(factor_dir.iterdir()):
    if not year_dir.is_dir(): continue
    for csv_file in sorted(year_dir.glob('*.csv')):
        date = pd.to_datetime(csv_file.stem, format='%Y%m%d')
        if date < sample_dates[0]: continue
        s = pd.read_csv(csv_file, index_col=0).iloc[:, 0]
        s.name = date
        btop_rows.append(s)

if btop_rows:
    btop_panel = pd.DataFrame(btop_rows).sort_index()
    # 每只 ETF 的 lag-1 自相关
    autocorr = btop_panel.apply(lambda col: col.dropna().autocorr(lag=1))
    autocorr = autocorr.dropna().sort_values()
    print(f'自相关 中位数={autocorr.median():.4f}  '
          f'p5={autocorr.quantile(0.05):.4f}  '
          f'p95={autocorr.quantile(0.95):.4f}')
    low_ac = autocorr[autocorr < 0.95]
    if len(low_ac) > 0:
        print(f'\n自相关 <0.95 的 ETF（可能主动调仓，共 {len(low_ac)} 只）:')
        print(low_ac.to_string())
    else:
        print('所有 ETF 自相关 ≥ 0.95，因子暴露稳定（符合被动特征）')
else:
    print('BTOP 因子目录为空，请先跑 factor_etf_from_stocks.py')


# ── 6. 典型换手率时间序列（选几只 ETF 看季度调仓节奏）────────────
if not turn_df.empty:
    print('\n' + '='*60)
    print('典型 ETF 换手率时序（随机选 5 只被动 ETF）')
    print('='*60)
    passive_etfs = stats[stats['type'] == '被动'].index.tolist()
    sample_etfs  = passive_etfs[:5] if len(passive_etfs) >= 5 else passive_etfs
    for etf in sample_etfs:
        sub = turn_df[turn_df['etf'] == etf].set_index('date')['turnover']
        peak_dates = sub[sub > TURN_THR].index.strftime('%Y%m%d').tolist()
        print(f'  {etf}: median={sub.median():.4f}  调仓峰值日={peak_dates[:6]}')
