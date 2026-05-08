# ============================================================
# field_coverage.py  —  LargeCache 字段覆盖率诊断
#
# 功能：
#   1. 扫描 LargeCache 所有可用字段
#   2. 对每个字段抽样 N_SAMPLE 天，统计非NaN覆盖率
#   3. 输出覆盖率表，按覆盖率降序排列
#   4. 自动生成 good_fields.txt（覆盖率 >= COVERAGE_THR 的字段）
#      供 gen formula.py 和 ga_search.py 使用
# ============================================================

import numpy as np
import pandas as pd
from pathlib import Path
import json

LARGECACHE_DIR = '/dfs/dataset/414-1715069392069/data/LargeCache'
r_stk = CacheReader(LARGECACHE_DIR)

# ── 配置 ─────────────────────────────────────────────────────
N_SAMPLE     = 20       # 随机抽样天数（太多会很慢）
COVERAGE_THR = 0.70     # 覆盖率阈值：>= 70% 才入选
REQUIRED_N   = 5760     # 只要 shape 匹配 A股宇宙大小的字段
OUTPUT_FILE  = Path(__file__).parent / 'good_fields.txt'
RESULT_CSV   = Path(__file__).parent / 'field_coverage_result.csv'

ETF_BASKET = "@ETF_industry_xyz_filter.basket"

# ── Step 1: 扫描所有字段 ─────────────────────────────────────
print('扫描 LargeCache 字段...')
import os

fields_info = []   # (subdir, field_name, is_n49)

for subdir in sorted(os.listdir(LARGECACHE_DIR)):
    subdir_path = os.path.join(LARGECACHE_DIR, subdir)
    if not os.path.isdir(subdir_path):
        continue
    for fname in os.listdir(subdir_path):
        if '.N' not in fname:
            continue
        if str(REQUIRED_N) not in fname:
            continue
        base = fname.split('.N')[0]
        if '.' not in base:
            continue
        field = base   # e.g. IntervalFull.close
        is_n49 = '.N49,' in fname
        fields_info.append((subdir, field, is_n49))

# 去重
fields_info = sorted(set(fields_info), key=lambda x: x[1])
all_fields  = [f for _, f, _ in fields_info]
print(f'共找到 {len(all_fields)} 个字段')

# ── Step 2: 抽样日期 ─────────────────────────────────────────
START = r_stk.startdate
END   = r_stk.enddate
all_dates = r_stk.get_tradays(START, END)

import random
random.seed(42)
sample_dates = sorted(random.sample(list(all_dates), min(N_SAMPLE, len(all_dates))))
print(f'抽样 {len(sample_dates)} 天: {sample_dates[:3]} ... {sample_dates[-3:]}')

# ── Step 3: 逐字段统计覆盖率 ─────────────────────────────────
print('\n开始计算覆盖率...')
records = []

for i, (subdir, field, is_n49) in enumerate(fields_info):
    # 去掉重复字段（不同 subdir 但同名）
    # 直接用字段名读，CacheReader 会自动找路径
    cache_field = f'{subdir}.{field}' if '.' not in field.split('/')[0] else field

    nan_rates   = []
    zero_rates  = []
    total_valid = 0

    try:
        arrays = r_stk.get_raw_data(cache_field, sample_dates[0], sample_dates[-1])
        dates_got = r_stk.get_tradays(sample_dates[0], sample_dates[-1])

        # 只取抽样日期
        date_idx = {d: i for i, d in enumerate(dates_got)}
        for sd in sample_dates:
            if sd not in date_idx:
                continue
            arr = np.asarray(arrays[date_idx[sd]], dtype=float)
            if len(arr) == 0:
                continue
            nan_rate  = np.isnan(arr).mean()
            zero_rate = (arr == 0).mean()
            nan_rates.append(nan_rate)
            zero_rates.append(zero_rate)
            total_valid += 1

    except Exception as e:
        records.append({
            'field':       cache_field,
            'subdir':      subdir,
            'is_n49':      is_n49,
            'coverage':    0.0,
            'zero_rate':   0.0,
            'n_days':      0,
            'status':      f'error: {str(e)[:60]}'
        })
        if (i + 1) % 20 == 0:
            print(f'  [{i+1}/{len(fields_info)}] {cache_field}: ERROR')
        continue

    if not nan_rates:
        coverage = 0.0
        zero_rate = 0.0
    else:
        coverage  = 1.0 - np.mean(nan_rates)
        zero_rate = np.mean(zero_rates)

    records.append({
        'field':     cache_field,
        'subdir':    subdir,
        'is_n49':    is_n49,
        'coverage':  round(coverage, 4),
        'zero_rate': round(zero_rate, 4),
        'n_days':    total_valid,
        'status':    'ok'
    })

    if (i + 1) % 20 == 0:
        print(f'  [{i+1}/{len(fields_info)}] {cache_field}: coverage={coverage:.2%}')

# ── Step 4: 汇总 & 输出 ───────────────────────────────────────
df = pd.DataFrame(records).sort_values('coverage', ascending=False)
df.to_csv(RESULT_CSV, index=False)
print(f'\n覆盖率结果已保存: {RESULT_CSV}')

# ── Step 5: 展示分布 ──────────────────────────────────────────
print('\n覆盖率分布:')
bins = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
labels = ['<30%', '30-50%', '50-70%', '70-80%', '80-90%', '90-95%', '>=95%']
df['cov_bin'] = pd.cut(df['coverage'], bins=bins, labels=labels, right=False)
print(df['cov_bin'].value_counts().sort_index().to_string())

print(f'\n覆盖率 >= {COVERAGE_THR:.0%} 的字段数: {(df["coverage"] >= COVERAGE_THR).sum()}')
print(f'覆盖率 <  {COVERAGE_THR:.0%} 的字段数: {(df["coverage"] < COVERAGE_THR).sum()}')

# ── Step 6: 生成 good_fields.txt ─────────────────────────────
good = df[df['coverage'] >= COVERAGE_THR].copy()

# 额外过滤：zero_rate > 95% 的字段意义不大（全是0）
before = len(good)
good = good[good['zero_rate'] < 0.95]
print(f'\n剔除 zero_rate>=95% 的字段: {before - len(good)} 个')

# 包装为 FactorNode 格式
def wrap(row) -> str:
    field_str = f"@{row['field']}"
    base = f"cs_industry_mean({field_str}, {ETF_BASKET})"
    if row['is_n49']:
        return f"ts_mean({base}, 49)"
    return base

good['wrapped'] = good.apply(wrap, axis=1)

with open(OUTPUT_FILE, 'w') as f:
    for w in good['wrapped']:
        f.write(w + '\n')

print(f'\n✅ good_fields.txt 已生成: {OUTPUT_FILE}')
print(f'   共 {len(good)} 个字段，可直接用于 GA 搜索')

# ── Step 7: 打印 Top / Bottom ─────────────────────────────────
print('\nTop 20 覆盖率最高:')
print(df[['field', 'coverage', 'zero_rate', 'is_n49']].head(20).to_string(index=False))

print('\nBottom 20 覆盖率最低（有数据的）:')
bottom = df[df['n_days'] > 0].tail(20)
print(bottom[['field', 'coverage', 'zero_rate', 'is_n49']].to_string(index=False))
