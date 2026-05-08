# ============================================================
# operators.py  —  FactorNode 算子目录 + 数据字段定义
#
# GA 搜索用算子子集：只选语义明确、在 ETF 场景下稳定的算子
# 数据字段使用 cs_industry_mean 包装，将 A股字段映射到 ETF 层面
# ============================================================

import os
from pathlib import Path

# ── ETF 篮子（与 gen formula.py 保持一致）────────────────────
ETF_BASKET = "@ETF_industry_xyz_filter.basket"

# ── 时序窗口选项 ──────────────────────────────────────────────
WINDOWS_SHORT  = [5, 10, 20]
WINDOWS_MEDIUM = [5, 10, 20, 40, 60]
WINDOWS_ALL    = [5, 10, 20, 40, 60, 120]

# ── float 常数选项 ─────────────────────────────────────────────
FLOAT_CONSTS = [0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]

# ── 数据字段（Terminal nodes）────────────────────────────────
# 每个字段已用 cs_industry_mean 包装为 ETF 层面信号
# 可通过 load_fields_from_operators_file() 动态扩充

_BASE_FIELDS_RAW = [
    "@IntervalFull.close",
    "@IntervalFull.open",
    "@IntervalFull.high",
    "@IntervalFull.low",
    "@IntervalFull.volume",
    "@IntervalFull.amount",
    "@IntervalFull.vwap",
    "@IntervalFull.ret",      # 日收益率
    "@IntervalFull.turn",     # 换手率
]

def _wrap(field: str) -> str:
    return f"cs_industry_mean({field}, {ETF_BASKET})"

DATA_FIELDS = [_wrap(f) for f in _BASE_FIELDS_RAW]


def load_fields_from_operators_file(ops_file: str) -> list:
    """
    从 gen formula.py 生成的 operators_largecache_t1.txt 中
    提取所有 cs_industry_mean(...) 包装的数据字段，
    作为 GA 的 terminal 节点集合（去重、排序）。

    ops_file: operators_largecache_t1.txt 的路径
    """
    p = Path(ops_file)
    if not p.exists():
        print(f"[operators] 找不到 {ops_file}，使用默认字段")
        return DATA_FIELDS

    import re
    pattern = re.compile(r'cs_industry_mean\([^,]+,\s*[^)]+\)(?:,\s*\d+\))?')

    found = set()
    for line in p.read_text().splitlines():
        line = line.strip()
        # 只取最内层的 cs_industry_mean 表达式作为 terminal
        # 例如 ts_diff(cs_industry_mean(@close, @basket), 5) → cs_industry_mean(@close, @basket)
        for m in pattern.finditer(line):
            found.add(m.group(0))

    result = sorted(found)
    print(f"[operators] 从 {ops_file} 加载 {len(result)} 个数据字段")
    return result if result else DATA_FIELDS


# ── 一元时序算子 (unary_ts) ───────────────────────────────────
# 格式: (op_name, window_choices)
# 用法: op(child, window)
TS_UNARY = [
    ('ts_mean',         WINDOWS_ALL),
    ('ts_std',          WINDOWS_ALL),
    ('ts_max',          WINDOWS_ALL),
    ('ts_min',          WINDOWS_ALL),
    ('ts_rank',         WINDOWS_ALL),
    ('ts_sum',          WINDOWS_ALL),
    ('ts_skew',         WINDOWS_MEDIUM),
    ('ts_kurt',         WINDOWS_MEDIUM),
    ('ts_ema',          WINDOWS_ALL),
    ('ts_diff',         WINDOWS_SHORT),
    ('ts_delay',        WINDOWS_SHORT),
    ('ts_slope',        WINDOWS_MEDIUM),
    ('ts_decay',        WINDOWS_MEDIUM),
    ('ts_linear_decay', WINDOWS_MEDIUM),
    ('ts_zscore',       WINDOWS_MEDIUM),
]

# ── 一元截面算子 (unary_cs) ───────────────────────────────────
# 格式: op_name
# 用法: op(child)
CS_UNARY = [
    'cs_rank',
    'cs_zscore',
    'cs_norm',
    'abs',
    'log',
    'sign',
    'power2',
    'power3',
    'inverse',
]

# ── 二元算子（两个数据输入，无窗口）(binary) ──────────────────
# 格式: op_name
# 用法: op(child1, child2)
BINARY = [
    'add',
    'subtract',
    'multiply',
    'divide',
]

# ── 二元时序算子（两个数据输入 + 窗口）(binary_ts) ────────────
# 格式: (op_name, window_choices)
# 用法: op(child1, child2, window)
BINARY_TS = [
    ('ts_corr', WINDOWS_MEDIUM),
    ('ts_beta', WINDOWS_MEDIUM),
    ('ts_ols',  WINDOWS_MEDIUM),
    ('ts_cov',  WINDOWS_MEDIUM),
]

# ── Float 算子（一个数据输入 + float 常数）(float_unary) ──────
# 格式: (op_name, const_choices)
# 用法: op(child, const)
FLOAT_UNARY = [
    ('add_float',      FLOAT_CONSTS),
    ('subtract_float', FLOAT_CONSTS),
    ('multiply_float', FLOAT_CONSTS),
    ('divie_float',    FLOAT_CONSTS),   # FactorNode 拼写
    ('greater_float',  FLOAT_CONSTS),
    ('less_float',     FLOAT_CONSTS),
]

# ── 所有算子类型标签（供随机选择）────────────────────────────
OP_TYPES = ['ts_unary', 'cs_unary', 'binary', 'binary_ts', 'float_unary']

# 各类型权重（调高 ts_unary 和 cs_unary，ETF 时序信号更丰富）
OP_TYPE_WEIGHTS = [0.35, 0.25, 0.15, 0.15, 0.10]
