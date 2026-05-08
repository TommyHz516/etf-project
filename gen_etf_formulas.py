# coding=utf-8
"""
生成适合 ETF 行业轮动的 formula 列表
核心逻辑：先在股票层面计算信号，再做 liquidity 加权行业聚合
格式：cs_industry_mean(signal*@liquidity,basket) / cs_industry_mean(@liquidity,basket)
"""

BASKET = "@ETF_industry_xyz_filter.basket"
LIQ    = "@liquidity"
OUTPUT = "etf_formulas.txt"

def agg(signal):
    """liquidity 加权行业聚合"""
    return f"cs_industry_mean({signal}*{LIQ},{BASKET})/cs_industry_mean({LIQ},{BASKET})"

def agg_plain(signal):
    """等权聚合（对 rank 类信号用）"""
    return f"cs_industry_mean({signal},{BASKET})"

formulas = set()

# ===== 窗口参数 =====
SHORT  = [3, 5, 10]
MID    = [10, 20, 40]
LONG   = [20, 40, 60, 120]
ALL_W  = [3, 5, 10, 20, 40, 60, 120]

DELAY_PAIRS = [
    (1, 6), (1, 11), (1, 21), (1, 41), (1, 61),
    (2, 11), (2, 21), (5, 21), (5, 41), (5, 61),
    (10, 41), (10, 61), (20, 61), (20, 121),
]

# ===== 1. 纯价格动量 =====
# ret(d1, d2) = close[t-d1] / close[t-d2] - 1
for d1, d2 in DELAY_PAIRS:
    sig = f"(ts_delay(@close,{d1})/ts_delay(@close,{d2})-1)"
    formulas.add(agg(sig))
    formulas.add(agg(f"-1*{sig}"))           # 反转
    # rank 再聚合
    for w in [20, 40, 60]:
        formulas.add(agg_plain(f"ts_rank({sig},{w})"))
        formulas.add(agg_plain(f"-1*ts_rank({sig},{w})"))

# ===== 2. 均线偏离 close/ma - 1 =====
for w in ALL_W:
    sig = f"(@close/ts_mean(@close,{w})-1)"
    formulas.add(agg(sig))
    formulas.add(agg(f"-1*{sig}"))
    formulas.add(agg_plain(f"ts_rank({sig},{w})"))
    formulas.add(agg_plain(f"-1*ts_rank({sig},{w})"))

# ===== 3. 均线斜率 / 趋势 =====
for w in ALL_W:
    formulas.add(agg(f"ts_slope(ts_mean(@close,5),{w})"))
    formulas.add(agg(f"-1*ts_slope(ts_mean(@close,5),{w})"))
    formulas.add(agg(f"ts_slope(@close,{w})"))
    formulas.add(agg(f"-1*ts_slope(@close,{w})"))

# ===== 4. 双均线差（MACD 类）=====
for ws, wl in [(5,20),(5,40),(10,40),(10,60),(20,60),(20,120)]:
    sig = f"(ts_mean(@close,{ws})/ts_mean(@close,{wl})-1)"
    formulas.add(agg(sig))
    formulas.add(agg(f"-1*{sig}"))
    formulas.add(agg_plain(f"ts_rank({sig},{wl})"))

# ===== 5. 波动率（低波动溢价 / 高波动反转）=====
for w in ALL_W:
    sig_vol = f"ts_std(@close/ts_delay(@close,1)-1,{w})"
    formulas.add(agg(sig_vol))           # 高波动
    formulas.add(agg(f"-1*{sig_vol}"))   # 低波动
    formulas.add(agg_plain(f"ts_rank({sig_vol},{w})"))
    formulas.add(agg_plain(f"-1*ts_rank({sig_vol},{w})"))

# ===== 6. 量价信号 =====
for w in ALL_W:
    # 成交量动量
    formulas.add(agg(f"ts_rank(@volume,{w})"))
    formulas.add(agg(f"-1*ts_rank(@volume,{w})"))
    # 量价共振：价格 rank × 量 rank
    formulas.add(agg_plain(
        f"ts_rank(@close/ts_delay(@close,1)-1,{w})*ts_rank(@volume,{w})"
    ))
    # 量能消退：价格涨但量缩
    formulas.add(agg_plain(
        f"ts_rank(@close/ts_delay(@close,1)-1,{w})*(-1*ts_rank(@volume,{w}))"
    ))

# close vs vwap（资金方向）
for w in SHORT + MID:
    sig = f"ts_rank((@close-@vwap)/(@vwap+0.000001),{w})"
    formulas.add(agg_plain(sig))
    formulas.add(agg_plain(f"-1*{sig}"))
    # 带量
    sig2 = f"ts_rank((@close-@vwap)/(@vwap+0.000001)*@volume,{w})"
    formulas.add(agg_plain(sig2))
    formulas.add(agg_plain(f"-1*{sig2}"))

# ===== 7. 高低价信号 =====
for w in ALL_W:
    # 价格在区间的位置
    sig_hl = f"(@close-ts_min(@low,{w}))/(ts_max(@high,{w})-ts_min(@low,{w})+0.000001)"
    formulas.add(agg(sig_hl))
    formulas.add(agg(f"-1*{sig_hl}"))
    formulas.add(agg_plain(f"ts_rank({sig_hl},{w})"))

    # 振幅
    amp = f"(ts_max(@high,{w})-ts_min(@low,{w}))/(ts_mean(@close,{w})+0.000001)"
    formulas.add(agg(amp))
    formulas.add(agg(f"-1*{amp}"))

# ===== 8. 市值 / 规模信号 =====
for w in ALL_W:
    formulas.add(agg(f"ts_rank(@cap,{w})"))
    formulas.add(agg(f"-1*ts_rank(@cap,{w})"))
    formulas.add(agg(f"ts_slope(@cap,{w})"))

# ===== 9. 时序 rank 动量（RankIC 更稳定）=====
for d1, d2 in DELAY_PAIRS:
    for w in [20, 40]:
        sig = f"ts_rank(ts_delay(@close,{d1})/ts_delay(@close,{d2})-1,{w})"
        formulas.add(agg_plain(sig))
        formulas.add(agg_plain(f"-1*{sig}"))

# ===== 10. IntervalFull 日内信号聚合 =====
INTRA = "@IntervalFull"
for w in SHORT + MID:
    # 日内 close vs vwap rank 再聚合
    sig = f"ts_rank(({INTRA}.close-{INTRA}.vwap)/({INTRA}.vwap+0.000001)*{INTRA}.volume,{w})"
    formulas.add(agg_plain(sig))
    formulas.add(agg_plain(f"-1*{sig}"))

    # 日内 close rank
    formulas.add(agg_plain(f"ts_rank({INTRA}.close,{w})"))
    formulas.add(agg_plain(f"-1*ts_rank({INTRA}.close,{w})"))

    # 日内 close/vwap
    sig2 = f"ts_rank({INTRA}.close/{INTRA}.vwap-1,{w})"
    formulas.add(agg_plain(sig2))
    formulas.add(agg_plain(f"-1*{sig2}"))

# ===== 11. 复合信号（动量 - 反转）=====
for w_mid, w_short in [(20,5),(40,10),(60,20),(40,5),(60,10)]:
    for d in [1, 2]:
        mid_ret  = f"ts_delay(@close,{d})/ts_delay(@close,{d+w_mid})-1"
        short_ret = f"ts_delay(@close,{d})/ts_delay(@close,{d+w_short})-1"
        sig = f"({mid_ret}-{short_ret})"
        formulas.add(agg(sig))
        formulas.add(agg(f"-1*{sig}"))

# ===== 12. ts_skew / ts_kurt（分布特征）=====
for w in MID + LONG:
    ret = "@close/ts_delay(@close,1)-1"
    formulas.add(agg(f"ts_skew({ret},{w})"))
    formulas.add(agg(f"-1*ts_skew({ret},{w})"))
    formulas.add(agg(f"ts_kurt({ret},{w})"))
    formulas.add(agg(f"-1*ts_kurt({ret},{w})"))

# ===== 13. 量的斜率 / 趋势 =====
for w in ALL_W:
    formulas.add(agg(f"ts_slope(@volume,{w})"))
    formulas.add(agg(f"-1*ts_slope(@volume,{w})"))
    formulas.add(agg(f"ts_slope(ts_mean(@volume,5),{w})"))

# ===== 去重排序 =====
formulas = sorted(formulas)
print(f"共生成 {len(formulas)} 条公式")

with open(OUTPUT, "w") as f:
    for formula in formulas:
        f.write(formula + "\n")

print(f"已写入 {OUTPUT}")
print("\n前10条示例：")
for f in formulas[:10]:
    print(f)
