# %%
# =============================================================================
# ETF Barra Style Factors
# 在你的标准 setup cell 之后运行（r 已定义）
# =============================================================================
# 实现的因子（对标 CNE5，去掉 ETF 没有财务数据的因子）：
#   Beta, Momentum, Size, NonlinearSize,
#   ResidualVolatility (DASTD + CMRA + HSIGMA),
#   Liquidity (STOM + STOQ + STOA),
#   OrderImbalance (ETF特有, 用 BSPV 买卖金额差)
# =============================================================================

import numpy as np
import pandas as pd
from pathlib import Path

START = 20220101
END   = 20241231
OUT   = Path('/dfs/data/etf_barra_output')
OUT.mkdir(parents=True, exist_ok=True)

# %%
# ─── 1. 基础工具 ──────────────────────────────────────────────────────────────

def load_panel(field, start, end):
    """
    从 CacheReader 加载一个字段，返回 (date × etf) DataFrame。
    index: DatetimeIndex, columns: ETF 代码字符串
    """
    dates  = r.get_tradays(start, end)
    arrays = r.get_raw_data(field, start, end)
    if not arrays or len(arrays) == 0:
        return pd.DataFrame()
    n = min(len(dates), len(arrays))
    dates, arrays = dates[:n], arrays[:n]
    n_cols = len(arrays[0])
    cols   = list(r.uids[:n_cols])
    mat    = np.stack([np.asarray(a, dtype=float) for a in arrays])  # (T, N)
    idx    = pd.to_datetime([str(d) for d in dates], format='%Y%m%d')
    return pd.DataFrame(mat, index=idx, columns=cols)


def exp_weights(n, half_life):
    """指数衰减权重，最新一天权重最大，归一化到 sum=1。"""
    w = 0.5 ** (np.arange(n - 1, -1, -1) / half_life)
    return w / w.sum()


def winsorize_std_panel(df, n_mad=3.0):
    """
    逐日截面：MAD 去极值 + Z-score 标准化。
    输入/输出均为 (date × etf) DataFrame。
    """
    def _ws(row):
        v = row.dropna()
        if len(v) < 5:
            return row
        med = v.median()
        mad = (v - med).abs().median()
        if mad == 0:
            return row
        v = v.clip(med - n_mad * mad, med + n_mad * mad)
        std = v.std()
        return (row.clip(med - n_mad * mad, med + n_mad * mad) - v.mean()) / (std if std else 1)
    return df.apply(_ws, axis=1)


def save_factor(df, name):
    path = OUT / f'{name}.parquet'
    df.to_parquet(path)
    print(f'[saved] {name}  shape={df.shape}  NaN%={100*df.isna().mean().mean():.1f}')


# %%
# ─── 2. 加载原始数据 ──────────────────────────────────────────────────────────

print('Loading data...')
ret     = load_panel('Returns.returns',       START, END)   # 日收益率
close   = load_panel('BaseData.close',        START, END)   # 收盘价
volume  = load_panel('BaseData.volume',       START, END)   # 成交量
cap     = load_panel('BaseData.cap',          START, END)   # 总市值
sharesout = load_panel('BaseData.sharesout',  START, END)   # 总份额
trade_status = load_panel('BaseData.trade_status', START, END)

# 停牌过滤：trade_status != 0 的日期置 NaN
tradable = (trade_status == 0)
ret    = ret.where(tradable)
close  = close.where(tradable)
volume = volume.where(tradable)

# 市值加权市场收益（用于 Beta 回归）
def cap_weighted_ret(ret_df, cap_df):
    common = ret_df.index.intersection(cap_df.index)
    r_ = ret_df.loc[common].values     # (T, N)
    c_ = cap_df.loc[common].values     # (T, N)
    c_ = np.where(np.isnan(r_), np.nan, c_)
    w  = np.nansum(c_, axis=1, keepdims=True)
    w  = np.where(w == 0, np.nan, w)
    mkt = np.nansum(r_ * c_ / w, axis=1)
    return pd.Series(mkt, index=pd.to_datetime(
        [str(d) for d in r.get_tradays(START, END)], format='%Y%m%d'
    )[:len(mkt)])

mkt_ret = cap_weighted_ret(ret, cap)
print(f'ret: {ret.shape}, mkt_ret: {mkt_ret.shape}')


# %%
# ─── 3. Beta ──────────────────────────────────────────────────────────────────
# β = WLS slope of (r_t - rf) on (R_t - rf)
# 窗口 252 天，半衰期 63 天
# 同时输出 HSIGMA（残差标准差，用于 ResidualVolatility）

def compute_beta(ret_df, mkt_ret_s, rf=0.0, window=252, half_life=63):
    """
    返回 (beta_df, hsigma_df)，均为 (date × etf) DataFrame。
    """
    common = ret_df.index.intersection(mkt_ret_s.index)
    R  = ret_df.loc[common].values - rf        # (T, N)
    M  = mkt_ret_s.loc[common].values - rf     # (T,)
    T, N = R.shape

    beta_mat   = np.full((T, N), np.nan)
    hsigma_mat = np.full((T, N), np.nan)

    w = exp_weights(window, half_life)          # (window,)

    for i in range(window - 1, T):
        R_win = R[i - window + 1: i + 1]       # (window, N)
        M_win = M[i - window + 1: i + 1]       # (window,)

        M_mean  = w @ M_win                                    # scalar
        R_mean  = w @ np.where(np.isnan(R_win), 0, R_win)    # (N,) — approx
        M_dm    = M_win - M_mean                               # (window,)
        R_dm    = R_win - R_mean                               # (window, N)

        var_M   = w @ (M_dm ** 2)                              # scalar
        if var_M < 1e-12:
            continue

        cov_MR  = np.einsum('t,t,tn->n', w, M_dm, R_dm)      # (N,)  vectorized!
        beta_row = cov_MR / var_M                              # (N,)

        # HSIGMA: std of residuals e_t = R_t - (alpha + beta*M_t)
        alpha_row = R_mean - beta_row * M_mean                 # (N,)
        fitted    = M_win[:, None] * beta_row + alpha_row      # (window, N)
        resid     = R_win - fitted                             # (window, N)
        r_mean    = np.einsum('t,tn->n', w, np.where(np.isnan(resid), 0, resid))
        r_dm      = resid - r_mean
        hsigma_row = np.sqrt(np.einsum('t,tn->n', w, r_dm ** 2))

        beta_mat[i]   = beta_row
        hsigma_mat[i] = hsigma_row

    idx = common
    cols = ret_df.columns
    return (pd.DataFrame(beta_mat,   index=idx, columns=cols),
            pd.DataFrame(hsigma_mat, index=idx, columns=cols))


print('Computing Beta...')
beta_raw, hsigma = compute_beta(ret, mkt_ret)
beta = winsorize_std_panel(beta_raw)
save_factor(beta, 'Beta')


# %%
# ─── 4. Momentum (RSTR) ───────────────────────────────────────────────────────
# RSTR = Σ w_t * log(1+r_t)   t ∈ [L, T+L]，跳过最近 L=21 天
# T=504, L=21, 半衰期 126 天

def compute_momentum(ret_df, rf=0.0, T=504, L=21, half_life=126):
    log_excess = np.log1p(ret_df.values - rf)  # (n_days, N)
    n_days, N  = log_excess.shape
    total      = T + L
    w          = exp_weights(T, half_life)      # (T,)
    result     = np.full((n_days, N), np.nan)

    for i in range(total - 1, n_days):
        window = log_excess[i - total + 1: i - L + 1]   # (T, N)，跳过最近 L 天
        # 对每个 ETF 分别处理 NaN
        valid_mask = ~np.isnan(window)
        # 向量化：对 NaN 位置用 0 近似（权重本身很小影响不大）
        w_sum = w @ valid_mask                            # (N,) — 有效权重之和
        rstr  = w @ np.where(np.isnan(window), 0, window)  # (N,)
        rstr  = np.where(w_sum > 0.5, rstr, np.nan)      # 有效权重不足一半则置 NaN
        result[i] = rstr

    return pd.DataFrame(result, index=ret_df.index, columns=ret_df.columns)


print('Computing Momentum...')
momentum = winsorize_std_panel(compute_momentum(ret))
save_factor(momentum, 'Momentum')


# %%
# ─── 5. Size (LNCAP) + NonlinearSize (NLSIZE) ────────────────────────────────

def compute_size(cap_df):
    lncap = np.log(cap_df.replace(0, np.nan))
    return winsorize_std_panel(lncap)

def compute_nlsize(size_std_df):
    """NLSIZE = (标准化Size)^3，然后正交化到 Size，再标准化。"""
    cube = size_std_df ** 3
    # 截面回归正交化
    result = cube.copy()
    for date in cube.index:
        s = size_std_df.loc[date].dropna()
        c = cube.loc[date].dropna()
        common = s.index.intersection(c.index)
        if len(common) < 10:
            continue
        x = s.loc[common].values
        y = c.loc[common].values
        # OLS: y = a + b*x + e
        x_ = np.column_stack([np.ones(len(x)), x])
        coef, _, _, _ = np.linalg.lstsq(x_, y, rcond=None)
        resid = y - x_ @ coef
        result.loc[date, common] = resid
    return winsorize_std_panel(result)


print('Computing Size...')
size = compute_size(cap)
save_factor(size, 'Size')

print('Computing NonlinearSize...')
nlsize = compute_nlsize(size)
save_factor(nlsize, 'NonlinearSize')


# %%
# ─── 6. Residual Volatility ───────────────────────────────────────────────────
# DASTD  : 过去 252 天超额收益的指数加权标准差，半衰期 42
# CMRA   : 过去 12 个月累计超额收益的极差
# HSIGMA : Beta 回归残差的标准差（已在第 3 步计算）
# ResVol = 0.74*DASTD + 0.16*CMRA + 0.10*HSIGMA，再正交化到 Beta

def compute_dastd(ret_df, rf=0.0, window=252, half_life=42):
    excess = ret_df.values - rf                  # (T, N)
    T, N   = excess.shape
    result = np.full((T, N), np.nan)
    w = exp_weights(window, half_life)

    for i in range(window - 1, T):
        win  = excess[i - window + 1: i + 1]    # (window, N)
        r_mean = np.einsum('t,tn->n', w, np.where(np.isnan(win), 0, win))
        r_dm   = win - r_mean
        var    = np.einsum('t,tn->n', w, np.where(np.isnan(r_dm), 0, r_dm**2))
        result[i] = np.sqrt(var)

    return pd.DataFrame(result, index=ret_df.index, columns=ret_df.columns)


def compute_cmra(ret_df, rf=0.0, n_months=12, days_per_month=21):
    log_excess = np.log1p(ret_df.values - rf)   # (T, N)
    T, N       = log_excess.shape
    total      = n_months * days_per_month
    result     = np.full((T, N), np.nan)

    for i in range(total - 1, T):
        win = log_excess[i - total + 1: i + 1]  # (total, N)
        # 按 21 天切月，每月加总
        months = np.stack([
            np.nansum(win[m * days_per_month: (m + 1) * days_per_month], axis=0)
            for m in range(n_months)
        ])                                        # (12, N)
        cumsum = np.cumsum(months, axis=0)        # (12, N)
        result[i] = cumsum.max(axis=0) - cumsum.min(axis=0)

    return pd.DataFrame(result, index=ret_df.index, columns=ret_df.columns)


def orthogonalize_to(factor_df, target_df):
    """逐日截面：用 OLS 残差正交化 factor 对 target。"""
    result = factor_df.copy()
    for date in factor_df.index:
        f = factor_df.loc[date].dropna()
        t = target_df.loc[date].dropna()
        common = f.index.intersection(t.index)
        if len(common) < 10:
            continue
        y = f.loc[common].values
        x = np.column_stack([np.ones(len(common)), t.loc[common].values])
        coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        result.loc[date, common] = y - x @ coef
    return result


print('Computing DASTD...')
dastd = compute_dastd(ret)

print('Computing CMRA...')
cmra = compute_cmra(ret)

# 对齐并合成
common_idx  = dastd.index.intersection(cmra.index).intersection(hsigma.index)
common_cols = dastd.columns.intersection(cmra.columns).intersection(hsigma.columns)

dastd_std  = winsorize_std_panel(dastd.loc[common_idx, common_cols])
cmra_std   = winsorize_std_panel(cmra.loc[common_idx, common_cols])
hsigma_std = winsorize_std_panel(hsigma.loc[common_idx, common_cols])

resvol_raw = 0.74 * dastd_std + 0.16 * cmra_std + 0.10 * hsigma_std
resvol_raw = orthogonalize_to(resvol_raw, beta_raw.reindex(index=common_idx, columns=common_cols))
resvol     = winsorize_std_panel(resvol_raw)
save_factor(resvol, 'ResidualVolatility')


# %%
# ─── 7. Liquidity (STOM + STOQ + STOA) ───────────────────────────────────────
# STOM = ln(Σ_{21天} 成交量/份额)
# STOQ = ln(mean of exp(STOM) over 3 months)
# STOA = ln(mean of exp(STOM) over 12 months)

def compute_liquidity(vol_df, shares_df, days_per_month=21):
    common_idx  = vol_df.index.intersection(shares_df.index)
    common_cols = vol_df.columns.intersection(shares_df.columns)
    vol = vol_df.loc[common_idx, common_cols].values     # (T, N)
    shr = shares_df.loc[common_idx, common_cols].values  # (T, N)

    T, N = vol.shape
    shr  = np.where(shr == 0, np.nan, shr)
    daily_to = vol / shr                                  # 日换手率 (T, N)

    # 每个交易日对应的月度 STOM（滚动 21 天）
    stom_mat = np.full((T, N), np.nan)
    for i in range(days_per_month - 1, T):
        window   = daily_to[i - days_per_month + 1: i + 1]  # (21, N)
        stom_sum = np.nansum(window, axis=0)
        stom_mat[i] = np.where(stom_sum > 0, np.log(stom_sum), np.nan)

    stoq_mat = np.full((T, N), np.nan)
    stoa_mat = np.full((T, N), np.nan)

    for i in range(T):
        # STOQ: 过去 3 个月度 STOM 的平均
        if i >= 2:
            monthly_stom = stom_mat[max(0, i - 2): i + 1]   # (≤3, N)
            stoq_mat[i]  = np.log(np.nanmean(np.exp(monthly_stom), axis=0))
        # STOA: 过去 12 个月度 STOM 的平均
        if i >= 11:
            monthly_stom = stom_mat[max(0, i - 11): i + 1]  # (≤12, N)
            stoa_mat[i]  = np.log(np.nanmean(np.exp(monthly_stom), axis=0))

    idx  = common_idx
    cols = common_cols

    stom_std = winsorize_std_panel(pd.DataFrame(stom_mat, index=idx, columns=cols))
    stoq_std = winsorize_std_panel(pd.DataFrame(stoq_mat, index=idx, columns=cols))
    stoa_std = winsorize_std_panel(pd.DataFrame(stoa_mat, index=idx, columns=cols))

    liq = 0.35 * stom_std + 0.35 * stoq_std + 0.30 * stoa_std
    return winsorize_std_panel(liq)


print('Computing Liquidity...')
liquidity = compute_liquidity(volume, sharesout)
save_factor(liquidity, 'Liquidity')


# %%
# ─── 8. OrderImbalance (ETF 特有) ────────────────────────────────────────────
# (主动买金额 - 主动卖金额) / (主动买金额 + 主动卖金额)
# 滚动 21 天均值，反映持续的净买入压力

def compute_order_imbalance(bid_df, ask_df, window=21):
    common_idx  = bid_df.index.intersection(ask_df.index)
    common_cols = bid_df.columns.intersection(ask_df.columns)
    bid = bid_df.loc[common_idx, common_cols].replace(0, np.nan)
    ask = ask_df.loc[common_idx, common_cols].replace(0, np.nan)

    total    = bid + ask
    daily_oi = (bid - ask) / total.where(total != 0)
    oi       = daily_oi.rolling(window=window, min_periods=window // 2).mean()
    return winsorize_std_panel(oi)


print('Computing OrderImbalance...')
try:
    bid_amt = load_panel('BSPV.bid_amt_sum', START, END)
    ask_amt = load_panel('BSPV.ask_amt_sum', START, END)
    # BSPV 可能有 1744 列，与 ret 的列对齐
    common_cols = ret.columns.intersection(bid_amt.columns)
    oi = compute_order_imbalance(bid_amt[common_cols], ask_amt[common_cols])
    save_factor(oi, 'OrderImbalance')
except Exception as e:
    print(f'[SKIP] OrderImbalance: {e}')


# %%
# ─── 9. 汇总：所有因子 ────────────────────────────────────────────────────────

print('\n=== All factors saved to:', OUT, '===')
for f in sorted(OUT.glob('*.parquet')):
    df = pd.read_parquet(f)
    print(f'  {f.stem:<25} shape={df.shape}  date_range=[{df.index[0].date()}, {df.index[-1].date()}]')
