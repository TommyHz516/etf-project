# ============================================================
# risk_model_etf.py  —  ETF Barra 风险模型（离线脚本）
#
# 输入：
#   /dfs/data/etf/barra/ETF_CNE5.*/          因子暴露 CSV
#   r_etf CacheReader → returns, trade_status
#
# 输出：
#   /dfs/data/etf/risk_model/FactorReturn/   每日因子收益 (DFRT)
#   /dfs/data/etf/risk_model/SpecReturn/     每日特异收益 (DSRT)
#   /dfs/data/etf/risk_model/SpecRisk/       特异风险（年化）
#   /dfs/data/etf/risk_model/FactorCov/      因子协方差矩阵（每日）
#
# 跑法：在服务器 notebook 里直接执行各 Cell
# ============================================================

# %% [Cell 1] 初始化

import numpy as np
import pandas as pd
import json
import math
from pathlib import Path
from operator import itemgetter

ETF_CACHE_DIR = '/dfs/dataset/31-1772692466690/data/data_etf/datacache/commoncache'
r_etf = CacheReader(ETF_CACHE_DIR)

BARRA_DIR     = Path('/dfs/data/etf/barra')
RISK_DIR      = Path('/dfs/data/etf/risk_model')
RISK_DIR.mkdir(parents=True, exist_ok=True)

ETF_UIDS = list(r_etf.uids)
N_ETF    = len(ETF_UIDS)
print(f'ETF 宇宙: {N_ETF}  示例: {ETF_UIDS[:5]}')

START = r_etf.startdate
END   = r_etf.enddate
DATES = pd.to_datetime(
    [str(d) for d in r_etf.get_tradays(START, END)], format='%Y%m%d'
)
print(f'日期区间: {DATES[0].date()} ~ {DATES[-1].date()}  ({len(DATES)} 天)')


# %% [Cell 2] 加载因子暴露面板
#
# 从已生成的 CSV 读取，返回 dict: factor_name → (date × etf) DataFrame

CNE5_FACTORS = [
    'SIZE', 'SIZENL', 'MOMENTUM', 'BETA', 'HBETA', 'PBETA',
    'RESVOL', 'LIQUIDTY', 'BTOP', 'EARNYILD', 'GROWTH', 'LEVERAGE',
    # COUNTRY 单独作为截距项（全1），不从文件读
]

def load_factor_panel(factor_name: str, prefix: str = 'ETF_CNE5') -> pd.DataFrame:
    """读取单个因子的所有 CSV，拼成 (date × etf) DataFrame"""
    factor_dir = BARRA_DIR / f'{prefix}.{factor_name}'
    rows = []
    for year_dir in sorted(factor_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        for csv_file in sorted(year_dir.glob('*.csv')):
            date_str = csv_file.stem   # '20240103'
            date     = pd.to_datetime(date_str, format='%Y%m%d')
            df = pd.read_csv(csv_file, index_col=0)
            s  = df.iloc[:, 0]        # Series: index=etf_code, values=exposure
            s.name = date
            rows.append(s)
    if not rows:
        return pd.DataFrame()
    panel = pd.DataFrame(rows).sort_index()
    panel = panel.reindex(columns=ETF_UIDS)
    return panel

print('加载因子暴露...')
EXPO_PANELS = {}
for fname in CNE5_FACTORS:
    p = load_factor_panel(fname, 'ETF_CNE5')
    if not p.empty:
        EXPO_PANELS[fname] = p
        print(f'  {fname}: {p.shape}')
    else:
        print(f'  {fname}: 空，跳过')

factor_names = list(EXPO_PANELS.keys())
K = len(factor_names) + 1   # +1 for Country（截距）
print(f'\n有效因子数: {len(factor_names)}  总因子数（含Country）: {K}')


# %% [Cell 3] 加载 ETF 收益率和可交易状态

def load_etf_panel(field: str) -> pd.DataFrame:
    dates  = r_etf.get_tradays(START, END)
    arrays = r_etf.get_raw_data(field, START, END)
    n      = min(len(dates), len(arrays))
    mat    = np.stack([np.asarray(a, dtype=float) for a in arrays[:n]])
    idx    = pd.to_datetime([str(d) for d in dates[:n]], format='%Y%m%d')
    return pd.DataFrame(mat, index=idx, columns=ETF_UIDS[:mat.shape[1]])

print('加载 returns...')
RETURNS = load_etf_panel('returns')        # (date × etf)
print(f'  shape: {RETURNS.shape}')

print('加载 trade_status...')
TRADE_STATUS = load_etf_panel('trade_status')   # 1=可交易 0=停牌
print(f'  shape: {TRADE_STATUS.shape}')


# %% [Cell 4] 数学工具

def ext(half_life: int, T: int) -> np.ndarray:
    r = 0.5 ** (1.0 / half_life)
    return r ** np.arange(T - 1, -1, -1, dtype=np.float64)

def wmean(x, w):
    return np.sum(x * w) / np.sum(w)

def wvar(x, w):
    xm = wmean(x, w)
    return np.sum(w * (x - xm) ** 2) / np.sum(w)

def wcor(x, y, w):
    xm = wmean(x, w); ym = wmean(y, w)
    num  = np.sum(w * (x - xm) * (y - ym))
    denx = np.sum(w * (x - xm) ** 2) ** 0.5
    deny = np.sum(w * (y - ym) ** 2) ** 0.5
    return np.nan if (denx <= 0 or deny <= 0) else num / denx / deny

def winsorize(x, k=4):
    res = x.copy()
    mu, sd = np.nanmean(x), np.nanstd(x)
    if not np.isfinite(sd) or sd <= 0:
        return res
    res[x > mu + k * sd] = mu + k * sd
    res[x < mu - k * sd] = mu - k * sd
    return res

def cov_mat(dat, var_hl, cor_hl):
    T, K  = dat.shape
    wv    = ext(var_hl, T)
    wr    = ext(cor_hl, T)
    var   = np.array([wvar(dat[:, i], wv) for i in range(K)])
    cov   = np.diag(var)
    for i in range(K):
        for j in range(i + 1, K):
            c = wcor(dat[:, i], dat[:, j], wr)
            v = (var[i] * var[j]) ** 0.5 * c
            cov[i, j] = cov[j, i] = v
    return 0.5 * (cov + cov.T)


# %% [Cell 5] 每日截面 WLS 回归 → DFRT + DSRT
#
# X: (K, n_valid)  因子暴露矩阵，最后一行是 Country（全1）
# r: (n_valid,)    ETF 日收益率
# w: (n_valid,)    等权
# f = (X W X')^{-1} X W r   → 因子收益 (K,)
# e = r - X' f               → 特异收益 (n_valid,)

RIDGE = 1e-12

def daily_regression(date: pd.Timestamp):
    """
    返回 (f, spec_ret_full) 或 (None, None)
    f: (K,) 因子收益
    spec_ret_full: (N_ETF,) 特异收益，不在 ESTU 的位置填 nan
    """
    date_str = date.strftime('%Y%m%d')

    # 收益率
    if date not in RETURNS.index:
        return None, None
    r_full = RETURNS.loc[date].values.astype(np.float64)        # (N_ETF,)
    ts     = TRADE_STATUS.loc[date].values if date in TRADE_STATUS.index \
             else np.ones(N_ETF)

    # 因子暴露矩阵 (K, N_ETF)
    X_full = np.full((K, N_ETF), np.nan, dtype=np.float64)
    for ki, fname in enumerate(factor_names):
        panel = EXPO_PANELS[fname]
        if date in panel.index:
            X_full[ki, :] = panel.loc[date].values
    X_full[-1, :] = 1.0   # Country factor

    # 有效 ETF：可交易 & 收益非nan & 所有因子非nan
    valid = (
        (ts == 1) &
        np.isfinite(r_full) &
        np.all(np.isfinite(X_full), axis=0)
    )
    idx = np.where(valid)[0]
    if len(idx) < K + 5:
        return None, None

    r1 = winsorize(r_full[idx])
    X1 = X_full[:, idx]            # (K, n_valid)

    # 截面再标准化（跳过 Country 行，即最后一行）
    # 原因：成分股 z-score 经加权后截面 std 因分散化收缩至 ~0.3-0.5，
    #       不重标会导致因子收益膨胀且跨模型不可比
    for ki in range(K - 1):        # 不标准化 Country（全1）
        row = X1[ki, :]
        mu  = np.mean(row)
        sd  = np.std(row)
        if sd > 1e-8:
            X1[ki, :] = (row - mu) / sd
        # sd≈0 说明该因子在本截面无区分度，保持原值（接近0）即可
    w1 = np.ones(len(idx))         # 等权
    w1 /= w1.sum()

    # WLS: f = (X diag(w) X')^{-1} X diag(w) r
    XW  = X1 * w1                  # (K, n_valid)
    A   = XW @ X1.T + RIDGE * np.eye(K)
    b   = XW @ r1
    try:
        f = np.linalg.solve(A, b)  # (K,)
    except np.linalg.LinAlgError:
        return None, None

    # 特异收益
    spec_ret_full = np.full(N_ETF, np.nan)
    spec_ret_full[idx] = r_full[idx] - X_full[:, idx].T @ f

    return f, spec_ret_full


# %% [Cell 6] 保存工具

def save_csv(data: np.ndarray, names: list, date: pd.Timestamp,
             out_dir: Path, field_name: str):
    """
    data: 1-D array，长度 = len(names)
    names: index（etf codes 或 factor names）
    """
    year_dir = out_dir / str(date.year)
    year_dir.mkdir(parents=True, exist_ok=True)
    s = pd.Series(data, index=names, name=field_name)
    s = s.dropna()
    s.index.name = 'ticker'
    s.to_csv(year_dir / f'{date.strftime("%Y%m%d")}.csv', header=True)


def ensure_config(out_dir: Path, field_name: str, dtype: str = 'float32'):
    config = {
        "separator": ",", "symbol": "ticker", "kind": "daily",
        "fields": {field_name: {"dtype": dtype}}
    }
    with open(out_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=4)


# %% [Cell 7] 运行每日回归，保存 DFRT 和 DSRT

fr_dir = RISK_DIR / 'FactorReturn'
sr_dir = RISK_DIR / 'SpecReturn'
fr_dir.mkdir(parents=True, exist_ok=True)
sr_dir.mkdir(parents=True, exist_ok=True)
ensure_config(fr_dir, 'FactorReturn')
ensure_config(sr_dir, 'SpecReturn')

# 用 factor_names + ['COUNTRY'] 作为 DFRT 的列名
factor_labels = factor_names + ['COUNTRY']

FR_HIST = {}   # date → (K,) 因子收益，用于后续协方差估计

print('开始每日回归...')
for date in DATES:
    f, spec_ret = daily_regression(date)
    if f is None:
        continue

    FR_HIST[date] = f

    save_csv(f, factor_labels, date, fr_dir, 'FactorReturn')
    save_csv(spec_ret, ETF_UIDS[:len(spec_ret)], date, sr_dir, 'SpecReturn')

    if date.day == 1:
        print(f'  {date.date()}  f[:3]={f[:3].round(4)}')

print(f'\nDFRT/DSRT 完成: {len(FR_HIST)} 天')


# %% [Cell 8] 因子协方差估计（完整版：指数加权 + Eigen Factor + VRA）
#
# 完全对应 RiskModel_improved 的 Section B：
#   Step 1: cov_mat        → 指数加权协方差 F0（分离波动率/相关性半衰期）
#   Step 2: eigen_regime   → Monte Carlo 特征值调整（消除估计误差导致的偏差）
#   Step 3: v_regime (VRA) → 波动率区制调整（捕捉近期市场波动率变化）

# ── 超参数（与 RiskModel_improved 一致）──────────────────────
VAR_HL   = 84     # 因子波动率半衰期（天）
COR_HL   = 504    # 因子相关性半衰期（天）
FR_SIZE  = 504    # 因子收益历史窗口
FVR_HL   = 42     # VRA 半衰期
FVR_SIZE = 252    # VRA 窗口
POWER    = 0.5    # Eigen 调整指数
MTIMES   = 20     # Monte Carlo 次数
SEED     = 100

def eigen_regime(F0, var_hl, cor_hl, T, M, power, seed=SEED):
    """
    Monte Carlo 特征值调整（完整复刻 RiskModel_improved.eigen_regime）

    原理：
      F0 的特征值因有限样本而存在系统性偏差（小特征值被低估，大特征值被高估）
      用 Monte Carlo 模拟 M 次，每次从 F0 生成假数据并重新估计协方差
      计算真实特征值 vs 模拟特征值的比值，用来修正 F0 的特征值
    """
    np.random.seed(seed)
    F0 = 0.5 * (F0 + F0.T)
    D, U = np.linalg.eigh(F0)
    D = np.clip(D, 1e-18, None)
    K = len(D)
    adjustment = np.zeros(K, dtype=np.float64)

    for _ in range(M):
        # 从 F0 生成模拟因子收益序列
        bm = np.random.normal(size=(K, T)) * np.sqrt(D)[:, None]
        fm = U @ bm                              # (K, T)

        # 重新估计协方差（用相同的半衰期参数）
        Fm = cov_mat(fm.T, var_hl, cor_hl)
        Fm = 0.5 * (Fm + Fm.T)

        # 模拟协方差的特征值
        Dm, Um = np.linalg.eigh(Fm)
        Dm = np.clip(Dm, 1e-18, None)

        # 用模拟特征向量投影真实 F0：得到"真实 vs 模拟"的比值
        Dmbar = Um.T @ F0 @ Um
        adjustment += np.diag(Dmbar) / Dm

    # 调整后的特征值 = (平均比值)^power × 原始特征值
    D_adj = (adjustment / float(M)) ** power * D
    F = U @ np.diag(D_adj) @ U.T
    return 0.5 * (F + F.T)


def v_regime(F_returns, Sig, w):
    """
    VRA：波动率区制调整（完整复刻 RiskModel_improved.v_regime）

    比较近期实际因子收益的波动 vs 模型预测的波动
    返回调整系数 vra（近期波动偏高则 vra>1，偏低则 vra<1）

    F_returns: (FVR_SIZE, K) 近期因子收益
    Sig:       (FVR_SIZE, K) 对应日期的模型预测因子方差（FactorCovV 对角线）
    w:         (FVR_SIZE,)   指数权重
    """
    T = F_returns.shape[0]
    B = np.zeros(T, dtype=np.float64)
    for i in range(T):
        # 每天的标准化因子收益平方均值
        B[i] = np.mean(F_returns[i, :] ** 2 / np.clip(Sig[i, :], 1e-18, None))
    return wmean(B, w) ** 0.5


# ── 主循环 ───────────────────────────────────────────────────
fc_dir  = RISK_DIR / 'FactorCov'
fvc_dir = RISK_DIR / 'FactorCovV'   # VRA 前的中间结果（对应 improved 的 FactorCovV）
fc_dir.mkdir(parents=True, exist_ok=True)
fvc_dir.mkdir(parents=True, exist_ok=True)
ensure_config(fc_dir,  'FactorCov',  dtype='float32')
ensure_config(fvc_dir, 'FactorCovV', dtype='float32')

fr_dates = sorted(FR_HIST.keys())
fr_mat   = np.stack([FR_HIST[d] for d in fr_dates])   # (T, K)
print(f'因子收益历史: {fr_mat.shape}')

# Step 1 & 2：对每个日期估计 F0 + Eigen 调整 → FactorCovV
FCOVV = {}   # date → (K, K) Eigen 调整后、VRA 前的协方差
print('Step 1/2: 协方差估计 + Eigen 调整...')
for i, date in enumerate(fr_dates):
    if i < FR_SIZE - 1:
        continue
    window = fr_mat[i - FR_SIZE + 1: i + 1]           # (FR_SIZE, K)
    F0 = cov_mat(window, VAR_HL, COR_HL)               # 指数加权协方差
    F1 = eigen_regime(F0, VAR_HL, COR_HL, FR_SIZE, MTIMES, POWER)
    FCOVV[date] = F1

    year_dir = fvc_dir / str(date.year)
    year_dir.mkdir(exist_ok=True)
    df = pd.DataFrame(F1, index=factor_labels, columns=factor_labels)
    df.to_csv(year_dir / f'{date.strftime("%Y%m%d")}.csv')

    if date.day == 1:
        print(f'  {date.date()}  diag前3={np.diag(F1)[:3].round(6)}')

# Step 3：VRA → FactorCov（年化）
print('\nStep 2/2: VRA 波动率区制调整...')
fcovv_dates = sorted(FCOVV.keys())
w_vra = ext(FVR_HL, FVR_SIZE)

for i, date in enumerate(fcovv_dates):
    if i < FVR_SIZE - 1:
        continue

    # 近期 FVR_SIZE 天的因子收益 & 模型预测方差（FactorCovV 对角线）
    window_dates = fcovv_dates[i - FVR_SIZE + 1: i + 1]
    F_ret_window = np.stack([FR_HIST[d] for d in window_dates if d in FR_HIST])
    Sig_window   = np.stack([np.diag(FCOVV[d]) for d in window_dates])

    if F_ret_window.shape[0] < FVR_SIZE:
        continue

    vra = v_regime(F_ret_window, Sig_window, w_vra)

    # 年化 & VRA
    F_final = 240.0 * 10000.0 * (vra ** 2) * FCOVV[date]

    year_dir = fc_dir / str(date.year)
    year_dir.mkdir(exist_ok=True)
    df = pd.DataFrame(F_final, index=factor_labels, columns=factor_labels)
    df.to_csv(year_dir / f'{date.strftime("%Y%m%d")}.csv')

    if date.day == 1:
        print(f'  {date.date()}  VRA={vra:.4f}  diag前3={np.diag(F_final)[:3].round(2)}')

print('因子协方差完成（含 Eigen + VRA）')


# %% [Cell 9] 特异风险估计（完整版：stock_vol + bys shrinkage + SVR）
#
# 完全对应 RiskModel_improved 的 Section C：
#   Step 1: stock_vol  → 结构化特异波动率估计（指数加权 + 结构模型混合）
#   Step 2: bys        → Bayesian shrinkage（按规模分10组，组内向均值收缩）
#   Step 3: SVR        → 特异波动率区制调整（类似 VRA）

# ── 超参数 ────────────────────────────────────────────────────
SR_SIZE  = 252    # 特异收益历史窗口
SR_HL    = 84     # 特异波动率半衰期
SVR_HL   = 42     # SVR 半衰期
SVR_SIZE = 252    # SVR 窗口
VALIDP   = 0.5    # 有效数据比例下限
Q        = 0.1    # bys 收缩强度

# ── 诊断开关 ─────────────────────────────────────────────────
# 切换为 False 可对比等权 bys（用于定位 Bias 降级原因）
USE_SIZE_BYS = True

sk_dir  = RISK_DIR / 'SpecRisk'
bsk_dir = RISK_DIR / 'BSpecRisk'   # SVR 前的中间结果
sk_dir.mkdir(parents=True, exist_ok=True)
bsk_dir.mkdir(parents=True, exist_ok=True)
ensure_config(sk_dir,  'SpecRisk')
ensure_config(bsk_dir, 'BSpecRisk')

# ── 加载 SpecReturn 面板 ──────────────────────────────────────
print('加载 SpecReturn 面板...')
sr_rows = []
for year_dir in sorted(sr_dir.iterdir()):
    if not year_dir.is_dir(): continue
    for csv_file in sorted(year_dir.glob('*.csv')):
        date = pd.to_datetime(csv_file.stem, format='%Y%m%d')
        s    = pd.read_csv(csv_file, index_col=0).iloc[:, 0]
        s.name = date
        sr_rows.append(s)

SR_PANEL = pd.DataFrame(sr_rows).sort_index().reindex(columns=ETF_UIDS)
print(f'SpecReturn 面板: {SR_PANEL.shape}')


def etf_vol(srdata, valid_mask, T1, validper):
    """
    ETF 版 stock_vol（完整复刻逻辑，去掉行业约束）

    srdata:     (SR_SIZE, N_ETF) 特异收益窗口
    valid_mask: (N_ETF,) bool，True=在 ESTU
    T1:         半衰期
    validper:   有效数据比例下限

    返回 vts: (N_ETF,) 指数加权波动率（结构化模型混合前）
    """
    T   = srdata.shape[0]
    n   = srdata.shape[1]
    wv  = ext(T1, T)

    valid_idx = np.where(valid_mask)[0]
    return_nan = np.isnan(srdata)

    # 每个 ETF 的有效收益序列
    valid_data = [[] for _ in range(n)]
    for i in valid_idx:
        valid_data[i] = srdata[:, i][~return_nan[:, i]]

    # 正态性检验辅助量 z（用于 gamma 混合权重）
    z = np.zeros(n, dtype=np.float64)
    for i in valid_idx:
        vd = valid_data[i]
        if len(vd) >= T / 6:
            q75 = np.quantile(vd, 0.75)
            q25 = np.quantile(vd, 0.25)
            rob_sd = (q75 - q25) / 1.35
            if rob_sd <= 0:
                continue
            datamean = np.mean(vd)
            sd = (np.sum((vd - datamean) ** 2) / (len(vd) - 1)) ** 0.5
            z[i] = abs(sd - rob_sd) / rob_sd

    # gamma：数据越多、越正态，gamma 越大（越信任时序估计）
    gamma = np.zeros(n, dtype=np.float64)
    for i in valid_idx:
        vd = valid_data[i]
        if len(vd) >= T / 6:
            gamma[i] = (
                min(1.0, (6.0 * len(vd) - T) / (2.0 * T)) *
                min(1.0, math.e ** (1.0 - z[i]))
            )

    # 指数加权时序波动率
    vts = np.zeros(n, dtype=np.float64)
    for i in valid_idx:
        vd = valid_data[i]
        if len(vd) >= T / 6:
            wvalid = wv[:len(vd)]
            vts[i] = wvar(np.asarray(vd, dtype=np.float64), wvalid) ** 0.5

    # 结构化模型（截面回归 log(vts) ~ 因子暴露）
    # ETF 版：无行业约束，用等权 WLS
    reg_idx = np.array([
        i for i in valid_idx
        if len(valid_data[i]) >= validper * T and vts[i] > 0
    ], dtype=int)

    vstr = np.zeros(n, dtype=np.float64)
    if len(reg_idx) > K:
        # 取当前日期最近的因子暴露（用 EXPO_PANELS 最后一个日期）
        X_list = []
        for fname in factor_names:
            panel = EXPO_PANELS[fname]
            last_date = panel.index[-1]
            X_list.append(panel.loc[last_date].values)
        X_list.append(np.ones(N_ETF))   # Country
        E = np.stack(X_list, axis=1)    # (N_ETF, K)

        y = np.log(np.clip(vts[reg_idx], 1e-18, None))
        X_reg = E[reg_idx, :]           # (n_reg, K)
        w_reg = np.ones(len(reg_idx))   # 等权（A股版用市值权重，ETF 改等权）

        A = X_reg.T @ np.diag(w_reg) @ X_reg + 1e-12 * np.eye(K)
        b = X_reg.T @ (w_reg * y)
        try:
            coef = np.linalg.solve(A, b)
            for i in valid_idx:
                if np.all(np.isfinite(E[i, :])):
                    vstr[i] = math.exp(np.dot(E[i, :], coef))

            # 校准：让结构化预测的均值与时序估计一致
            denom = np.clip(vstr[reg_idx], 1e-18, None)
            e0 = wmean(vts[reg_idx] / denom, np.ones(len(reg_idx)))
            vstr = e0 * vstr
        except np.linalg.LinAlgError:
            vstr[:] = np.nan
    else:
        vstr[:] = np.nan

    # 混合：gamma × 时序估计 + (1-gamma) × 结构化估计
    vo = np.full(n, np.nan, dtype=np.float64)
    for i in valid_idx:
        if vts[i] > 0 and np.isfinite(vstr[i]) and vstr[i] > 0:
            vo[i] = gamma[i] * vts[i] + (1.0 - gamma[i]) * vstr[i]
        elif vts[i] > 0:
            vo[i] = vts[i]
    return vo


def bys(sig, q, size_exposure=None):
    """
    Bayesian shrinkage（完整复刻 RiskModel_improved.bys）

    按波动率大小分10组，组内向加权均值收缩
    收缩强度由组内离散度自适应决定（离散度大→收缩多）

    size_exposure: (len(sig),) ETF_CNE5.SIZE 暴露值，用 exp(SIZE) 还原相对市值做权重
                   None 时退化为等权（A股版用实际流通市值）
    """
    L = len(sig)
    if L < 10:
        return sig.copy()

    # 用 SIZE 暴露还原近似相对市值（SIZE = (log_cap - mean)/std，单调递增于市值）
    if size_exposure is not None:
        w_all = np.exp(np.clip(size_exposure, -10, 10))   # 防止溢出
        w_all = np.clip(w_all, 1e-6, None)
    else:
        w_all = np.ones(L, dtype=np.float64)

    N   = L // 10
    rmd = L % 10

    # 按波动率大小排序
    pack = sorted(zip(sig, range(L)))

    def shrink_block(block):
        sign = np.array([s for s, _ in block], dtype=np.float64)
        idxs = np.array([orig_i for _, orig_i in block])
        w    = w_all[idxs]
        w    = w / w.sum()                                 # 归一化
        sigbar = wmean(sign, w)
        Delta  = np.sum(w * (sign - sigbar) ** 2) ** 0.5
        v = q * np.abs(sign - sigbar) / (
            q * np.abs(sign - sigbar) + Delta + 1e-12
        )
        return v * sigbar + (1.0 - v) * sign

    result = {}
    idx = 0
    for b in range(10):
        sz    = N + 1 if b < rmd else N
        block = pack[idx: idx + sz]
        shrunk = shrink_block(block)
        for (_, orig_i), val in zip(block, shrunk):
            result[orig_i] = val
        idx += sz

    return np.array([result[i] for i in range(L)])


# ── Step 1: 逐日计算 BSpecRisk（SVR 前）────────────────────────
print('计算 BSpecRisk（Step 1/2）...')
sr_panel_dates = SR_PANEL.index.tolist()
BSRISK = {}      # date → (N_ETF,) 用于 SVR
vol_adjustment = []
Start = None

for i, date in enumerate(sr_panel_dates):
    if i < SR_SIZE - 1:
        continue
    if Start is None:
        Start = i

    window   = SR_PANEL.iloc[i - SR_SIZE + 1: i + 1].values   # (SR_SIZE, N_ETF)
    ts_today = TRADE_STATUS.loc[date].values if date in TRADE_STATUS.index \
               else np.ones(N_ETF)
    valid_mask = (ts_today == 1)

    srisk_today = etf_vol(window, valid_mask, SR_HL, VALIDP)

    # Bayesian shrinkage（用 ETF_CNE5.SIZE 暴露代理市值加权）
    finite_idx = np.where(np.isfinite(srisk_today))[0]
    if len(finite_idx) > 10:
        size_panel = EXPO_PANELS.get('SIZE')
        if USE_SIZE_BYS and size_panel is not None and date in size_panel.index:
            size_today = size_panel.loc[date].values          # (N_ETF,)
            size_sub   = size_today[finite_idx]
            # 若该 ETF 的 SIZE 暴露缺失，退化为等权
            size_sub   = np.where(np.isfinite(size_sub), size_sub, 0.0)
        else:
            size_sub = None
        shrunk = bys(srisk_today[finite_idx], Q, size_exposure=size_sub)
        srisk_today[finite_idx] = shrunk

    BSRISK[date] = srisk_today.copy()

    # SVR bias 统计
    sr_today = SR_PANEL.loc[date].values if date in SR_PANEL.index \
               else np.full(N_ETF, np.nan)
    ok = np.isfinite(sr_today) & np.isfinite(srisk_today) & (srisk_today > 0)
    if ok.sum() > 0:
        vol_adjustment.append(
            np.mean((sr_today[ok] / srisk_today[ok]) ** 2) ** 0.5
        )

    # 保存 BSpecRisk（年化）
    year_dir = bsk_dir / str(date.year)
    year_dir.mkdir(exist_ok=True)
    bsr_ann = (240.0 * 10000.0) ** 0.5 * srisk_today
    save_csv(bsr_ann, ETF_UIDS, date, bsk_dir, 'BSpecRisk')

    if date.day == 1:
        print(f'  {date.date()}  valid={ok.sum()}  median={np.nanmedian(srisk_today):.6f}')

vol_adjustment = np.array(vol_adjustment, dtype=np.float64)

# ── Step 2: SVR → SpecRisk ────────────────────────────────────
print('\n计算 SpecRisk（Step 2/2，SVR 区制调整）...')
w_svr = ext(SVR_HL, SVR_SIZE)
bsrisk_dates = sorted(BSRISK.keys())

for i, date in enumerate(bsrisk_dates):
    offset = i - (SVR_SIZE - 1)
    if offset < 0 or offset + SVR_SIZE > len(vol_adjustment):
        continue

    Bias = vol_adjustment[offset: offset + SVR_SIZE]
    vr   = np.sum(Bias ** 2 * w_svr / np.sum(w_svr)) ** 0.5

    srisk_final = (240.0 * 10000.0) ** 0.5 * vr * BSRISK[date]
    save_csv(srisk_final, ETF_UIDS, date, sk_dir, 'SpecRisk')

    if date.day == 1:
        print(f'  {date.date()}  VR={vr:.4f}  median={np.nanmedian(srisk_final):.1f}')

print('\n全部完成！')
print(f'  DFRT:      {fr_dir}')
print(f'  DSRT:      {sr_dir}')
print(f'  FactorCovV:{fvc_dir}')
print(f'  FactorCov: {fc_dir}')
print(f'  BSpecRisk: {bsk_dir}')
print(f'  SpecRisk:  {sk_dir}')


# %% [Cell 10] Bias 诊断（分离各组件贡献）
#
# 说明：
#   Bias_t = sqrt[ mean_i( (ε_it / σ_it)^2 ) ]
#   Bias_std = std( Bias_t )  ← 接近 1 说明风险预测准确
#
# 运行方法：
#   先用 USE_SIZE_BYS=True  跑完 Cell 9，记录此处的 bias_std
#   再用 USE_SIZE_BYS=False 跑完 Cell 9，再次运行此 Cell，对比两者
#
# 额外检验：eigen_regime 的贡献通过对比 FactorCovV（eigen后）和
#           不加 eigen 的 F0 来判断（见下文 compare_eigen 块）

import os

def compute_bias_series(spec_return_dir: Path, spec_risk_dir: Path,
                        etf_uids: list, min_valid: int = 20) -> pd.Series:
    """
    从 SpecReturn 和 SpecRisk 目录计算每日 Bias_t。
    返回 pd.Series(index=date, values=Bias_t)。
    """
    bias_records = []
    for year_dir in sorted(spec_risk_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        for csv_file in sorted(year_dir.glob('*.csv')):
            date_str = csv_file.stem
            date     = pd.to_datetime(date_str, format='%Y%m%d')

            # SpecRisk（年化 bps）
            sk = pd.read_csv(csv_file, index_col=0).iloc[:, 0]

            # SpecReturn（日收益）
            ret_file = spec_return_dir / str(date.year) / f'{date_str}.csv'
            if not ret_file.exists():
                continue
            sr = pd.read_csv(ret_file, index_col=0).iloc[:, 0]

            # 对齐
            common = sk.index.intersection(sr.index)
            if len(common) < min_valid:
                continue

            sk_c = sk.loc[common].values.astype(float)
            sr_c = sr.loc[common].values.astype(float)

            # SpecRisk 是年化 bps，换回日收益单位：σ_daily = σ_annual / sqrt(240*10000)
            sigma = sk_c / (240.0 * 10000.0) ** 0.5
            ok = np.isfinite(sr_c) & np.isfinite(sigma) & (sigma > 0)
            if ok.sum() < min_valid:
                continue

            bias_t = np.sqrt(np.mean((sr_c[ok] / sigma[ok]) ** 2))
            bias_records.append((date, bias_t))

    if not bias_records:
        return pd.Series(dtype=float)
    dates, vals = zip(*bias_records)
    return pd.Series(vals, index=pd.DatetimeIndex(dates), name='Bias').sort_index()


print('=' * 60)
print('Bias 诊断')
print('=' * 60)

bias_series = compute_bias_series(sr_dir, sk_dir, ETF_UIDS)
if bias_series.empty:
    print('SpecRisk 目录为空，请先跑 Cell 9')
else:
    print(f'样本天数:  {len(bias_series)}')
    print(f'Bias 均值: {bias_series.mean():.4f}  (理想≈1.0)')
    print(f'Bias std:  {bias_series.std():.4f}   (越小越稳定)')
    print(f'Bias 分位: 5%={bias_series.quantile(0.05):.3f}  '
          f'25%={bias_series.quantile(0.25):.3f}  '
          f'50%={bias_series.median():.3f}  '
          f'75%={bias_series.quantile(0.75):.3f}  '
          f'95%={bias_series.quantile(0.95):.3f}')

    # 年度分布（帮助判断特定年份是否有问题）
    print('\n按年度 Bias std:')
    for yr, grp in bias_series.groupby(bias_series.index.year):
        print(f'  {yr}: mean={grp.mean():.4f}  std={grp.std():.4f}  n={len(grp)}')

print()
print('提示：')
print('  1. 把 USE_SIZE_BYS 改为 False，重跑 Cell 9 再跑本 Cell → 对比 bys 权重的影响')
print('  2. 把 eigen_regime 调用替换为 F0（注释掉 eigen），重跑 Cell 8 → 对比 eigen 的影响')
print('  3. Bias std 1.006 vs 1.007 差距<0.002，两者均属优秀（行业接受范围 0.9-1.1）')
