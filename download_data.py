# coding=utf-8
"""
中信证券 ETF 指标数据下载脚本
功能：获取所有主题指标列表，并批量下载指标数值，保存到 Excel
"""
import time
import hashlib
import json
import requests
import pandas as pd
from pathlib import Path

# ==========================================
# 配置
# ==========================================
APP_KEY = "ljtz-licongcong-app-key-fb96f164f137e823"
SECRET_KEY = "ljtz-licongcong-secret-key-bb576f7dc72b5c92"

BASE_URL = "https://research.citics.com"
SSO_URL = f"{BASE_URL}/airesearch/api/sys/theme_app/sso/access_token"
UNIFIED_API_URL = f"{BASE_URL}/airesearch/api/sys/theme_app/unified_api"

# 输出目录
OUTPUT_DIR = Path("C:/Users/Admin/Desktop/etf/data")
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# 基础函数
# ==========================================

def generate_signature(app_key, secret_key, timestamp):
    raw_str = f"{app_key}{timestamp}{secret_key}"
    return hashlib.sha256(raw_str.encode()).hexdigest()


def get_access_token():
    timestamp = int(time.time() * 1000)
    app_sign = generate_signature(APP_KEY, SECRET_KEY, timestamp)
    payload = {"app_key": APP_KEY, "app_sign": app_sign, "timestamp": timestamp}
    headers = {"Content-Type": "application/json"}
    resp = requests.post(SSO_URL, data=json.dumps(payload), headers=headers)
    data = resp.json()
    if data.get("retCode") != 0:
        raise RuntimeError(f"获取 token 失败: {data}")
    token = data["retData"]["access_token"]
    print(f"✅ 获取 access_token 成功")
    return token


def call_api(access_token, api_name, params=None):
    payload = {"access_token": access_token, "api": api_name}
    if params:
        payload.update(params)
    headers = {"Content-Type": "application/json"}
    resp = requests.post(UNIFIED_API_URL, data=json.dumps(payload), headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(f"接口请求失败: {resp.status_code}")
    return resp.json()


# ==========================================
# 下载任务
# ==========================================

def download_indicator_list(access_token):
    """下载所有主题指标列表"""
    print("\n📋 正在获取指标列表...")
    data = call_api(access_token, "indicator_theme_list")
    ret_data = data.get("retData", [])
    if not ret_data:
        print("⚠️  返回数据为空，原始响应:", data)
        return pd.DataFrame()
    df = pd.DataFrame(ret_data)
    print(f"   共获取 {len(df)} 条指标")
    print(df.head())
    return df


def download_indicator_list_by_type(access_token, indicator_type):
    """按类型下载指标列表"""
    print(f"\n📋 正在获取类型 [{indicator_type}] 的指标列表...")
    data = call_api(access_token, "indicator_theme_list_by_type", {"indicator_type": indicator_type})
    ret_data = data.get("retData", [])
    if not ret_data:
        print("⚠️  返回数据为空，原始响应:", data)
        return pd.DataFrame()
    df = pd.DataFrame(ret_data)
    print(f"   共获取 {len(df)} 条指标")
    return df


def download_indicator_value(access_token, indicator_id, indicator_name=""):
    """下载单个指标的数值数据"""
    data = call_api(access_token, "indicator_theme_value_by_id", {"indicator_id": indicator_id})
    ret_data = data.get("retData", [])
    if not ret_data:
        return pd.DataFrame()
    df = pd.DataFrame(ret_data)
    if indicator_name:
        df["indicator_name"] = indicator_name
    return df


def batch_download_values(access_token, indicator_df, id_col="indicator_id", name_col=None, max_count=None):
    """
    批量下载指标数值
    - indicator_df: 包含指标ID列的 DataFrame
    - id_col: 指标ID的列名
    - name_col: 指标名称的列名（可选）
    - max_count: 最多下载几条（None 表示全部）
    """
    if id_col not in indicator_df.columns:
        print(f"⚠️  列 '{id_col}' 不存在，可用列: {list(indicator_df.columns)}")
        return pd.DataFrame()

    ids = indicator_df[id_col].dropna().unique().tolist()
    if max_count:
        ids = ids[:max_count]

    print(f"\n📥 批量下载指标数值，共 {len(ids)} 个指标...")
    all_dfs = []
    for i, ind_id in enumerate(ids):
        name = ""
        if name_col and name_col in indicator_df.columns:
            row = indicator_df[indicator_df[id_col] == ind_id]
            name = row[name_col].values[0] if len(row) > 0 else ""
        print(f"   [{i+1}/{len(ids)}] {name or ind_id[:16]}...", end=" ")
        try:
            df = download_indicator_value(access_token, ind_id, name)
            if not df.empty:
                df["indicator_id"] = ind_id
                all_dfs.append(df)
                print(f"✅ {len(df)} 条")
            else:
                print("⚠️  空数据")
        except Exception as e:
            print(f"❌ 失败: {e}")
        time.sleep(0.2)  # 避免请求过快

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        print(f"\n✅ 批量下载完成，共 {len(combined)} 条记录")
        return combined
    return pd.DataFrame()


def save_to_excel(dfs_dict, filename="etf_data.xlsx"):
    """将多个 DataFrame 保存到 Excel 不同 Sheet"""
    output_path = OUTPUT_DIR / filename
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for sheet_name, df in dfs_dict.items():
            if df is not None and not df.empty:
                df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
                print(f"   ✅ Sheet [{sheet_name}]: {len(df)} 行")
    print(f"\n💾 数据已保存到: {output_path}")
    return output_path


# ==========================================
# 主程序
# ==========================================

def main():
    # 1. 获取 Token
    access_token = get_access_token()

    # 2. 获取全量指标列表
    df_all = download_indicator_list(access_token)

    # 3. 按类型获取（可修改 indicator_type）
    df_pe = download_indicator_list_by_type(access_token, "市盈率PE")

    # 4. 批量下载指标数值
    #    先看看 df_all 里指标ID的列名叫什么，再传入
    print("\n指标列表的列名:", list(df_all.columns) if not df_all.empty else "（空）")

    # 自动猜测 ID 列名（常见命名）
    id_col_candidates = ["indicator_id", "id", "indicatorId", "INDICATOR_ID"]
    name_col_candidates = ["indicator_name", "name", "indicatorName", "INDICATOR_NAME"]

    id_col = next((c for c in id_col_candidates if c in df_all.columns), None)
    name_col = next((c for c in name_col_candidates if c in df_all.columns), None)

    df_values = pd.DataFrame()
    if id_col and not df_all.empty:
        # max_count=10 先试下载前10个，确认数据格式后去掉限制
        df_values = batch_download_values(access_token, df_all, id_col=id_col, name_col=name_col, max_count=10)
    else:
        print("⚠️  未找到指标ID列，请手动指定 id_col 参数")

    # 5. 保存到 Excel
    save_to_excel({
        "全量指标列表": df_all,
        "PE指标列表": df_pe,
        "指标数值(前10)": df_values,
    }, filename="etf_indicators.xlsx")


if __name__ == "__main__":
    main()
