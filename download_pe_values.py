# coding=utf-8
"""
批量下载 PE 时间序列数据
输入: etf_indicators.xlsx 中的 PE指标列表 (2269个指标)
输出: 每个指数的 PE 时间序列，保存到 Excel / CSV
"""
import time
import hashlib
import json
import re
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

INPUT_FILE = "C:/Users/Admin/Desktop/etf/data/etf_indicators.xlsx"
OUTPUT_DIR = Path("C:/Users/Admin/Desktop/etf/data")
OUTPUT_DIR.mkdir(exist_ok=True)

# 只下载前 N 个，调试完后设为 None 下载全部
MAX_COUNT = 20

# 请求间隔（秒），避免被限流
REQUEST_INTERVAL = 0.3


# ==========================================
# 工具函数
# ==========================================

def generate_signature(app_key, secret_key, timestamp):
    raw_str = f"{app_key}{timestamp}{secret_key}"
    return hashlib.sha256(raw_str.encode()).hexdigest()


def get_access_token():
    timestamp = int(time.time() * 1000)
    app_sign = generate_signature(APP_KEY, SECRET_KEY, timestamp)
    payload = {"app_key": APP_KEY, "app_sign": app_sign, "timestamp": timestamp}
    resp = requests.post(SSO_URL, data=json.dumps(payload), headers={"Content-Type": "application/json"})
    data = resp.json()
    if data.get("retCode") != 0:
        raise RuntimeError(f"获取 token 失败: {data}")
    print("✅ access_token 获取成功")
    return data["retData"]["access_token"]


def call_api(access_token, api_name, params=None):
    payload = {"access_token": access_token, "api": api_name}
    if params:
        payload.update(params)
    resp = requests.post(UNIFIED_API_URL, data=json.dumps(payload), headers={"Content-Type": "application/json"})
    if resp.status_code != 200:
        raise RuntimeError(f"请求失败: {resp.status_code}")
    return resp.json()


def parse_sector_code(code_str):
    """从 {'ETF指数': '000001.SH'} 这类字符串中提取证券代码"""
    if not isinstance(code_str, str):
        return ""
    match = re.search(r"'([0-9A-Za-z.]+\.(SH|SZ|BJ|CSI|OF))'", code_str)
    if match:
        return match.group(1)
    # 备用：提取所有引号内容
    vals = re.findall(r"'([^']+)'", code_str)
    return vals[-1] if vals else code_str


# ==========================================
# 主下载逻辑
# ==========================================

def main():
    # 1. 读取指标列表
    print("📂 读取指标列表...")
    df_list = pd.read_excel(INPUT_FILE, sheet_name="PE指标列表")
    print(f"   共 {len(df_list)} 条指标")

    # 2. 解析证券代码，方便后续命名
    df_list["sec_code"] = df_list["indicator_related_sector_code"].apply(parse_sector_code)
    df_list["sec_name"] = df_list["indicator_related_sector"].apply(
        lambda x: re.findall(r"'([^']+)'", str(x))[-1] if re.findall(r"'([^']+)'", str(x)) else ""
    )

    # 3. 去重（同一指数可能有多个频率，这里按 indicator_frequency 分组处理）
    print("\n频率分布:")
    print(df_list["indicator_frequency"].value_counts().to_string())
    print("\n口径分布:")
    print(df_list["indicator_caliber"].value_counts().to_string())

    # 4. 筛选要下载的行（可按需修改筛选条件）
    # 示例：只下载"周"频率的当期PE
    df_target = df_list[
        (df_list["indicator_frequency"] == "周") &
        (df_list["indicator_caliber"] == "当期")
    ].copy()
    print(f"\n📋 筛选后目标指标数: {len(df_target)}")

    if MAX_COUNT:
        df_target = df_target.head(MAX_COUNT)
        print(f"   （调试模式：只下载前 {MAX_COUNT} 个）")

    # 5. 获取 token
    access_token = get_access_token()

    # 6. 批量下载时间序列
    all_records = []
    total = len(df_target)
    failed = []

    for i, (_, row) in enumerate(df_target.iterrows()):
        ind_id = row["indicator_id"]
        sec_code = row["sec_code"]
        sec_name = row["sec_name"]
        print(f"  [{i+1}/{total}] {sec_code} {sec_name}", end=" ... ")

        try:
            data = call_api(access_token, "indicator_theme_value_by_id", {"indicator_id": ind_id})
            ret_data = data.get("retData", [])
            if ret_data:
                df_val = pd.DataFrame(ret_data)
                df_val["indicator_id"] = ind_id
                df_val["sec_code"] = sec_code
                df_val["sec_name"] = sec_name
                df_val["indicator_frequency"] = row["indicator_frequency"]
                df_val["indicator_caliber"] = row["indicator_caliber"]
                all_records.append(df_val)
                print(f"✅ {len(df_val)} 条")
            else:
                print("⚠️  空数据")
                failed.append(ind_id)
        except Exception as e:
            print(f"❌ {e}")
            failed.append(ind_id)

        time.sleep(REQUEST_INTERVAL)

    # 7. 合并并保存
    if not all_records:
        print("\n❌ 没有下载到任何数据")
        return

    df_all = pd.concat(all_records, ignore_index=True)
    print(f"\n✅ 共下载 {len(df_all)} 条记录，涉及 {df_all['sec_code'].nunique()} 个指数")
    print("列名:", list(df_all.columns))
    print(df_all.head(3).to_string())

    # 保存长表 CSV（全量数据推荐用CSV，不受Excel行数限制）
    csv_path = OUTPUT_DIR / "pe_values_long.csv"
    df_all.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n💾 长表已保存: {csv_path}")

    # 透视为宽表（行=日期，列=指数代码）
    try:
        df_wide = df_all.pivot_table(index="data_date", columns="sec_code", values="data_value", aggfunc="first")
        df_wide.index = pd.to_datetime(df_wide.index)
        df_wide.sort_index(inplace=True)
        xlsx_path = OUTPUT_DIR / "pe_values_wide.xlsx"
        df_wide.to_excel(xlsx_path)
        print(f"💾 宽表已保存: {xlsx_path}  ({df_wide.shape[0]} 行 x {df_wide.shape[1]} 列)")
    except Exception as e:
        print(f"⚠️  宽表转换失败: {e}，长表CSV已保存")

    if failed:
        print(f"\n⚠️  失败的 indicator_id ({len(failed)} 个): {failed[:5]}...")


if __name__ == "__main__":
    main()
