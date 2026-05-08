# coding=utf-8
# 探查 API 中所有可用的指标类型和字段，判断是否有个股 mapping
import time, hashlib, json, requests, pandas as pd

APP_KEY = "ljtz-licongcong-app-key-fb96f164f137e823"
SECRET_KEY = "ljtz-licongcong-secret-key-bb576f7dc72b5c92"
SSO_URL = "https://research.citics.com/airesearch/api/sys/theme_app/sso/access_token"
UNIFIED_API_URL = "https://research.citics.com/airesearch/api/sys/theme_app/unified_api"

ts = int(time.time() * 1000)
sign = hashlib.sha256(f"{APP_KEY}{ts}{SECRET_KEY}".encode()).hexdigest()
token = requests.post(SSO_URL, json={"app_key": APP_KEY, "app_sign": sign, "timestamp": ts}).json()["retData"]["access_token"]
print("token ok\n")

def call(api, params=None):
    p = {"access_token": token, "api": api}
    if params: p.update(params)
    return requests.post(UNIFIED_API_URL, json=p).json()

# 1. 全量指标列表，看有哪些 indicator_type
print("=" * 60)
print("① 所有 indicator_type:")
r = call("indicator_theme_list")
df = pd.DataFrame(r.get("retData", []))
if not df.empty and "indicator_type" in df.columns:
    print(df["indicator_type"].value_counts().to_string())
    print(f"\n所有列名: {list(df.columns)}")
    # 看 indicator_related_sector_type 有哪些类型（ETF指数/个股/行业？）
    if "indicator_related_sector_type" in df.columns:
        print("\nindicator_related_sector_type 分布:")
        print(df["indicator_related_sector_type"].value_counts().to_string())
else:
    print("返回:", r)

# 2. 看是否有个股相关的 indicator_type
print("\n" + "=" * 60)
print("② 尝试按'个股'类型查询:")
r2 = call("indicator_theme_list_by_type", {"indicator_type": "个股"})
print("retCode:", r2.get("retCode"), "条数:", len(r2.get("retData", [])))
if r2.get("retData"):
    print(pd.DataFrame(r2["retData"]).head(3).to_string())
