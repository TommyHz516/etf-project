# coding=utf-8
# 探查主题与个股的 mapping 接口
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
    r = requests.post(UNIFIED_API_URL, json=p).json()
    return r

# 先拿一个主题的 indicator_id，看 indicator_related_sector 字段结构
print("=" * 60)
print("① 全量列表实际列名和样例:")
r = call("indicator_theme_list")
df = pd.DataFrame(r.get("retData", []))
print("列名:", list(df.columns))
print(f"行数: {len(df)}")
print()
print("② 第一条原始数据:")
print(json.dumps(r["retData"][0], ensure_ascii=False, indent=2))
print()
print("③ 所有列的值分布:")
for col in df.columns:
    vc = df[col].value_counts()
    if len(vc) <= 30:
        print(f"\n  [{col}]")
        print(vc.to_string())

# 尝试可能存在的个股 mapping 接口
print("\n" + "=" * 60)
print("④ 尝试可能的个股 mapping 接口:")
candidate_apis = [
    ("theme_stock_list", {}),
    ("theme_constituent_list", {}),
    ("indicator_theme_stock_list", {}),
    ("stock_theme_list", {}),
]
for api_name, params in candidate_apis:
    r2 = call(api_name, params)
    code = r2.get("retCode")
    cnt = len(r2.get("retData", []) or [])
    print(f"  {api_name}: retCode={code}, 条数={cnt}")
    if code == 0 and cnt > 0:
        print("  ✅ 有数据!", r2["retData"][:2])
