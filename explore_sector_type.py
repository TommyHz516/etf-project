# coding=utf-8
import time, hashlib, json, requests, pandas as pd

APP_KEY = "ljtz-licongcong-app-key-fb96f164f137e823"
SECRET_KEY = "ljtz-licongcong-secret-key-bb576f7dc72b5c92"
SSO_URL = "https://research.citics.com/airesearch/api/sys/theme_app/sso/access_token"
UNIFIED_API_URL = "https://research.citics.com/airesearch/api/sys/theme_app/unified_api"

ts = int(time.time() * 1000)
sign = hashlib.sha256(f"{APP_KEY}{ts}{SECRET_KEY}".encode()).hexdigest()
token = requests.post(SSO_URL, json={"app_key": APP_KEY, "app_sign": sign, "timestamp": ts}).json()["retData"]["access_token"]

def call(api, params=None):
    p = {"access_token": token, "api": api}
    if params: p.update(params)
    return requests.post(UNIFIED_API_URL, json=p).json()

# 抽查几个看起来是个股指标的类型
test_types = ["总市值", "近1周涨跌幅", "净资产收益率ROE", "主题基础池个股访问指数"]

for t in test_types:
    print(f"\n{'='*60}")
    print(f"指标类型: {t}")
    r = call("indicator_theme_list_by_type", {"indicator_type": t})
    data = r.get("retData", [])
    print(f"返回条数: {len(data)}")
    if data:
        df = pd.DataFrame(data)
        print("列名:", list(df.columns))
        # 重点看 sector_code 和 sector_type
        for col in ["indicator_related_sector_type", "indicator_related_sector", "indicator_related_sector_code"]:
            if col in df.columns:
                print(f"\n  [{col}] 前5个值:")
                print(df[col].head(5).to_string())
