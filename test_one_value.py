# coding=utf-8
import time, hashlib, json, requests

APP_KEY = "ljtz-licongcong-app-key-fb96f164f137e823"
SECRET_KEY = "ljtz-licongcong-secret-key-bb576f7dc72b5c92"
SSO_URL = "https://research.citics.com/airesearch/api/sys/theme_app/sso/access_token"
UNIFIED_API_URL = "https://research.citics.com/airesearch/api/sys/theme_app/unified_api"

# 获取token
ts = int(time.time() * 1000)
sign = hashlib.sha256(f"{APP_KEY}{ts}{SECRET_KEY}".encode()).hexdigest()
r = requests.post(SSO_URL, json={"app_key": APP_KEY, "app_sign": sign, "timestamp": ts})
token = r.json()["retData"]["access_token"]
print("token ok")

# 取上证综合指数的PE（第一个指标）
indicator_id = "a764c5f72a975ea4a9083fb597fbe87e31d89d7fca152b3ce36916ce94cc886e"
r2 = requests.post(UNIFIED_API_URL, json={
    "access_token": token,
    "api": "indicator_theme_value_by_id",
    "indicator_id": indicator_id
})
data = r2.json()
print("retCode:", data.get("retCode"))
print("retData 前5条:")
ret = data.get("retData", [])
for row in ret[:5]:
    print(row)
print(f"共 {len(ret)} 条记录")
