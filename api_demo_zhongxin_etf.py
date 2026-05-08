# coding=utf-8
import time
import hashlib
import json
import requests
import pandas as pd

# ==========================================
# 配置常量
# ==========================================
# APP_KEY = "test-app-key-g678d4g35786r2ng453678grn827"
# SECRET_KEY = "test-secret-keyf4jx839t0mh3902tcc90cjf"
APP_KEY = "ljtz-licongcong-app-key-fb96f164f137e823"
SECRET_KEY = "ljtz-licongcong-secret-key-bb576f7dc72b5c92"

# API 接口地址
BASE_URL = "https://research.citics.com"
SSO_URL = f"{BASE_URL}/airesearch/api/sys/theme_app/sso/access_token"
UNIFIED_API_URL = f"{BASE_URL}/airesearch/api/sys/theme_app/unified_api"


# ==========================================
# 定义函数
# ==========================================


def generate_signature(app_key, secret_key, timestamp):
    """
    生成 API 签名
    逻辑: sha256(app_key + timestamp + secret_key)
    """
    raw_str = f"{app_key}{timestamp}{secret_key}"
    return hashlib.sha256(raw_str.encode()).hexdigest()


def get_access_token(app_key, secret_key):
    """
    获取访问令牌 (Access Token)
    """
    # 1. 生成时间戳和签名
    timestamp = int(time.time() * 1000)
    app_sign = generate_signature(app_key, secret_key, timestamp)

    # 2. 构造请求体
    payload = {
        "app_key": app_key,
        "app_sign": app_sign,
        "timestamp": timestamp
    }

    # 3. 发送 POST 请求
    headers = {"Content-Type": "application/json"}
    response = requests.post(SSO_URL, data=json.dumps(payload), headers=headers)

    # 4. 输出响应结果
    response_data = response.json()
    # 根据实际返回结果，retCode 为 0 表示成功
    if response_data.get('retCode') != 0:
        print(f"Error: Failed to retrieve access_token, retCode: {response_data.get('retCode')}")
        print("Response JSON:", response_data)
        exit(1)

    # 5. 解析 access_token
    access_token = response_data.get("retData", {}).get("access_token")
    
    # 6. 检查 token 是否获取成功
    if not access_token:
        print("Error: Failed to retrieve access_token")
        exit(1)
        
    print(f"Success: Retrieved access_token = {access_token}")
    return access_token


def call_unified_api(access_token, api_name, params_dict={}):
    """
    调用统一接口 (Unified API)
    """
    print('-'*50)
    print(f'⭐调用接口: {api_name} params_dict: {params_dict}')
    # 1. 构造请求体
    payload = {
        "access_token": access_token,
        "api": api_name,
    }
    # 3. 添加参数
    payload.update(params_dict)

    # 2. 发送 POST 请求
    headers = {"Content-Type": "application/json"}
    response = requests.post(UNIFIED_API_URL, data=json.dumps(payload), headers=headers)
    # 4. 输出响应结果
    response_data = response.json()
    # 根据实际返回结果，retCode 为 0 表示成功
    if response.status_code != 200:
        print(f"Error: Failed to call unified_api, status_code: {response.status_code}")
        print("Response JSON:", response_data)
        exit(1)

    # 3. 输出响应结果
    print("Unified API Status Code:", response.status_code)
    print("Unified API Response JSON:")
    # 将 response_data.json() 转换为 DataFrame 并打印前10行
    try:
        # 假设有效数据在 retData 中且为列表
        response_df = pd.DataFrame(response_data.get("retData", []))
        print("前10行样例数据:")
        print(response_df.head(10))
    except Exception as e:
        print("转换为 DataFrame 失败:", e)
    
    return response_data


# ==========================================
# 主程序入口
# ==========================================


def main():
    """
    主程序入口
    """
    # 1. 获取 Access Token
    # 如果获取失败，函数内部会直接 exit(1)
    access_token = get_access_token(APP_KEY, SECRET_KEY)

    # 2. 调用业务接口
    call_unified_api(access_token, "indicator_theme_list")

    call_unified_api(access_token, "indicator_theme_list_by_type", {"indicator_type":"市盈率PE"})
    
    call_unified_api(access_token, "indicator_theme_value_by_id", {"indicator_id":"90217a1c2498216d5b56e054205a2ac60910c2d435f1c7b0ed73b181747c8bf6"})

if __name__ == "__main__":
    main()
