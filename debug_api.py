"""
키움 REST API 응답 구조 확인용 디버그 스크립트 v2
upd_stkpc_tp 파라미터 수정
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os, time, json, requests
from dotenv import load_dotenv

load_dotenv()
APP_KEY    = os.getenv("KIWOOM_APP_KEY")
APP_SECRET = os.getenv("KIWOOM_SECRET_KEY")
BASE_URL   = "https://api.kiwoom.com"
TEST_CODE  = "005930"   # 삼성전자

def get_token():
    resp = requests.post(
        f"{BASE_URL}/oauth2/token",
        headers={"Content-Type": "application/json;charset=UTF-8"},
        json={"grant_type": "client_credentials",
              "appkey": APP_KEY, "secretkey": APP_SECRET},
        timeout=10
    )
    resp.raise_for_status()
    return resp.json()["token"]

token = get_token()
print(f"토큰 발급 OK\n")

headers_base = {
    "Content-Type" : "application/json;charset=UTF-8",
    "Authorization": f"Bearer {token}",
    "cont-yn"      : "N",
    "cont-key"     : "",
}

def show_response(label, api_id, body):
    print("=" * 60)
    print(f"[ {api_id} — {label} ]")
    print(f"요청 body: {json.dumps(body, ensure_ascii=False)}")
    print("=" * 60)

    resp = requests.post(
        f"{BASE_URL}/api/dostk/chart",
        headers={**headers_base, "api-id": api_id},
        json=body,
        timeout=15
    )
    print(f"HTTP 상태: {resp.status_code}")
    print(f"응답 헤더: cont-yn={resp.headers.get('cont-yn')}  "
          f"cont-key={resp.headers.get('cont-key','')[:30]}")

    data = resp.json()
    print(f"응답 최상위 키: {list(data.keys())}")

    for k, v in data.items():
        if isinstance(v, list) and len(v) > 0:
            print(f"\n★ 배열 키: '{k}'  (길이: {len(v)})")
            print("첫 번째 항목 전체:")
            print(json.dumps(v[0], ensure_ascii=False, indent=2))
            if len(v) > 1:
                print("두 번째 항목 전체:")
                print(json.dumps(v[1], ensure_ascii=False, indent=2))
            break
        elif isinstance(v, list):
            print(f"  빈 배열 키: '{k}'")
        else:
            print(f"  {k}: {str(v)[:120]}")
    print()
    time.sleep(0.5)

# ── 5분봉 ──
show_response("5분봉", "ka10080", {
    "stk_cd"     : TEST_CODE,
    "tic_scope"  : "5",
    "upd_stkpc_tp": "1",    # ← 수정
})

# ── 일봉 ──
show_response("일봉", "ka10081", {
    "stk_cd"     : TEST_CODE,
    "base_dt"    : "20260519",
    "upd_stkpc_tp": "1",    # ← 수정
})
