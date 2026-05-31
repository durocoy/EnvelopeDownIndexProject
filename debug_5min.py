"""
next-key 헤더로 페이지네이션 검증
"""
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os, time, requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
APP_KEY    = os.getenv("KIWOOM_APP_KEY")
APP_SECRET = os.getenv("KIWOOM_SECRET_KEY")
BASE_URL   = "https://api.kiwoom.com"
CODE       = "005930"
CUTOFF_DT  = datetime.today() - timedelta(days=365)

def to_int(v):
    return abs(int(str(v).replace('+','').replace(',','')))

resp = requests.post(f"{BASE_URL}/oauth2/token",
    headers={"Content-Type":"application/json;charset=UTF-8"},
    json={"grant_type":"client_credentials","appkey":APP_KEY,"secretkey":APP_SECRET},
    timeout=10)
token = resp.json()["token"]
print(f"토큰 OK\n")

session = requests.Session()

def req(api_id, body, cont_yn="N", next_key=""):
    headers = {
        "Content-Type" : "application/json;charset=UTF-8",
        "Authorization": f"Bearer {token}",
        "api-id"       : api_id,
        "cont-yn"      : cont_yn,
        "next-key"     : next_key,   # ★ cont-key → next-key
    }
    r = session.post(f"{BASE_URL}/api/dostk/chart",
                     headers=headers, json=body, timeout=15)
    r.raise_for_status()
    time.sleep(0.25)
    return r.json(), r.headers

# ── 5분봉 3페이지 수집 테스트 ──
print("[ 5분봉 페이지네이션 3페이지 테스트 ]")
body      = {"stk_cd":CODE,"tic_scope":"5","upd_stkpc_tp":"1"}
all_rows  = []
cont_yn   = "N"
next_key  = ""

for page in range(1, 6):
    data, hdrs = req("ka10080", body, cont_yn, next_key)
    candles    = data.get("stk_min_pole_chart_qry", [])
    cont_yn    = hdrs.get("cont-yn",  "N")
    next_key   = hdrs.get("next-key", "")   # ★ next-key 읽기

    first_tm = candles[0]["cntr_tm"]  if candles else "-"
    last_tm  = candles[-1]["cntr_tm"] if candles else "-"
    last_dt  = datetime.strptime(last_tm, "%Y%m%d%H%M%S") if candles else None

    print(f"  page {page}: {len(candles)}캔들  "
          f"{first_tm[:8]}~{last_tm[:8]}  "
          f"cont-yn={cont_yn}  next-key='{next_key[:20]}...'")

    for c in candles:
        try:
            all_rows.append({
                "datetime": c["cntr_tm"],
                "close"   : to_int(c["cur_prc"]),
                "low"     : to_int(c["low_pric"]),
                "high"    : to_int(c["high_pric"]),
            })
        except:
            continue

    if last_dt and last_dt < CUTOFF_DT:
        print(f"  → cutoff({CUTOFF_DT.strftime('%Y-%m-%d')}) 도달, 중단")
        break
    if cont_yn != "Y" or not next_key:
        print(f"  → 더 이상 페이지 없음, 중단")
        break

print(f"\n총 수집: {len(all_rows)}캔들")
if all_rows:
    dts = [r["datetime"] for r in all_rows]
    print(f"기간: {min(dts)[:8]} ~ {max(dts)[:8]}")
