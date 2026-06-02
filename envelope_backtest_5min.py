"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 5분봉 백테스팅  v4               ║
║   키움 REST API  (macOS / Linux / Windows 모두 가능)         ║
║                                                              ║
║   수정 이력 v3→v4                                            ║
║     · 손절 후 동일 종목 30캔들(=150분) 재진입 금지            ║
║       (하락 추세 종목 연속 손절 방지)                         ║
║     · 5분봉 실제 제공 기간 3개월로 수정                       ║
║       (키움 API 실제 기준: ~65거래일)                         ║
║                                                              ║
║   .env 파일                                                  ║
║     KIWOOM_APP_KEY=...                                       ║
║     KIWOOM_SECRET_KEY=...                                    ║
╚══════════════════════════════════════════════════════════════╝
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import os, time, requests
import pandas as pd
import numpy as np
import FinanceDataReader as fdr
from datetime import datetime, timedelta
from pathlib import Path
from dotenv import load_dotenv
import warnings

warnings.filterwarnings('ignore')

load_dotenv()
APP_KEY    = os.getenv("KIWOOM_APP_KEY")
APP_SECRET = os.getenv("KIWOOM_SECRET_KEY")
MOCK       = False

if not APP_KEY or not APP_SECRET:
    raise SystemExit("⚠  .env 에 KIWOOM_APP_KEY / KIWOOM_SECRET_KEY 를 확인하세요.")

BASE_URL = "https://mockapi.kiwoom.com" if MOCK else "https://api.kiwoom.com"

# ──────────────────────────────────────────
#  전략 파라미터
# ──────────────────────────────────────────
PERIOD           = 20
PERCENT          = 20
PHASE1_TARGET    = 7.0
STOP_LOSS        = -10.0
MAX_CANDLES      = 108       # 최대 보유 캔들 수 (9일 × 12캔들/시간 × 시간)
COOLDOWN_CANDLES = 30        # ★ 손절 후 재진입 금지 캔들 수 (30 × 5분 = 150분)
MARKET_TICKER    = 'KS11'
MARKET_MA_PERIOD = 20
VOL_FILTER_MIN   = 3_000    # 거래대금 단위: 백만원 (30억)

TODAY     = datetime.today()
END_DATE  = TODAY.strftime('%Y%m%d')
# ★ 실제 5분봉 제공 기간 약 3개월 (65거래일)
CUTOFF_DT = TODAY - timedelta(days=95)
CACHE_DIR = Path("market_data/cache_5min")
RESULTS_DIR = Path("results/backtests")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def to_int(v) -> int:
    return abs(int(str(v).replace('+', '').replace(',', '')))

def log(msg: str):
    print(msg, flush=True)


# ──────────────────────────────────────────
#  키움 REST API 클래스
# ──────────────────────────────────────────
class KiwoomREST:

    TR_DELAY = 0.21

    def __init__(self):
        self.token     = None
        self.token_exp = None
        self.session   = requests.Session()

    def login(self):
        resp = self.session.post(
            f"{BASE_URL}/oauth2/token",
            headers={"Content-Type": "application/json;charset=UTF-8"},
            json={"grant_type": "client_credentials",
                  "appkey": APP_KEY, "secretkey": APP_SECRET},
            timeout=10
        )
        resp.raise_for_status()
        data           = resp.json()
        self.token     = data["token"]
        expires_in     = int(data.get("expires_in", 86400))
        self.token_exp = time.time() + expires_in - 60
        log(f"  토큰 발급 완료 (만료까지 {expires_in // 3600}시간)")

    def _ensure_token(self):
        if self.token is None or time.time() >= self.token_exp:
            self.login()

    def _request(self, api_id: str, body: dict,
                 cont_yn: str = "N", next_key: str = "") -> tuple:
        self._ensure_token()
        headers = {
            "Content-Type" : "application/json;charset=UTF-8",
            "Authorization": f"Bearer {self.token}",
            "api-id"       : api_id,
            "cont-yn"      : cont_yn,
            "next-key"     : next_key,
        }
        resp = self.session.post(
            f"{BASE_URL}/api/dostk/chart",
            headers=headers, json=body, timeout=15
        )
        resp.raise_for_status()
        time.sleep(self.TR_DELAY)
        return resp.json(), resp.headers

    # ── 5분봉 (ka10080) ──
    def get_min5(self, code: str, use_cache: bool = True) -> pd.DataFrame:
        cache_path = CACHE_DIR / f"{code}_5min.parquet"

        if use_cache and cache_path.exists():
            if datetime.fromtimestamp(cache_path.stat().st_mtime).date() == TODAY.date():
                try:
                    return pd.read_parquet(cache_path)
                except Exception:
                    pass

        body     = {"stk_cd": code, "tic_scope": "5", "upd_stkpc_tp": "1"}
        all_rows = []
        cont_yn  = "N"
        next_key = ""

        for _ in range(20):   # 3개월치 ≈ 8~10페이지
            try:
                data, hdrs = self._request("ka10080", body, cont_yn, next_key)
            except Exception as e:
                break

            candles = data.get("stk_min_pole_chart_qry", [])
            if not candles:
                break

            reached_cutoff = False
            for c in candles:
                try:
                    dt_obj = datetime.strptime(c["cntr_tm"], "%Y%m%d%H%M%S")
                    if dt_obj < CUTOFF_DT:
                        reached_cutoff = True
                        break
                    all_rows.append({
                        "datetime": dt_obj,
                        "open"    : to_int(c["open_pric"]),
                        "high"    : to_int(c["high_pric"]),
                        "low"     : to_int(c["low_pric"]),
                        "close"   : to_int(c["cur_prc"]),
                        "volume"  : to_int(c["trde_qty"]),
                    })
                except Exception:
                    continue

            if reached_cutoff:
                break

            cont_yn  = hdrs.get("cont-yn",  "N")
            next_key = hdrs.get("next-key", "")
            if cont_yn != "Y" or not next_key:
                break

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        df = df.set_index("datetime").sort_index()
        df = df[~df.index.duplicated(keep='first')]

        if len(df) > 0:
            try:
                df.to_parquet(cache_path)
            except Exception:
                pass
        return df

    # ── 일봉 (ka10081) ──
    def get_daily(self, code: str, count: int = 80) -> pd.DataFrame:
        body     = {"stk_cd": code, "base_dt": END_DATE, "upd_stkpc_tp": "1"}
        all_rows = []
        cont_yn  = "N"
        next_key = ""

        for _ in range(3):
            try:
                data, hdrs = self._request("ka10081", body, cont_yn, next_key)
            except Exception:
                break

            for c in data.get("stk_dt_pole_chart_qry", []):
                try:
                    all_rows.append({
                        "date"      : c["dt"],
                        "open"      : to_int(c["open_pric"]),
                        "high"      : to_int(c["high_pric"]),
                        "low"       : to_int(c["low_pric"]),
                        "close"     : to_int(c["cur_prc"]),
                        "volume"    : to_int(c["trde_qty"]),
                        "trde_prica": to_int(c.get("trde_prica", 0)),
                    })
                except Exception:
                    continue

            if len(all_rows) >= count:
                break

            cont_yn  = hdrs.get("cont-yn",  "N")
            next_key = hdrs.get("next-key", "")
            if cont_yn != "Y" or not next_key:
                break

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows[:count])
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["date"]).set_index("date").sort_index()
        df = df[~df.index.duplicated(keep='first')]
        return df


# ──────────────────────────────────────────
#  백테스팅 엔진
# ──────────────────────────────────────────
def backtest_5min(code: str, name: str,
                  daily: pd.DataFrame,
                  min5: pd.DataFrame,
                  market_ok: pd.Series) -> list:

    if len(daily) < PERIOD or len(min5) < 10:
        return []

    avg_tv = daily["trde_prica"].rolling(20).mean().iloc[-1]
    if pd.isna(avg_tv) or avg_tv < VOL_FILTER_MIN:
        return []

    daily = daily.copy()
    daily["env"] = daily["close"].rolling(PERIOD).mean() * (1 - PERCENT / 100)
    env_series   = daily["env"].dropna()

    trades             = []
    pos                = None
    cooldown_remaining = 0   # ★ 손절 후 재진입 금지 카운터

    for dt, row in min5.iterrows():
        date_key = pd.Timestamp(dt.date())

        # ★ 쿨다운 카운트다운
        if cooldown_remaining > 0:
            cooldown_remaining -= 1

        # 시장 필터 (포지션 없을 때만)
        if pos is None:
            try:
                if not market_ok.loc[date_key]:
                    continue
            except KeyError:
                continue

        try:
            env = env_series.asof(date_key)
        except Exception:
            continue
        if pd.isna(env) or env <= 0:
            continue

        low   = row["low"]
        high  = row["high"]
        close = row["close"]

        # ── 진입 ──
        if pos is None:
            # ★ 쿨다운 중이면 진입 금지
            if cooldown_remaining > 0:
                continue
            if low <= env:
                pos = {
                    "entry_dt"   : dt,
                    "entry_price": max(low, env),
                    "candles"    : 0,
                }
            continue   # 다음 캔들로

        # ── 청산 ──
        pos["candles"] += 1
        ep       = pos["entry_price"]
        high_ret = (high  / ep - 1) * 100
        low_ret  = (low   / ep - 1) * 100

        xp, reason = None, None

        if low_ret <= STOP_LOSS:
            xp, reason             = ep * (1 + STOP_LOSS / 100), f"{STOP_LOSS:.0f}% 손절"
            cooldown_remaining     = COOLDOWN_CANDLES   # ★ 쿨다운 시작
        elif high_ret >= PHASE1_TARGET:
            xp, reason             = ep * (1 + PHASE1_TARGET / 100), f"+{PHASE1_TARGET:.0f}% 익절"
        elif pos["candles"] >= MAX_CANDLES:
            xp, reason             = close, f"{MAX_CANDLES}캔들 만기청산"

        if xp:
            trades.append({
                "code"        : code,
                "name"        : name,
                "entry_dt"    : pos["entry_dt"].strftime("%Y-%m-%d %H:%M"),
                "exit_dt"     : dt.strftime("%Y-%m-%d %H:%M"),
                "hold_candles": pos["candles"],
                "hold_hours"  : round(pos["candles"] * 5 / 60, 1),
                "entry_price" : round(ep, 1),
                "exit_price"  : round(xp, 1),
                "return_pct"  : round((xp / ep - 1) * 100, 2),
                "exit_reason" : reason,
                "env_level"   : round(env, 1),
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    log("=" * 66)
    log("  KOSPI EnvelopeDown 5분봉 백테스팅  (키움 REST API)  v4")
    log(f"  기간   : {CUTOFF_DT.strftime('%Y-%m-%d')} ~ {TODAY.strftime('%Y-%m-%d')}  (약 3개월)")
    log(f"  진입가 : max(5분봉 저가, EnvelopeDown)  — 터치 즉시")
    log(f"  청산   : +{PHASE1_TARGET:.0f}% 익절  /  {STOP_LOSS:.0f}% 손절  /  {MAX_CANDLES}캔들 만기")
    log(f"  쿨다운 : 손절 후 {COOLDOWN_CANDLES}캔들({COOLDOWN_CANDLES*5}분) 재진입 금지")
    log(f"  필터   : 거래대금 30억↑  |  KOSPI ≥ MA{MARKET_MA_PERIOD}")
    log(f"  캐시   : {CACHE_DIR}/")
    log("=" * 66)

    # 캐시 초기화 (매번 새로 수집)
    old_caches = list(CACHE_DIR.glob("*.parquet"))
    if old_caches:
        log(f"\n  기존 캐시 {len(old_caches)}개 삭제 후 재수집...")
        for f in old_caches:
            f.unlink()

    kw = KiwoomREST()

    log("\n[1/4] 토큰 발급...")
    kw.login()

    log("\n[2/4] 시장 필터 (KOSPI MA20)...")
    mkt = fdr.DataReader(MARKET_TICKER,
                         (TODAY - timedelta(days=150)).strftime('%Y-%m-%d'),
                         TODAY.strftime('%Y-%m-%d'))
    mkt.columns = [c.lower() for c in mkt.columns]
    mkt = mkt.sort_index()
    mkt["ma"] = mkt["close"].rolling(MARKET_MA_PERIOD).mean()
    mkt["ok"] = mkt["close"] >= mkt["ma"]
    market_ok = mkt["ok"]
    log(f"    KOSPI {len(mkt)}일  "
        f"상승장 {int(mkt['ok'].sum())}일 / 하락장 {int((~mkt['ok']).sum())}일")

    log("\n[3/4] 종목 리스트...")
    listing  = fdr.StockListing("KOSPI")
    listing.columns = [c.strip() for c in listing.columns]
    code_col = next((c for c in listing.columns if "code" in c.lower()), None)
    name_col = next((c for c in listing.columns if "name" in c.lower()), None)
    tickers  = list(zip(
        listing[code_col].astype(str).str.zfill(6),
        listing[name_col].astype(str)
    ))
    log(f"    → {len(tickers)}개 종목")

    log(f"\n[4/4] 5분봉 수집 및 백테스팅...")
    log(f"      10종목마다 진행 상황 출력\n")
    all_trades, skip = [], 0
    t_start = time.time()

    for i, (code, name) in enumerate(tickers, 1):
        if i % 10 == 1:
            elapsed = time.time() - t_start
            eta = (elapsed / i * (len(tickers) - i)) / 60 if i > 1 else 0
            log(f"  [{i:>3}/{len(tickers)}]  경과 {elapsed/60:.1f}분  "
                f"남은시간 약 {eta:.0f}분  |  누적 거래 {len(all_trades)}건")

        daily = kw.get_daily(code, count=80)
        if daily is None or len(daily) < PERIOD:
            skip += 1
            continue

        avg_tv = daily["trde_prica"].rolling(20).mean().iloc[-1]
        if pd.isna(avg_tv) or avg_tv < VOL_FILTER_MIN:
            skip += 1
            continue

        min5 = kw.get_min5(code, use_cache=True)
        if min5 is None or len(min5) < 10:
            skip += 1
            continue

        trades = backtest_5min(code, name, daily, min5, market_ok)
        if trades:
            wr = sum(1 for t in trades if t['return_pct'] > 0) / len(trades) * 100
            log(f"    ★ {code} {name:<12} → {len(trades)}건  승률 {wr:.0f}%")
        all_trades.extend(trades)

    elapsed_total = (time.time() - t_start) / 60
    log(f"\n  완료  |  소요 {elapsed_total:.1f}분  |  "
        f"거래 {len(all_trades)}건  |  건너뜀 {skip}개")

    if not all_trades:
        log("\n⚠  거래 없음."); return

    # ── 결과 분석 ──
    res   = pd.DataFrame(all_trades).sort_values("entry_dt")
    total = len(res)
    wins  = res[res["return_pct"] > 0]
    loss  = res[res["return_pct"] <= 0]
    wr    = len(wins) / total * 100
    avg_r = res["return_pct"].mean()
    avg_w = wins["return_pct"].mean() if len(wins) else 0
    avg_l = loss["return_pct"].mean() if len(loss) else 0
    pf    = (wins["return_pct"].sum() / abs(loss["return_pct"].sum())
             if len(loss) and loss["return_pct"].sum() != 0 else float("inf"))

    res["month"] = res["entry_dt"].str[:7]
    monthly = res.groupby("month").agg(
        건수    =("return_pct", "count"),
        승률    =("return_pct", lambda x: round((x > 0).mean() * 100, 1)),
        평균수익=("return_pct", "mean"),
    ).round(2)
    ec = res["exit_reason"].value_counts().to_string()

    summary = f"""
{'='*66}
  📊 5분봉 백테스팅 결과  v4  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: {CUTOFF_DT.strftime('%Y-%m-%d')} ~ {TODAY.strftime('%Y-%m-%d')} KOSPI
  진입: 5분봉 저가 터치 즉시  |  손절 후 {COOLDOWN_CANDLES}캔들 쿨다운
  +{PHASE1_TARGET:.0f}% 익절  /  {STOP_LOSS:.0f}% 손절  /  {MAX_CANDLES}캔들 만기청산
{'='*66}
  총 거래 수         {total:>5} 건
  승  률             {wr:>5.1f} %
  평균 수익률        {avg_r:>+5.2f} %
  평균 수익 (WIN)    {avg_w:>+5.2f} %
  평균 손실 (LOSE)   {avg_l:>+5.2f} %
  최대 수익          {res['return_pct'].max():>+5.2f} %
  최대 손실          {res['return_pct'].min():>+5.2f} %
  평균 보유 시간     {res['hold_hours'].mean():>5.1f} 시간
  Profit Factor      {pf:>5.2f}

  ── 월별 성과 ──────────────────────────────────
{monthly.to_string()}

  ── 청산 사유 ──────────────────────────────────
{ec}

  ── 수익률 구간 분포 ───────────────────────────
  +7%        {int((res['return_pct']>=7).sum()):>4}건  ({(res['return_pct']>=7).mean()*100:.1f}%)
  0%~+7%     {int(((res['return_pct']>=0)&(res['return_pct']<7)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<7)).mean()*100:.1f}%)
  -10%~0%    {int(((res['return_pct']>=-10)&(res['return_pct']<0)).sum()):>4}건  ({((res['return_pct']>=-10)&(res['return_pct']<0)).mean()*100:.1f}%)
  -10% 미만  {int((res['return_pct']<-10).sum()):>4}건  ({(res['return_pct']<-10).mean()*100:.1f}%)
{'='*66}
"""
    log(summary)

    cols = ["name","code","entry_dt","exit_dt","hold_hours",
            "entry_price","exit_price","return_pct","exit_reason"]
    log("  🏆 수익 TOP 10")
    log(res.nlargest(10, "return_pct")[cols].to_string(index=False))
    log("")
    log("  ⚠  손실 WORST 10")
    log(res.nsmallest(10, "return_pct")[cols].to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / "backtest_5min_result.csv"
    summary_path = RESULTS_DIR / "backtest_5min_summary.txt"
    res.to_csv(result_path, index=False, encoding="utf-8-sig")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + res.nlargest(10,"return_pct")[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + res.nsmallest(10,"return_pct")[cols].to_string(index=False))

    log(f"\n  💾 {result_path} ({total}행) / {summary_path} 저장")
    log("=" * 66)


if __name__ == "__main__":
    main()
