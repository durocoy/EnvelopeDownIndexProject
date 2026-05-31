"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 일봉 백테스팅  v8                ║
║                                                              ║
║   전략                                                       ║
║     · 진입 필터 : 최근 45일 이내 상한가(+29%↑) 종목          ║
║     · 익절      : 고가 +10% 도달 시 즉시                     ║
║     · 손절      : 저가 -5% 도달 시 즉시                      ║
║     · 만기      : 10일 초과 시 종가 청산                     ║
║                                                              ║
║   v7 대비 변경                                               ║
║     · Phase 구분 제거 (단일 청산 구조)                        ║
║     · 손절 -5% 추가                                          ║
║     · 만기 2일 → 10일                                        ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v8.py
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import pandas as pd
import numpy as np
import FinanceDataReader as fdr
from datetime import datetime, timedelta
from tqdm import tqdm
import warnings, time

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────
#  파라미터
# ──────────────────────────────────────────
PERIOD          = 20
PERCENT         = 20
TOUCH_MARGIN    = 1.0       # 저가 터치 허용 오차 (%)

TARGET          = 10.0      # 익절 목표 (%)
STOP_LOSS       = -15.0     # 손절 기준 (%)
MAX_HOLD        = 10        # 최대 보유일 (초과 시 종가 청산)

ULIMIT_DAYS     = 45        # 상한가 조회 기간 (일)
ULIMIT_PCT      = 29.0      # 상한가 기준 (%)

VOL_FILTER_DAYS = 20
VOL_FILTER_MIN  = 3_000_000_000   # 30억

MARKET_TICKER    = 'KS11'
MARKET_MA_PERIOD = 20

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=365*3 + 90)).strftime('%Y-%m-%d')
SIG_START  = (TODAY - timedelta(days=365*3)).strftime('%Y-%m-%d')


# ──────────────────────────────────────────
#  헬퍼
# ──────────────────────────────────────────
def envelope_down(close: pd.Series) -> pd.Series:
    return close.rolling(PERIOD).mean() * (1 - PERCENT / 100)

def avg_trading_value(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (close * volume).rolling(VOL_FILTER_DAYS).mean()

def has_upper_limit(df: pd.DataFrame, ref_date: pd.Timestamp) -> bool:
    """ref_date 기준 ULIMIT_DAYS 이내에 상한가(+ULIMIT_PCT%) 캔들 여부"""
    cutoff = ref_date - timedelta(days=ULIMIT_DAYS)
    window = df[(df.index >= cutoff) & (df.index < ref_date)].copy()
    if len(window) < 2:
        return False
    window['prev_close'] = window['close'].shift(1)
    window['chg_pct']    = (window['close'] / window['prev_close'] - 1) * 100
    return bool((window['chg_pct'] >= ULIMIT_PCT).any())


# ──────────────────────────────────────────
#  종목 백테스팅
# ──────────────────────────────────────────
def backtest_ticker(code: str, name: str,
                    market_ok: pd.Series) -> list:
    try:
        df = fdr.DataReader(code, START_DATE, END_DATE)
    except Exception:
        return []

    if df is None or len(df) < PERIOD + VOL_FILTER_DAYS + 5:
        return []

    df.columns = [c.lower() for c in df.columns]
    if not {'close', 'high', 'low', 'volume'}.issubset(df.columns):
        return []

    df = df.sort_index()
    df['env']     = envelope_down(df['close'])
    df['avg_val'] = avg_trading_value(df['close'], df['volume'])

    trades = []
    pos    = None

    sig_df = df[df.index >= SIG_START]

    for date, row in sig_df.iterrows():
        if pd.isna(row['env']) or pd.isna(row['avg_val']):
            continue

        close   = row['close']
        high    = row['high']
        low     = row['low']
        env     = row['env']
        avg_val = row['avg_val']

        # ════════════════════════════════
        #  진입
        # ════════════════════════════════
        if pos is None:
            # 시장 필터
            try:
                if not market_ok.loc[date]:
                    continue
            except KeyError:
                continue

            # 저가 밴드 터치 + 종가 회복
            if not (low <= env * (1 + TOUCH_MARGIN/100) and
                    close >= env * (1 - 3.0/100)):
                continue

            # 거래대금 필터
            if avg_val < VOL_FILTER_MIN:
                continue

            # 상한가 필터
            if not has_upper_limit(df, date):
                continue

            pos = {
                'entry_date' : date,
                'entry_price': max(low, env),
            }
            continue

        # ════════════════════════════════
        #  청산
        # ════════════════════════════════
        hold     = (date - pos['entry_date']).days
        ep       = pos['entry_price']
        high_ret = (high  / ep - 1) * 100
        low_ret  = (low   / ep - 1) * 100

        xp, reason = None, None

        # 우선순위: 손절 > 익절 > 만기
        # (같은 캔들에서 둘 다 터치 시 손절 우선 — 보수적 가정)
        if low_ret <= STOP_LOSS:
            xp     = ep * (1 + STOP_LOSS / 100)
            reason = f'{STOP_LOSS:.0f}% 손절'

        elif high_ret >= TARGET:
            xp     = ep * (1 + TARGET / 100)
            reason = f'+{TARGET:.0f}% 익절'

        elif hold >= MAX_HOLD:
            xp     = close
            reason = f'{MAX_HOLD}일 만기청산'

        if xp:
            ret = (xp / ep - 1) * 100
            trades.append({
                'code'        : code,
                'name'        : name,
                'entry_date'  : pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date'   : date.strftime('%Y-%m-%d'),
                'hold_days'   : hold,
                'entry_price' : round(ep, 1),
                'exit_price'  : round(xp, 1),
                'return_pct'  : round(ret, 2),
                'exit_reason' : reason,
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 66)
    print("  KOSPI EnvelopeDown 일봉 백테스팅  v8")
    print(f"  신호 기간  : {SIG_START} ~ {END_DATE}  (3년)")
    print(f"  진입 필터  : 최근 {ULIMIT_DAYS}일 이내 상한가(+{ULIMIT_PCT:.0f}%↑) 종목")
    print(f"  익절       : +{TARGET:.0f}%   손절: {STOP_LOSS:.0f}%   만기: {MAX_HOLD}일")
    print(f"  거래대금   : 30억↑  |  KOSPI ≥ MA{MARKET_MA_PERIOD}")
    print("=" * 66)

    # 시장 필터
    print("\n[1/3] 시장 필터 (KOSPI MA20)...")
    mkt = fdr.DataReader(MARKET_TICKER,
                         (TODAY - timedelta(days=365*3+90)).strftime('%Y-%m-%d'),
                         END_DATE)
    mkt.columns = [c.lower() for c in mkt.columns]
    mkt = mkt.sort_index()
    mkt['ma'] = mkt['close'].rolling(MARKET_MA_PERIOD).mean()
    mkt['ok'] = mkt['close'] >= mkt['ma']
    market_ok = mkt['ok']
    print(f"    KOSPI {len(mkt)}일  "
          f"상승장 {int(mkt['ok'].sum())}일 / 하락장 {int((~mkt['ok']).sum())}일")

    # 종목 리스트
    print("\n[2/3] 종목 리스트...")
    listing  = fdr.StockListing('KOSPI')
    listing.columns = [c.strip() for c in listing.columns]
    code_col = next((c for c in listing.columns if 'code' in c.lower()), None)
    name_col = next((c for c in listing.columns if 'name' in c.lower()), None)
    tickers  = list(zip(
        listing[code_col].astype(str).str.zfill(6),
        listing[name_col].astype(str)
    ))
    print(f"    → {len(tickers)}개 종목")

    # 백테스팅
    print(f"\n[3/3] 백테스팅 중 (약 {max(1, len(tickers)//60)}분 소요)...")
    all_trades, skip = [], 0

    for code, name in tqdm(tickers, ncols=72):
        t = backtest_ticker(code, name, market_ok)
        all_trades.extend(t)
        if not t:
            skip += 1
        time.sleep(0.03)

    print(f"    → 거래 {len(all_trades)}건  |  건너뜀 {skip}개")

    if not all_trades:
        print("\n⚠  거래 없음."); return

    # 결과 분석
    res   = pd.DataFrame(all_trades).sort_values('entry_date')
    total = len(res)
    wins  = res[res['return_pct'] > 0]
    loss  = res[res['return_pct'] <= 0]
    wr    = len(wins) / total * 100
    avg_r = res['return_pct'].mean()
    avg_w = wins['return_pct'].mean() if len(wins) else 0
    avg_l = loss['return_pct'].mean() if len(loss) else 0
    pf    = (wins['return_pct'].sum() / abs(loss['return_pct'].sum())
             if len(loss) and loss['return_pct'].sum() != 0 else float('inf'))

    res['year'] = res['entry_date'].str[:4]
    yearly = res.groupby('year').agg(
        거래수  = ('return_pct', 'count'),
        승률    = ('return_pct', lambda x: round((x > 0).mean() * 100, 1)),
        평균수익 = ('return_pct', 'mean'),
        중앙값  = ('return_pct', 'median'),
    ).round(2)

    ec = res['exit_reason'].value_counts().to_string()

    # 보유일별 성과
    hold_stat = res.groupby('hold_days').agg(
        건수 = ('return_pct', 'count'),
        승률 = ('return_pct', lambda x: round((x > 0).mean() * 100, 1)),
        평균 = ('return_pct', 'mean'),
    ).round(2)

    summary = f"""
{'='*66}
  📊 일봉 백테스팅 결과  v8  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 3년 KOSPI  |  상한가 {ULIMIT_DAYS}일 이내 종목만
  익절 +{TARGET:.0f}%  |  손절 {STOP_LOSS:.0f}%  |  만기 {MAX_HOLD}일
{'='*66}
  총 거래 수          {total:>5} 건
  승  률              {wr:>5.1f} %
  평균 수익률         {avg_r:>+5.2f} %
  중앙값              {res['return_pct'].median():>+5.2f} %
  평균 수익 (WIN)     {avg_w:>+5.2f} %
  평균 손실 (LOSE)    {avg_l:>+5.2f} %
  최대 수익           {res['return_pct'].max():>+5.2f} %
  최대 손실           {res['return_pct'].min():>+5.2f} %
  평균 보유일         {res['hold_days'].mean():>5.1f} 일
  Profit Factor       {pf:>5.2f}

  ── 연도별 성과 ──────────────────────────────────
{yearly.to_string()}

  ── 보유일별 성과 ────────────────────────────────
{hold_stat.to_string()}

  ── 청산 사유 ────────────────────────────────────
{ec}

  ── 수익률 구간 분포 ─────────────────────────────
  +10% 이상   {int((res['return_pct']>=10).sum()):>4}건  ({(res['return_pct']>=10).mean()*100:.1f}%)
  0%~+10%     {int(((res['return_pct']>=0)&(res['return_pct']<10)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<10)).mean()*100:.1f}%)
  -15%~0%     {int(((res['return_pct']>=-15)&(res['return_pct']<0)).sum()):>4}건  ({((res['return_pct']>=-15)&(res['return_pct']<0)).mean()*100:.1f}%)
  -15% 미만   {int((res['return_pct']<-15).sum()):>4}건  ({(res['return_pct']<-15).mean()*100:.1f}%)
{'='*66}
"""
    print(summary)

    cols = ['name','code','entry_date','exit_date','hold_days',
            'entry_price','exit_price','return_pct','exit_reason']
    print("  🏆 수익 TOP 10")
    print(res.nlargest(10, 'return_pct')[cols].to_string(index=False))
    print()
    print("  ⚠  손실 WORST 10")
    print(res.nsmallest(10, 'return_pct')[cols].to_string(index=False))

    res.to_csv('backtest_result_v8.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary_v8.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + res.nlargest(10,'return_pct')[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + res.nsmallest(10,'return_pct')[cols].to_string(index=False))

    print(f"\n  💾 backtest_result_v8.csv ({total}행) / backtest_summary_v8.txt 저장")
    print("=" * 66)


if __name__ == '__main__':
    main()
