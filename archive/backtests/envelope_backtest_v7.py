"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 일봉 백테스팅  v7                ║
║                                                              ║
║   변경사항                                                   ║
║     · 진입 필터  : 조회일 기준 1.5개월(45일) 이내            ║
║                   상한가(+29% 이상) 친 종목만                 ║
║     · 청산 규칙  : 0~1일 보유 → 고가 +10% 도달 시 익절       ║
║                   2일 이상 → 당일 종가 매도                  ║
║     · 손절 없음  (빠른 청산으로 대체)                        ║
║                                                              ║
║   유지                                                       ║
║     · 기간        : 3년                                      ║
║     · 진입        : 저가 밴드 터치 + 종가 회복               ║
║     · 거래대금    : 30억 이상                                ║
║     · 시장 필터   : KOSPI ≥ MA20                            ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v7.py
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
PERIOD           = 20
PERCENT          = 20
TOUCH_MARGIN     = 1.0         # 저가 터치 허용 오차 (%)
PHASE1_MAX_DAYS  = 1           # Phase1: 0~1일 보유
PHASE1_TARGET    = 10.0        # Phase1 익절 목표 (%)
# Phase2: 2일 이상 → 당일 종가 매도 (손절 없음)

ULIMIT_DAYS      = 45          # 상한가 조회 기간 (1.5개월)
ULIMIT_PCT       = 29.0        # 상한가 기준 (전일 대비 +29% 이상)

VOL_FILTER_DAYS  = 20
VOL_FILTER_MIN   = 3_000_000_000   # 30억

MARKET_TICKER    = 'KS11'
MARKET_MA_PERIOD = 20

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=365 * 3 + 90)).strftime('%Y-%m-%d')  # MA + 상한가 계산 여유
SIG_START  = (TODAY - timedelta(days=365 * 3)).strftime('%Y-%m-%d')


# ──────────────────────────────────────────
#  헬퍼
# ──────────────────────────────────────────
def envelope_down(close: pd.Series) -> pd.Series:
    return close.rolling(PERIOD).mean() * (1 - PERCENT / 100)

def avg_trading_value(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (close * volume).rolling(VOL_FILTER_DAYS).mean()

def has_upper_limit(df: pd.DataFrame, ref_date: pd.Timestamp) -> bool:
    """
    ref_date 기준 ULIMIT_DAYS 이내에 상한가(+ULIMIT_PCT% 이상) 캔들이 있는지 확인
    전일 종가 대비 당일 종가 등락률 기준
    """
    cutoff = ref_date - timedelta(days=ULIMIT_DAYS)
    window = df[(df.index >= cutoff) & (df.index < ref_date)].copy()
    if len(window) < 2:
        return False
    # 전일 대비 등락률 계산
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
        #  진입 조건
        # ════════════════════════════════
        if pos is None:
            # 1. 시장 필터
            try:
                if not market_ok.loc[date]:
                    continue
            except KeyError:
                continue

            # 2. 저가 밴드 터치 + 종가 회복
            touch_hi = env * (1 + TOUCH_MARGIN / 100)
            close_lo = env * (1 - 3.0 / 100)
            if not (low <= touch_hi and close >= close_lo):
                continue

            # 3. 거래대금 필터
            if avg_val < VOL_FILTER_MIN:
                continue

            # 4. ★ 상한가 필터: 최근 45일 이내 상한가 종목만
            if not has_upper_limit(df, date):
                continue

            # 진입가 = max(저가, 밴드)
            pos = {
                'entry_date' : date,
                'entry_price': max(low, env),
            }
            continue

        # ════════════════════════════════
        #  청산 조건
        # ════════════════════════════════
        hold     = (date - pos['entry_date']).days
        ep       = pos['entry_price']
        high_ret = (high  / ep - 1) * 100
        close_ret= (close / ep - 1) * 100

        xp, reason = None, None

        if hold <= PHASE1_MAX_DAYS:
            # Phase1 (0~1일): 고가 +10% 도달 시 익절
            if high_ret >= PHASE1_TARGET:
                xp     = ep * (1 + PHASE1_TARGET / 100)
                reason = f'+{PHASE1_TARGET:.0f}% 익절 ({hold}일)'
        else:
            # Phase2 (2일+): 당일 종가 매도
            xp     = close
            reason = f'{hold}일 종가매도'

        if xp:
            trades.append({
                'code'        : code,
                'name'        : name,
                'entry_date'  : pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date'   : date.strftime('%Y-%m-%d'),
                'hold_days'   : hold,
                'entry_price' : round(ep, 1),
                'exit_price'  : round(xp, 1),
                'return_pct'  : round((xp / ep - 1) * 100, 2),
                'exit_reason' : reason,
                'phase'       : 1 if hold <= PHASE1_MAX_DAYS else 2,
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 66)
    print("  KOSPI EnvelopeDown 일봉 백테스팅  v7")
    print(f"  신호 기간  : {SIG_START} ~ {END_DATE}  (3년)")
    print(f"  진입 필터  : 최근 {ULIMIT_DAYS}일 이내 상한가(+{ULIMIT_PCT:.0f}%↑) 종목")
    print(f"  Phase1 0~{PHASE1_MAX_DAYS}일 : 고가 +{PHASE1_TARGET:.0f}% 익절")
    print(f"  Phase2 2일+ : 당일 종가 매도")
    print(f"  거래대금   : 30억↑  |  KOSPI ≥ MA{MARKET_MA_PERIOD}")
    print("=" * 66)

    # 시장 필터
    print("\n[1/3] 시장 필터 로딩 (KOSPI MA20)...")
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
    print("\n[2/3] 종목 리스트 로딩...")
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

    p1 = res[res['phase'] == 1]
    p2 = res[res['phase'] == 2]

    def pstat(d):
        if len(d) == 0: return "0건"
        return (f"{len(d)}건  승률 {(d['return_pct']>0).mean()*100:.0f}%  "
                f"평균 {d['return_pct'].mean():+.2f}%")

    res['year'] = res['entry_date'].str[:4]
    yearly = res.groupby('year').agg(
        거래수  = ('return_pct', 'count'),
        승률    = ('return_pct', lambda x: round((x > 0).mean() * 100, 1)),
        평균수익 = ('return_pct', 'mean'),
    ).round(2)

    ec = res['exit_reason'].value_counts().to_string()

    summary = f"""
{'='*66}
  📊 일봉 백테스팅 결과  v7  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 3년 KOSPI  |  상한가 {ULIMIT_DAYS}일 이내 종목만
  Phase1 0~{PHASE1_MAX_DAYS}일 +{PHASE1_TARGET:.0f}% 익절  |  Phase2 2일+ 종가매도
{'='*66}
  총 거래 수          {total:>5} 건
  승  률              {wr:>5.1f} %
  평균 수익률         {avg_r:>+5.2f} %
  평균 수익 (WIN)     {avg_w:>+5.2f} %
  평균 손실 (LOSE)    {avg_l:>+5.2f} %
  최대 수익           {res['return_pct'].max():>+5.2f} %
  최대 손실           {res['return_pct'].min():>+5.2f} %
  평균 보유일         {res['hold_days'].mean():>5.1f} 일
  Profit Factor       {pf:>5.2f}

  ── 연도별 성과 ──────────────────────────────────
{yearly.to_string()}

  ── Phase별 성과 ─────────────────────────────────
  Phase1 (0~{PHASE1_MAX_DAYS}일  +{PHASE1_TARGET:.0f}% 익절)  {pstat(p1)}
  Phase2 (2일+  종가매도)   {pstat(p2)}

  ── 청산 사유 ────────────────────────────────────
{ec}

  ── 수익률 구간 분포 ─────────────────────────────
  +10% 이상   {int((res['return_pct']>=10).sum()):>4}건  ({(res['return_pct']>=10).mean()*100:.1f}%)
  0%~+10%     {int(((res['return_pct']>=0)&(res['return_pct']<10)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<10)).mean()*100:.1f}%)
  -10%~0%     {int(((res['return_pct']>=-10)&(res['return_pct']<0)).sum()):>4}건  ({((res['return_pct']>=-10)&(res['return_pct']<0)).mean()*100:.1f}%)
  -10% 미만   {int((res['return_pct']<-10).sum()):>4}건  ({(res['return_pct']<-10).mean()*100:.1f}%)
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

    res.to_csv('backtest_result_v7.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary_v7.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + res.nlargest(10,'return_pct')[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + res.nsmallest(10,'return_pct')[cols].to_string(index=False))

    print(f"\n  💾 backtest_result_v7.csv ({total}행) / backtest_summary_v7.txt 저장")
    print("=" * 66)


if __name__ == '__main__':
    main()
