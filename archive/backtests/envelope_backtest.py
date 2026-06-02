"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI 전체 EnvelopeDown(20, 20) 백테스팅                    ║
║   데이터: FinanceDataReader (KRX 로그인 불필요)               ║
║   전략: 하단밴드 터치 매수 → 5% or 10% 상승 매도              ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest.py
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
PERIOD       = 20      # 이동평균 기간 (일)
PERCENT      = 20      # 엔벨로프 비율 (%)
TARGET1      =  5.0    # 1차 익절 (%)
TARGET2      = 10.0    # 2차 익절 (%)
STOP_LOSS    = -10.0   # 손절 (%)
MAX_HOLD     = 60      # 최대 보유일
TOUCH_MARGIN =  0.5    # 밴드 터치 허용 오차 (%)

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=420)).strftime('%Y-%m-%d')   # MA 계산 여유
SIG_START  = (TODAY - timedelta(days=365)).strftime('%Y-%m-%d')   # 신호 탐색 시작

# ──────────────────────────────────────────
#  핵심 함수
# ──────────────────────────────────────────
def envelope_down(close: pd.Series) -> pd.Series:
    return close.rolling(PERIOD).mean() * (1 - PERCENT / 100)


def backtest_ticker(code: str, name: str) -> list:
    try:
        df = fdr.DataReader(code, START_DATE, END_DATE)
    except Exception:
        return []

    if df is None or len(df) < PERIOD + 10:
        return []

    # 컬럼 정규화
    df.columns = [c.lower() for c in df.columns]
    if 'close' not in df.columns:
        return []

    df = df.sort_index()
    df['env'] = envelope_down(df['close'])

    trades = []
    pos = None

    sig_df = df[df.index >= SIG_START]

    for date, row in sig_df.iterrows():
        if pd.isna(row['env']):
            continue

        close = row['close']
        high  = row.get('high', close)
        low   = row.get('low',  close)
        env   = row['env']

        # ── 진입 ──
        if pos is None:
            lo = env * (1 - TOUCH_MARGIN / 100)
            hi = env * (1 + TOUCH_MARGIN / 100)
            if lo <= close <= hi:
                pos = dict(entry_date=date, entry=close,
                           t1=close*(1+TARGET1/100),
                           t2=close*(1+TARGET2/100),
                           stop=close*(1+STOP_LOSS/100))
            continue

        # ── 청산 ──
        hold = (date - pos['entry_date']).days
        ep   = pos['entry']
        xp, reason = None, None

        if high >= pos['t2']:
            xp, reason = pos['t2'], f'+{TARGET2:.0f}% 익절'
        elif high >= pos['t1']:
            xp, reason = pos['t1'], f'+{TARGET1:.0f}% 익절'
        elif low  <= pos['stop']:
            xp, reason = pos['stop'], f'{STOP_LOSS:.0f}% 손절'
        elif hold >= MAX_HOLD:
            xp, reason = close, f'{MAX_HOLD}일 만기'

        if xp:
            trades.append({
                'code'       : code,
                'name'       : name,
                'entry_date' : pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date'  : date.strftime('%Y-%m-%d'),
                'hold_days'  : hold,
                'entry_price': round(ep),
                'exit_price' : round(xp),
                'return_pct' : round((xp/ep - 1)*100, 2),
                'exit_reason': reason,
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 62)
    print("  KOSPI EnvelopeDown 백테스팅")
    print(f"  신호 기간 : {SIG_START} ~ {END_DATE}")
    print(f"  전략      : 하단밴드 ±{TOUCH_MARGIN}% 터치 매수  →  "
          f"+{TARGET1:.0f}% / +{TARGET2:.0f}% 익절  |  {STOP_LOSS:.0f}% 손절")
    print("=" * 62)

    # 1. KOSPI 종목 리스트
    print("\n[1/3] 종목 리스트 로딩...")
    listing = fdr.StockListing('KOSPI')
    listing.columns = [c.strip() for c in listing.columns]

    code_col = next((c for c in listing.columns if 'code' in c.lower()), None)
    name_col = next((c for c in listing.columns if 'name' in c.lower()), None)

    if code_col is None:
        print("  ✗ 종목코드 컬럼을 찾을 수 없습니다.")
        print("    실제 컬럼 목록:", listing.columns.tolist())
        return

    tickers = list(zip(
        listing[code_col].astype(str).str.zfill(6),
        listing[name_col].astype(str)
    ))
    print(f"    → {len(tickers)}개 종목 발견")

    # 2. 백테스팅
    print(f"\n[2/3] 종목별 백테스팅 중 (약 {max(1, len(tickers)//60)}분 소요 예상)...")
    all_trades, errors = [], 0

    for code, name in tqdm(tickers, ncols=70):
        trades = backtest_ticker(code, name)
        all_trades.extend(trades)
        if not trades:
            errors += 1
        time.sleep(0.03)   # API 과부하 방지

    print(f"    → 거래 {len(all_trades)}건 발생  |  데이터 없음/오류 {errors}개")

    if not all_trades:
        print("\n⚠  거래 내역이 없습니다. 기간이나 파라미터를 확인해보세요.")
        return

    # 3. 분석
    print("\n[3/3] 결과 분석...")
    res = pd.DataFrame(all_trades).sort_values('entry_date')

    total  = len(res)
    wins   = res[res['return_pct'] > 0]
    losses = res[res['return_pct'] <= 0]
    wr     = len(wins) / total * 100
    avg_r  = res['return_pct'].mean()
    avg_w  = wins['return_pct'].mean()   if len(wins)   else 0
    avg_l  = losses['return_pct'].mean() if len(losses) else 0

    def dist_row(lo, hi):
        if hi is None:
            mask = res['return_pct'] >= lo
        else:
            mask = (res['return_pct'] >= lo) & (res['return_pct'] < hi)
        n = int(mask.sum())
        return f"{n:>5}건  ({n/total*100:>5.1f}%)"

    summary = f"""
{'='*62}
  📊 백테스팅 결과  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 최근 1년 KOSPI 전체
{'='*62}
  총 거래 수        {total:>6} 건
  승  률            {wr:>6.1f} %
  평균 수익률       {avg_r:>+6.2f} %
  평균 수익 (WIN)   {avg_w:>+6.2f} %
  평균 손실 (LOSE)  {avg_l:>+6.2f} %
  최대 수익         {res['return_pct'].max():>+6.2f} %
  최대 손실         {res['return_pct'].min():>+6.2f} %
  평균 보유일       {res['hold_days'].mean():>6.1f} 일

  ── 청산 사유 ──────────────────────────────
{res['exit_reason'].value_counts().to_string()}

  ── 수익률 구간 분포 ───────────────────────
  +10% 이상   {dist_row(10,  None)}
  +5%~+10%    {dist_row( 5,  10  )}
  0%~+5%      {dist_row( 0,   5  )}
  -10%~0%     {dist_row(-10,  0  )}
  -10% 미만   {dist_row(None, -10).replace('None','')}
{'='*62}
"""
    # -10% 미만 수동 계산
    n_worst = int((res['return_pct'] < -10).sum())
    summary = summary.replace(
        dist_row(None, -10).replace('None',''),
        f"{n_worst:>5}건  ({n_worst/total*100:>5.1f}%)"
    )

    print(summary)

    top10 = res.nlargest(10, 'return_pct')[
        ['name','code','entry_date','exit_date','return_pct','exit_reason']
    ]
    print("  🏆 수익 TOP 10")
    print(top10.to_string(index=False))
    print()

    bot10 = res.nsmallest(10, 'return_pct')[
        ['name','code','entry_date','exit_date','return_pct','exit_reason']
    ]
    print("  ⚠  손실 WORST 10")
    print(bot10.to_string(index=False))

    # 저장
    res.to_csv('backtest_result.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + top10.to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + bot10.to_string(index=False))

    print(f"\n  💾 backtest_result.csv ({total}행) 및 backtest_summary.txt 저장 완료")
    print("=" * 62)


if __name__ == '__main__':
    main()