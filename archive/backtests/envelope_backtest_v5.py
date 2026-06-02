"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 백테스팅  v5                     ║
║                                                              ║
║   변경사항 (v4 → v5)                                         ║
║     · 추가매수 로직  : 완전 제거                              ║
║     · 손절 기준      : -20% → -10%                           ║
║     · 쿨다운 추가    : 손절 후 30일간 동일 종목 재진입 금지    ║
║                                                              ║
║   유지 (v4와 동일)                                           ║
║     · 기간           : 3년                                   ║
║     · 진입 기준      : 저가 터치 + 종가 회복                  ║
║     · 터치 오차      : ±1.0%                                 ║
║     · 거래대금       : 30억 이상                              ║
║     · Phase1 (0~9일) : 고가 +7% 익절                         ║
║     · Phase2 (10일+) : 종가 +1% 매도 / 60일 강제청산          ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v5.py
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
PERIOD        = 20
PERCENT       = 20
TOUCH_MARGIN  = 1.0

PHASE1_MAX_DAYS = 9
PHASE1_TARGET   = 7.0
PHASE2_TARGET   = 1.0
MAX_HOLD        = 60

STOP_LOSS       = -10.0       # ★ 변경: -20% → -10%
COOLDOWN_DAYS   = 30          # ★ 신규: 손절 후 동일 종목 재진입 금지일

VOL_FILTER_DAYS = 20
VOL_FILTER_MIN  = 3_000_000_000   # 30억

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=365 * 3 + 60)).strftime('%Y-%m-%d')
SIG_START  = (TODAY - timedelta(days=365 * 3)).strftime('%Y-%m-%d')


# ──────────────────────────────────────────
#  헬퍼 함수
# ──────────────────────────────────────────
def envelope_down(close: pd.Series) -> pd.Series:
    return close.rolling(PERIOD).mean() * (1 - PERCENT / 100)

def avg_trading_value(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (close * volume).rolling(VOL_FILTER_DAYS).mean()


def backtest_ticker(code: str, name: str) -> list:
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

    trades        = []
    pos           = None
    cooldown_until = None   # 손절 쿨다운 만료일 (datetime)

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
            # 쿨다운 중이면 진입 금지
            if cooldown_until is not None and date <= cooldown_until:
                continue

            touch_hi = env * (1 + TOUCH_MARGIN / 100)
            close_lo = env * (1 - 3.0 / 100)

            if low <= touch_hi and close >= close_lo and avg_val >= VOL_FILTER_MIN:
                pos = {
                    'entry_date' : date,
                    'entry_price': close,
                }
            continue

        # ════════════════════════════════
        #  청산 조건
        # ════════════════════════════════
        hold      = (date - pos['entry_date']).days
        ep        = pos['entry_price']
        phase     = 1 if hold <= PHASE1_MAX_DAYS else 2

        high_ret  = (high  / ep - 1) * 100
        low_ret   = (low   / ep - 1) * 100
        close_ret = (close / ep - 1) * 100

        xp, reason = None, None

        # [전구간] 손절 -10%
        if low_ret <= STOP_LOSS:
            xp               = ep * (1 + STOP_LOSS / 100)
            reason           = f'{STOP_LOSS:.0f}% 손절'
            cooldown_until   = date + timedelta(days=COOLDOWN_DAYS)  # ★ 쿨다운 설정

        # [Phase1] +7% 익절
        elif phase == 1 and high_ret >= PHASE1_TARGET:
            xp     = ep * (1 + PHASE1_TARGET / 100)
            reason = f'+{PHASE1_TARGET:.0f}% 익절 (Phase1)'

        # [Phase2] 종가 +1% 매도
        elif phase == 2 and close_ret >= PHASE2_TARGET:
            xp     = close
            reason = f'+{PHASE2_TARGET:.0f}% 매도 (Phase2)'

        # [전구간] 60일 강제청산
        if xp is None and hold >= MAX_HOLD:
            xp     = close
            reason = f'{MAX_HOLD}일 강제청산'

        if xp:
            trades.append({
                'code'        : code,
                'name'        : name,
                'entry_date'  : pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date'   : date.strftime('%Y-%m-%d'),
                'hold_days'   : hold,
                'entry_price' : round(ep),
                'exit_price'  : round(xp),
                'return_pct'  : round((xp / ep - 1) * 100, 2),
                'exit_reason' : reason,
                'phase'       : phase,
                'cooldown_set': 'Y' if reason == f'{STOP_LOSS:.0f}% 손절' else 'N',
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 66)
    print("  KOSPI EnvelopeDown 백테스팅  v5")
    print(f"  신호 기간   : {SIG_START} ~ {END_DATE}  (3년)")
    print(f"  진입 기준   : 저가 터치(±{TOUCH_MARGIN}%) + 종가 회복 + 거래대금 {VOL_FILTER_MIN/1e8:.0f}억↑")
    print(f"  Phase1 0~{PHASE1_MAX_DAYS}일 : 고가 +{PHASE1_TARGET:.0f}% 익절")
    print(f"  Phase2 10일+ : 종가 +{PHASE2_TARGET:.0f}% 매도  |  {MAX_HOLD}일 강제청산")
    print(f"  손절         : {STOP_LOSS:.0f}%  +  손절 후 {COOLDOWN_DAYS}일 재진입 금지")
    print("=" * 66)

    print("\n[1/3] 종목 리스트 로딩...")
    listing  = fdr.StockListing('KOSPI')
    listing.columns = [c.strip() for c in listing.columns]
    code_col = next((c for c in listing.columns if 'code' in c.lower()), None)
    name_col = next((c for c in listing.columns if 'name' in c.lower()), None)
    if code_col is None:
        print("  ✗ 컬럼 목록:", listing.columns.tolist()); return

    tickers = list(zip(
        listing[code_col].astype(str).str.zfill(6),
        listing[name_col].astype(str)
    ))
    print(f"    → {len(tickers)}개 종목")

    print(f"\n[2/3] 종목별 백테스팅 (약 {max(1, len(tickers)//40)}분 소요)...")
    all_trades, skip = [], 0
    for code, name in tqdm(tickers, ncols=72):
        t = backtest_ticker(code, name)
        all_trades.extend(t)
        if not t:
            skip += 1
        time.sleep(0.03)

    print(f"    → 거래 {len(all_trades)}건  |  신호없음/오류 {skip}개")

    if not all_trades:
        print("\n⚠  거래 없음."); return

    print("\n[3/3] 결과 분석...")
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

    def pstat(df_):
        if len(df_) == 0: return "0건"
        return (f"{len(df_)}건  승률 {(df_['return_pct']>0).mean()*100:.0f}%  "
                f"평균 {df_['return_pct'].mean():+.2f}%")

    res['year'] = res['entry_date'].str[:4]
    yearly = res.groupby('year').agg(
        거래수=('return_pct', 'count'),
        승률=('return_pct',  lambda x: round((x > 0).mean() * 100, 1)),
        평균수익=('return_pct', 'mean'),
        손절수=('exit_reason', lambda x: (x == f'{STOP_LOSS:.0f}% 손절').sum()),
    ).round(2)

    ec = res['exit_reason'].value_counts().to_string()

    summary = f"""
{'='*66}
  📊 백테스팅 결과  v5  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 3년 KOSPI 전체  |  저가 터치  |  거래대금 30억↑
  손절 -10%  |  손절 후 {COOLDOWN_DAYS}일 쿨다운  |  추가매수 없음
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

  ── 단계별 성과 ──────────────────────────────────
  Phase 1 (0~9일  +7% 익절)  {pstat(p1)}
  Phase 2 (10일+  +1% 매도)  {pstat(p2)}

  ── 청산 사유 ────────────────────────────────────
{ec}

  ── 수익률 구간 분포 ─────────────────────────────
  +7% 이상    {int((res['return_pct']>=7).sum()):>4}건  ({(res['return_pct']>=7).mean()*100:.1f}%)
  +1%~+7%     {int(((res['return_pct']>=1)&(res['return_pct']<7)).sum()):>4}건  ({((res['return_pct']>=1)&(res['return_pct']<7)).mean()*100:.1f}%)
  0%~+1%      {int(((res['return_pct']>=0)&(res['return_pct']<1)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<1)).mean()*100:.1f}%)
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

    res.to_csv('backtest_result_v5.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary_v5.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + res.nlargest(10,'return_pct')[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + res.nsmallest(10,'return_pct')[cols].to_string(index=False))

    print(f"\n  💾 backtest_result_v5.csv ({total}행) / backtest_summary_v5.txt 저장 완료")
    print("=" * 66)


if __name__ == '__main__':
    main()
