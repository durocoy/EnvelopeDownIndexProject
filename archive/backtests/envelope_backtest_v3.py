"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 백테스팅  v3                     ║
║                                                              ║
║   매도/추가매수 규칙                                          ║
║     Phase 1 (0~9일)                                          ║
║       · 고가 +7% 도달 → 전량 익절                            ║
║       · 저가 -10% 도달 → 추가 매수 1회 (평균단가 낮춤)        ║
║     Phase 2 (10일 이상)                                       ║
║       · 종가 평균단가 대비 +1% 이상 → 매도                   ║
║       · 보유 60일 초과 → 강제 청산                           ║
║     전구간                                                   ║
║       · 저가 평균단가 대비 -20% 이하 → 손절                  ║
║                                                              ║
║   진입 필터                                                  ║
║     · EnvelopeDown(20,20) ±0.5% 터치                        ║
║     · 20일 평균 거래대금 50억 이상                           ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v3.py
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
PERIOD        = 20          # 이동평균 기간
PERCENT       = 20          # 엔벨로프 비율 (%)
TOUCH_MARGIN  = 0.5         # 터치 허용 오차 (%)

# Phase 1 (0 ~ PHASE1_MAX_DAYS 일)
PHASE1_MAX_DAYS   = 9       # Phase 1 최대 보유일
PHASE1_TARGET     = 7.0     # 익절 목표 (%)
PHASE1_ADD_TRIG   = -10.0   # 추가매수 트리거 (%)  — 평균단가 기준
ADD_BUY_ONCE      = True    # 추가매수는 1회만

# Phase 2 (PHASE1_MAX_DAYS 초과)
PHASE2_TARGET     = 1.0     # 익절 목표 (%)  — 평균단가 기준
MAX_HOLD          = 60      # 강제 청산 최대 보유일

# 전구간 손절
STOP_LOSS         = -20.0   # 손절 기준 (%)  — 평균단가 기준

# 거래량 필터
VOL_FILTER_DAYS   = 20
VOL_FILTER_MIN    = 5_000_000_000   # 50억 원

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=430)).strftime('%Y-%m-%d')
SIG_START  = (TODAY - timedelta(days=365)).strftime('%Y-%m-%d')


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
    if not {'close','high','low','volume'}.issubset(df.columns):
        return []

    df = df.sort_index()
    df['env']     = envelope_down(df['close'])
    df['avg_val'] = avg_trading_value(df['close'], df['volume'])

    trades = []

    # ── 포지션 상태 ──
    pos = None
    # pos = {
    #   'entry_date'  : datetime
    #   'qty'         : float  (1.0 or 2.0 — 상대적 수량)
    #   'cost'        : float  (총 매입원가)
    #   'avg_price'   : float  (평균단가)
    #   'added'       : bool   (추가매수 여부)
    #   'orig_price'  : float  (최초 매수가)
    # }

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
            lo = env * (1 - TOUCH_MARGIN / 100)
            hi = env * (1 + TOUCH_MARGIN / 100)
            if not (lo <= close <= hi):
                continue
            if avg_val < VOL_FILTER_MIN:
                continue

            pos = {
                'entry_date': date,
                'qty'       : 1.0,
                'cost'      : close,       # 단가 × qty
                'avg_price' : close,
                'added'     : False,
                'orig_price': close,
            }
            continue

        # ════════════════════════════════
        #  청산 / 추가매수 확인
        # ════════════════════════════════
        hold      = (date - pos['entry_date']).days
        avg_p     = pos['avg_price']
        phase     = 1 if hold <= PHASE1_MAX_DAYS else 2

        high_ret  = (high  / avg_p - 1) * 100
        low_ret   = (low   / avg_p - 1) * 100
        close_ret = (close / avg_p - 1) * 100

        xp, reason, add_note = None, None, ''

        # ── [전구간] 손절: 저가가 평균단가 -20% ──
        if low_ret <= STOP_LOSS:
            xp     = avg_p * (1 + STOP_LOSS / 100)
            reason = f'{STOP_LOSS:.0f}% 손절'

        # ── [Phase 1] ──
        elif phase == 1:
            # 1-a. +7% 익절
            if high_ret >= PHASE1_TARGET:
                xp     = avg_p * (1 + PHASE1_TARGET / 100)
                reason = f'+{PHASE1_TARGET:.0f}% 익절 (Phase1)'

            # 1-b. -10% 추가매수 (1회만, 아직 추가 안 한 경우)
            elif not pos['added'] and low_ret <= PHASE1_ADD_TRIG:
                add_price      = avg_p * (1 + PHASE1_ADD_TRIG / 100)
                new_qty        = pos['qty'] + 1.0
                new_cost       = pos['cost'] + add_price   # qty 기준 원가 합산
                new_avg        = new_cost / new_qty
                pos['qty']     = new_qty
                pos['cost']    = new_cost
                pos['avg_price'] = new_avg
                pos['added']   = True
                add_note       = f'(추가매수 @{round(add_price):,}원 → 평균단가 {round(new_avg):,}원)'
                # 청산 없음, 포지션 유지
                continue

        # ── [Phase 2] 종가 +1% 이상이면 매도 ──
        elif phase == 2:
            if close_ret >= PHASE2_TARGET:
                xp     = close
                reason = f'+{PHASE2_TARGET:.0f}% 매도 (Phase2)'

        # ── [전구간] 60일 강제 청산 ──
        if xp is None and hold >= MAX_HOLD:
            xp     = close
            reason = f'{MAX_HOLD}일 강제청산'

        if xp:
            ret        = (xp / pos['avg_price'] - 1) * 100
            orig_ret   = (xp / pos['orig_price'] - 1) * 100
            added_flag = '추가매수O' if pos['added'] else '추가매수X'
            trades.append({
                'code'        : code,
                'name'        : name,
                'entry_date'  : pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date'   : date.strftime('%Y-%m-%d'),
                'hold_days'   : hold,
                'orig_price'  : round(pos['orig_price']),
                'avg_price'   : round(pos['avg_price']),
                'exit_price'  : round(xp),
                'return_pct'  : round(ret, 2),       # 평균단가 기준 수익률
                'orig_ret_pct': round(orig_ret, 2),  # 최초 매수가 기준 수익률
                'exit_reason' : reason,
                'added_buy'   : added_flag,
                'phase'       : phase,
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 64)
    print("  KOSPI EnvelopeDown 백테스팅  v3")
    print(f"  신호 기간 : {SIG_START} ~ {END_DATE}")
    print(f"  Phase1 (0~{PHASE1_MAX_DAYS}일) : +{PHASE1_TARGET:.0f}% 익절  |  "
          f"{PHASE1_ADD_TRIG:.0f}% 추가매수")
    print(f"  Phase2 (10일+) : +{PHASE2_TARGET:.0f}% 매도  |  {MAX_HOLD}일 강제청산")
    print(f"  전구간 손절    : {STOP_LOSS:.0f}%  (평균단가 기준)")
    print(f"  거래대금 필터  : {VOL_FILTER_MIN/1e8:.0f}억 이상")
    print("=" * 64)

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

    print(f"\n[2/3] 종목별 백테스팅 (약 {max(1,len(tickers)//60)}분 소요)...")
    all_trades, skip = [], 0
    for code, name in tqdm(tickers, ncols=72):
        t = backtest_ticker(code, name)
        all_trades.extend(t)
        if not t: skip += 1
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

    added = res[res['added_buy'] == '추가매수O']
    no_add = res[res['added_buy'] == '추가매수X']

    def pstat(df_):
        if len(df_) == 0: return "0건"
        w = (df_['return_pct'] > 0).mean() * 100
        a = df_['return_pct'].mean()
        return f"{len(df_)}건  승률 {w:.0f}%  평균 {a:+.2f}%"

    p1 = res[res['phase'] == 1]
    p2 = res[res['phase'] == 2]

    ec = res['exit_reason'].value_counts().to_string()

    summary = f"""
{'='*64}
  📊 백테스팅 결과  v3  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 최근 1년 KOSPI 전체  |  거래대금 50억 이상 필터 적용
  추가매수: Phase1 -10% 트리거, 손절: -20% (평균단가 기준)
{'='*64}
  총 거래 수          {total:>5} 건
  승  률              {wr:>5.1f} %
  평균 수익률         {avg_r:>+5.2f} %  (평균단가 기준)
  평균 수익 (WIN)     {avg_w:>+5.2f} %
  평균 손실 (LOSE)    {avg_l:>+5.2f} %
  최대 수익           {res['return_pct'].max():>+5.2f} %
  최대 손실           {res['return_pct'].min():>+5.2f} %
  평균 보유일         {res['hold_days'].mean():>5.1f} 일
  Profit Factor       {pf:>5.2f}

  ── 추가매수 여부별 성과 ─────────────────────────
  추가매수 O  {pstat(added)}
  추가매수 X  {pstat(no_add)}

  ── 단계별 성과 ──────────────────────────────────
  Phase 1 (0~9일   +7% 익절)  {pstat(p1)}
  Phase 2 (10일↑  +1% 매도)   {pstat(p2)}

  ── 청산 사유 ────────────────────────────────────
{ec}

  ── 수익률 구간 분포 (평균단가 기준) ──────────────
  +7% 이상    {int((res['return_pct']>=7).sum()):>4}건  ({(res['return_pct']>=7).mean()*100:.1f}%)
  +1%~+7%     {int(((res['return_pct']>=1)&(res['return_pct']<7)).sum()):>4}건  ({((res['return_pct']>=1)&(res['return_pct']<7)).mean()*100:.1f}%)
  0%~+1%      {int(((res['return_pct']>=0)&(res['return_pct']<1)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<1)).mean()*100:.1f}%)
  -20%~0%     {int(((res['return_pct']>=-20)&(res['return_pct']<0)).sum()):>4}건  ({((res['return_pct']>=-20)&(res['return_pct']<0)).mean()*100:.1f}%)
  -20% 미만   {int((res['return_pct']<-20).sum()):>4}건  ({(res['return_pct']<-20).mean()*100:.1f}%)
{'='*64}
"""
    print(summary)

    cols = ['name','code','entry_date','exit_date','hold_days',
            'avg_price','exit_price','return_pct','added_buy','exit_reason']
    print("  🏆 수익 TOP 10")
    print(res.nlargest(10,'return_pct')[cols].to_string(index=False))
    print()
    print("  ⚠  손실 WORST 10")
    print(res.nsmallest(10,'return_pct')[cols].to_string(index=False))

    res.to_csv('backtest_result_v3.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary_v3.txt','w',encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n")
        f.write(res.nlargest(10,'return_pct')[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n")
        f.write(res.nsmallest(10,'return_pct')[cols].to_string(index=False))

    print(f"\n  💾 backtest_result_v3.csv ({total}행) / backtest_summary_v3.txt 저장 완료")
    print("=" * 64)


if __name__ == '__main__':
    main()
