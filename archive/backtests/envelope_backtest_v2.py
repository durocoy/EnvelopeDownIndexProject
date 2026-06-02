"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 백테스팅  v2                     ║
║                                                              ║
║   매도 규칙                                                   ║
║     · 보유 5일 이내   : +7% 도달 시 익절                      ║
║     · 보유 5~15일    : 수익률 0% 이하 시 손익분기 청산         ║
║     · 보유 60일 초과  : 강제 청산                             ║
║     · 전 구간        : -10% 손절 (안전망)                     ║
║                                                              ║
║   진입 필터                                                   ║
║     · EnvelopeDown(20,20) 터치 (±0.5%)                      ║
║     · 20일 평균 거래대금 50억 이상                            ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v2.py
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
STOP_LOSS     = -10.0       # 전구간 손절 (%)

# 매도 규칙
PHASE1_DAYS   = 5           # Phase 1 기간 (일 미만)
PHASE1_TARGET = 7.0         # Phase 1 익절 목표 (%)
PHASE2_DAYS   = 15          # Phase 2 기간 (일 미만)
PHASE2_EXIT   = 0.0         # Phase 2 청산 기준: 수익률 0% 이하
MAX_HOLD      = 60          # 강제 청산 최대 보유일

# 거래량 필터
VOL_FILTER_DAYS = 20        # 평균 거래대금 산출 기간
VOL_FILTER_MIN  = 5_000_000_000  # 최소 거래대금 (50억 원)

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=430)).strftime('%Y-%m-%d')  # MA 계산 여유
SIG_START  = (TODAY - timedelta(days=365)).strftime('%Y-%m-%d')  # 신호 탐색 시작


# ──────────────────────────────────────────
#  헬퍼 함수
# ──────────────────────────────────────────
def envelope_down(close: pd.Series) -> pd.Series:
    """EnvelopeDown = MA(period) × (1 - percent/100)"""
    return close.rolling(PERIOD).mean() * (1 - PERCENT / 100)


def avg_trading_value(close: pd.Series, volume: pd.Series) -> pd.Series:
    """20일 평균 거래대금 = 종가 × 거래량의 20일 이동평균"""
    return (close * volume).rolling(VOL_FILTER_DAYS).mean()


def get_phase(hold_days: int) -> int:
    """보유 기간에 따른 단계 반환"""
    if hold_days < PHASE1_DAYS:
        return 1   # 5일 미만
    elif hold_days < PHASE2_DAYS:
        return 2   # 5~15일 미만
    else:
        return 3   # 15일 이상


def backtest_ticker(code: str, name: str) -> list:
    try:
        df = fdr.DataReader(code, START_DATE, END_DATE)
    except Exception:
        return []

    if df is None or len(df) < PERIOD + VOL_FILTER_DAYS + 5:
        return []

    df.columns = [c.lower() for c in df.columns]
    required = {'close', 'high', 'low', 'volume'}
    if not required.issubset(df.columns):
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

        # ── 진입 조건 확인 ──────────────────────
        if pos is None:
            # 1. EnvelopeDown 터치 여부
            lo = env * (1 - TOUCH_MARGIN / 100)
            hi = env * (1 + TOUCH_MARGIN / 100)
            if not (lo <= close <= hi):
                continue

            # 2. 거래대금 필터
            if avg_val < VOL_FILTER_MIN:
                continue

            pos = {
                'entry_date' : date,
                'entry'      : close,
                'stop'       : close * (1 + STOP_LOSS / 100),
            }
            continue

        # ── 청산 조건 확인 ──────────────────────
        hold      = (date - pos['entry_date']).days
        ep        = pos['entry']
        cur_ret   = (close / ep - 1) * 100
        high_ret  = (high  / ep - 1) * 100
        low_ret   = (low   / ep - 1) * 100
        phase     = get_phase(hold)

        xp, reason = None, None

        # [전 구간] 손절 -10%
        if low_ret <= STOP_LOSS:
            xp     = pos['stop']
            reason = f'{STOP_LOSS:.0f}% 손절'

        # [Phase 1] 보유 5일 미만 → +7% 익절
        elif phase == 1 and high_ret >= PHASE1_TARGET:
            xp     = ep * (1 + PHASE1_TARGET / 100)
            reason = f'+{PHASE1_TARGET:.0f}% 익절 (5일내)'

        # [Phase 2] 보유 5~15일 → 수익률 0% 이하 시 청산
        elif phase == 2 and cur_ret <= PHASE2_EXIT:
            xp     = close
            reason = f'손익분기 청산 ({hold}일)'

        # [Phase 3+] 강제 청산
        elif hold >= MAX_HOLD:
            xp     = close
            reason = f'{MAX_HOLD}일 강제청산'

        if xp:
            ret = (xp / ep - 1) * 100
            trades.append({
                'code'        : code,
                'name'        : name,
                'entry_date'  : pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date'   : date.strftime('%Y-%m-%d'),
                'hold_days'   : hold,
                'entry_price' : round(ep),
                'exit_price'  : round(xp),
                'return_pct'  : round(ret, 2),
                'exit_reason' : reason,
                'phase'       : phase,
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 64)
    print("  KOSPI EnvelopeDown 백테스팅  v2")
    print(f"  신호 기간 : {SIG_START} ~ {END_DATE}")
    print(f"  매도 규칙 : 5일내 +{PHASE1_TARGET:.0f}%  |  5~15일 0%청산  |  {MAX_HOLD}일 강제")
    print(f"  진입 필터 : 거래대금 20일 평균 {VOL_FILTER_MIN/1e8:.0f}억 이상")
    print("=" * 64)

    # 1. 종목 리스트
    print("\n[1/3] 종목 리스트 로딩...")
    listing  = fdr.StockListing('KOSPI')
    listing.columns = [c.strip() for c in listing.columns]
    code_col = next((c for c in listing.columns if 'code' in c.lower()), None)
    name_col = next((c for c in listing.columns if 'name' in c.lower()), None)
    if code_col is None:
        print("  ✗ 컬럼 목록:", listing.columns.tolist())
        return

    tickers = list(zip(
        listing[code_col].astype(str).str.zfill(6),
        listing[name_col].astype(str)
    ))
    print(f"    → {len(tickers)}개 종목")

    # 2. 백테스팅
    print(f"\n[2/3] 종목별 백테스팅 ({len(tickers)}개, 약 {max(1,len(tickers)//60)}분 소요)...")
    all_trades, skip_cnt = [], 0

    for code, name in tqdm(tickers, ncols=72):
        trades = backtest_ticker(code, name)
        all_trades.extend(trades)
        if not trades:
            skip_cnt += 1
        time.sleep(0.03)

    print(f"    → 거래 {len(all_trades)}건  |  신호없음/오류 {skip_cnt}개")

    if not all_trades:
        print("\n⚠  거래 없음. 파라미터를 확인하세요.")
        return

    # 3. 분석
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

    def dist(lo, hi=None):
        m = (res['return_pct'] >= lo) if hi is None else \
            (res['return_pct'] >= lo) & (res['return_pct'] < hi)
        n = int(m.sum())
        return f"{n:>4}건  ({n/total*100:>5.1f}%)"

    ec = res['exit_reason'].value_counts().to_string()

    # 단계별 통계
    p1 = res[res['phase'] == 1]
    p2 = res[res['phase'] == 2]
    p3 = res[res['phase'] >= 3]

    def phase_stat(pf_df):
        if len(pf_df) == 0:
            return "0건"
        wr_ = (pf_df['return_pct'] > 0).mean() * 100
        avg_ = pf_df['return_pct'].mean()
        return f"{len(pf_df)}건  승률 {wr_:.0f}%  평균 {avg_:+.2f}%"

    summary = f"""
{'='*64}
  📊 백테스팅 결과  v2  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 최근 1년 KOSPI 전체  |  거래대금 50억 이상 필터 적용
{'='*64}
  총 거래 수          {total:>5} 건
  승  률              {wr:>5.1f} %
  평균 수익률         {avg_r:>+5.2f} %
  평균 수익 (WIN)     {avg_w:>+5.2f} %
  평균 손실 (LOSE)    {avg_l:>+5.2f} %
  최대 수익           {res['return_pct'].max():>+5.2f} %
  최대 손실           {res['return_pct'].min():>+5.2f} %
  평균 보유일         {res['hold_days'].mean():>5.1f} 일
  Profit Factor       {pf:>5.2f}

  ── 단계별 성과 ──────────────────────────────────
  Phase 1 (5일내  +7% 목표)  {phase_stat(p1)}
  Phase 2 (5~15일 0% 청산)   {phase_stat(p2)}
  Phase 3 (15일↑ / 강제청산) {phase_stat(p3)}

  ── 청산 사유 ────────────────────────────────────
{ec}

  ── 수익률 구간 분포 ─────────────────────────────
  +7% 이상    {dist(7)}
  0%~+7%      {dist(0, 7)}
  -10%~0%     {dist(-10, 0)}
  -10% 미만   {dist(-10) if False else str(int((res['return_pct']<-10).sum()))+'건  ('+f"{(res['return_pct']<-10).mean()*100:.1f}%)"}
{'='*64}
"""
    print(summary)

    top10 = res.nlargest(10, 'return_pct')[
        ['name','code','entry_date','exit_date','hold_days','return_pct','exit_reason']
    ]
    print("  🏆 수익 TOP 10")
    print(top10.to_string(index=False))
    print()
    bot10 = res.nsmallest(10, 'return_pct')[
        ['name','code','entry_date','exit_date','hold_days','return_pct','exit_reason']
    ]
    print("  ⚠  손실 WORST 10")
    print(bot10.to_string(index=False))

    # 저장
    res.to_csv('backtest_result_v2.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary_v2.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + top10.to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + bot10.to_string(index=False))

    print(f"\n  💾 backtest_result_v2.csv ({total}행) 및 backtest_summary_v2.txt 저장 완료")
    print("=" * 64)


if __name__ == '__main__':
    main()
