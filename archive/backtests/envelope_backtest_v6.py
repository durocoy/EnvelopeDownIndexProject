"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 백테스팅  v6                     ║
║                                                              ║
║   진입가 변경 (이전 → 이번)                                   ║
║     이전: 당일 종가 매수 (실전 불가)                          ║
║     이번: 밴드 터치 시점 매수 근사값                          ║
║           entry = max(저가, EnvelopeDown)                    ║
║           → 저가가 밴드 위: 저가에 체결                       ║
║           → 저가가 밴드 아래: 밴드 수준에서 체결               ║
║                                                              ║
║     * 종가 회복 조건 제거 (종가 확인 전에 매수하므로)           ║
║                                                              ║
║   전략 (v5와 동일)                                           ║
║     · 기간        : 3년                                      ║
║     · 진입 조건   : 저가가 EnvelopeDown ±1% 터치              ║
║                   + KOSPI 종가 >= MA20                       ║
║                   + 거래대금 30억 이상                        ║
║     · 청산        : +7% 익절 / -10% 손절 / 9일 만기청산       ║
║     · 쿨다운      : 손절 후 30일 재진입 금지                  ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v6.py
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
TOUCH_MARGIN  = 1.0          # 저가 터치 허용 오차 (%)

PHASE1_TARGET = 7.0          # 익절 목표 (%)
STOP_LOSS     = -10.0        # 손절 기준 (%)
MAX_HOLD      = 9            # 최대 보유일 (초과 시 만기청산)
COOLDOWN_DAYS = 30           # 손절 후 동일 종목 재진입 금지일

MARKET_MA_PERIOD = 20        # KOSPI 시장 필터 MA 기간
MARKET_TICKER    = 'KS11'    # KOSPI 지수 코드

VOL_FILTER_DAYS = 20
VOL_FILTER_MIN  = 3_000_000_000   # 30억 원

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=365 * 3 + 60)).strftime('%Y-%m-%d')
SIG_START  = (TODAY - timedelta(days=365 * 3)).strftime('%Y-%m-%d')


# ──────────────────────────────────────────
#  KOSPI 시장 필터
# ──────────────────────────────────────────
def load_market_filter() -> pd.Series | None:
    """KOSPI 종가 >= MA20 → True(진입 가능), < MA20 → False(진입 금지)"""
    print("    KOSPI 지수 로딩 중...")
    try:
        mkt = fdr.DataReader(MARKET_TICKER, START_DATE, END_DATE)
        mkt.columns = [c.lower() for c in mkt.columns]
        mkt = mkt.sort_index()
        mkt['ma'] = mkt['close'].rolling(MARKET_MA_PERIOD).mean()
        mkt['ok'] = mkt['close'] >= mkt['ma']
        up   = int(mkt['ok'].sum())
        down = int((~mkt['ok']).sum())
        print(f"    KOSPI {len(mkt)}일  상승장 {up}일 / 하락장 {down}일")
        return mkt['ok']
    except Exception as e:
        print(f"    ⚠ KOSPI 로드 실패: {e}  → 시장 필터 비활성")
        return None


# ──────────────────────────────────────────
#  헬퍼
# ──────────────────────────────────────────
def envelope_down(close: pd.Series) -> pd.Series:
    return close.rolling(PERIOD).mean() * (1 - PERCENT / 100)

def avg_trading_value(close: pd.Series, volume: pd.Series) -> pd.Series:
    return (close * volume).rolling(VOL_FILTER_DAYS).mean()


# ──────────────────────────────────────────
#  종목 백테스팅
# ──────────────────────────────────────────
def backtest_ticker(code: str, name: str,
                    market_ok: pd.Series | None) -> list:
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

    trades         = []
    pos            = None
    cooldown_until = None

    sig_df = df[df.index >= SIG_START]

    for date, row in sig_df.iterrows():
        if pd.isna(row['env']) or pd.isna(row['avg_val']):
            continue

        close   = row['close']
        high    = row['high']
        low     = row['low']
        env     = row['env']
        avg_val = row['avg_val']

        # ════════════════════════════════════════
        #  진입 조건
        # ════════════════════════════════════════
        if pos is None:

            # 1. 쿨다운 체크
            if cooldown_until is not None and date <= cooldown_until:
                continue

            # 2. 시장 필터: KOSPI < MA20 이면 진입 금지
            if market_ok is not None:
                try:
                    if not market_ok.loc[date]:
                        continue
                except KeyError:
                    continue

            # 3. 저가가 밴드 ±1% 이내 터치 여부
            #    (종가 회복 조건 없음 — 터치 즉시 매수 가정)
            touch_hi = env * (1 + TOUCH_MARGIN / 100)
            if low > touch_hi:
                continue

            # 4. 거래대금 필터
            if avg_val < VOL_FILTER_MIN:
                continue

            # ★ 진입가 = max(저가, EnvelopeDown)
            #   · 저가 > 밴드: 저가에서 체결 (밴드 위에서 터치)
            #   · 저가 < 밴드: 밴드 수준에서 체결 (밴드 아래로 내려갔다가 터치)
            entry_price = max(low, env)

            pos = {
                'entry_date' : date,
                'entry_price': entry_price,
            }
            continue

        # ════════════════════════════════════════
        #  청산 조건
        # ════════════════════════════════════════
        hold      = (date - pos['entry_date']).days
        ep        = pos['entry_price']
        high_ret  = (high  / ep - 1) * 100
        low_ret   = (low   / ep - 1) * 100
        close_ret = (close / ep - 1) * 100

        xp, reason = None, None

        # 손절 -10%
        if low_ret <= STOP_LOSS:
            xp             = ep * (1 + STOP_LOSS / 100)
            reason         = f'{STOP_LOSS:.0f}% 손절'
            cooldown_until = date + timedelta(days=COOLDOWN_DAYS)

        # +7% 익절
        elif high_ret >= PHASE1_TARGET:
            xp     = ep * (1 + PHASE1_TARGET / 100)
            reason = f'+{PHASE1_TARGET:.0f}% 익절'

        # 9일 만기청산
        elif hold >= MAX_HOLD:
            xp     = close
            reason = f'{MAX_HOLD}일 만기청산'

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
            })
            pos = None

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 66)
    print("  KOSPI EnvelopeDown 백테스팅  v6")
    print(f"  신호 기간   : {SIG_START} ~ {END_DATE}  (3년)")
    print(f"  진입가      : max(저가, EnvelopeDown)  ← 터치 시점 근사")
    print(f"  시장 필터   : KOSPI >= MA{MARKET_MA_PERIOD}")
    print(f"  진입 조건   : 저가 밴드 ±{TOUCH_MARGIN}% 터치 + 거래대금 {VOL_FILTER_MIN/1e8:.0f}억↑")
    print(f"  청산        : +{PHASE1_TARGET:.0f}% 익절  /  {STOP_LOSS:.0f}% 손절  /  {MAX_HOLD}일 만기")
    print(f"  쿨다운      : 손절 후 {COOLDOWN_DAYS}일")
    print("=" * 66)

    print("\n[1/4] 시장 필터 로딩...")
    market_ok = load_market_filter()

    print("\n[2/4] 종목 리스트 로딩...")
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

    print(f"\n[3/4] 종목별 백테스팅 (약 {max(1, len(tickers)//40)}분 소요)...")
    all_trades, skip = [], 0
    for code, name in tqdm(tickers, ncols=72):
        t = backtest_ticker(code, name, market_ok)
        all_trades.extend(t)
        if not t:
            skip += 1
        time.sleep(0.03)

    print(f"    → 거래 {len(all_trades)}건  |  신호없음/오류 {skip}개")

    if not all_trades:
        print("\n⚠  거래 없음."); return

    print("\n[4/4] 결과 분석...")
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

    sl_cnt  = int((res['exit_reason'] == f'{STOP_LOSS:.0f}% 손절').sum())
    win_cnt = int((res['exit_reason'] == f'+{PHASE1_TARGET:.0f}% 익절').sum())
    exp_cnt = int((res['exit_reason'] == f'{MAX_HOLD}일 만기청산').sum())
    exp_df  = res[res['exit_reason'] == f'{MAX_HOLD}일 만기청산']
    exp_avg = exp_df['return_pct'].mean() if len(exp_df) else 0

    res['year'] = res['entry_date'].str[:4]
    yearly = res.groupby('year').agg(
        거래수  = ('return_pct', 'count'),
        승률    = ('return_pct', lambda x: round((x > 0).mean() * 100, 1)),
        평균수익 = ('return_pct', 'mean'),
        손절수  = ('exit_reason', lambda x: (x == f'{STOP_LOSS:.0f}% 손절').sum()),
    ).round(2)

    summary = f"""
{'='*66}
  📊 백테스팅 결과  v6  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 3년 KOSPI  |  진입가: max(저가, 밴드)  |  시장필터: KOSPI≥MA{MARKET_MA_PERIOD}
  +{PHASE1_TARGET:.0f}% 익절  |  {STOP_LOSS:.0f}% 손절  |  {MAX_HOLD}일 만기청산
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

  ── 청산 사유 ────────────────────────────────────
  +{PHASE1_TARGET:.0f}% 익절    {win_cnt:>4}건  ({win_cnt/total*100:.1f}%)
  {STOP_LOSS:.0f}% 손절     {sl_cnt:>4}건  ({sl_cnt/total*100:.1f}%)
  {MAX_HOLD}일 만기청산  {exp_cnt:>4}건  ({exp_cnt/total*100:.1f}%)  평균 {exp_avg:+.2f}%

  ── 수익률 구간 분포 ─────────────────────────────
  +7% 이상    {int((res['return_pct']>=7).sum()):>4}건  ({(res['return_pct']>=7).mean()*100:.1f}%)
  0%~+7%      {int(((res['return_pct']>=0)&(res['return_pct']<7)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<7)).mean()*100:.1f}%)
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

    res.to_csv('backtest_result_v6.csv', index=False, encoding='utf-8-sig')
    with open('backtest_summary_v6.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + res.nlargest(10,'return_pct')[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + res.nsmallest(10,'return_pct')[cols].to_string(index=False))

    print(f"\n  💾 backtest_result_v6.csv ({total}행) / backtest_summary_v6.txt 저장 완료")
    print("=" * 66)


if __name__ == '__main__':
    main()
