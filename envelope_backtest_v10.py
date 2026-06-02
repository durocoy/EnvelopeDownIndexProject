"""
╔══════════════════════════════════════════════════════════════╗
║   KOSPI EnvelopeDown(20,20) 일봉 백테스팅  v10               ║
║                                                              ║
║   전략                                                       ║
║     · 진입 필터 : 최근 45일 이내 상한가(+29%↑) 종목          ║
║     · 급락 필터 : 5일 -25%, 10일 -35% 이탈 제외              ║
║     · 재진입    : 일반 20거래일, 손절 후 40거래일 제한       ║
║     · 포지션    : 최대 7개 동시 보유                         ║
║     · 비용      : 매수/매도 슬리피지 각 0.3%, 비용 0.2%      ║
║     · 익절      : 고가 +10% 도달 시 즉시                     ║
║     · 손절      : 저가 -15% 도달 시 즉시                     ║
║     · 만기      : 10일 초과 시 종가 청산                     ║
╚══════════════════════════════════════════════════════════════╝

■ 설치:
    pip install finance-datareader pandas numpy tqdm

■ 실행:
    python envelope_backtest_v10.py
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from datetime import datetime, timedelta
from pathlib import Path
import time
import warnings

import FinanceDataReader as fdr
import numpy as np
import pandas as pd
from tqdm import tqdm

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

MAX_POSITIONS             = 7
REENTRY_COOLDOWN_DAYS     = 20
REENTRY_AFTER_STOP_DAYS   = 40

DROP_5D_LIMIT      = -25.0
DROP_10D_LIMIT     = -35.0
USE_MA20_GAP_FILTER = False
BELOW_MA20_LIMIT   = -18.0

BUY_SLIPPAGE_PCT   = 0.30
SELL_SLIPPAGE_PCT  = 0.30
FEE_TAX_PCT        = 0.20

TODAY      = datetime.today()
END_DATE   = TODAY.strftime('%Y-%m-%d')
START_DATE = (TODAY - timedelta(days=365*3 + 90)).strftime('%Y-%m-%d')
SIG_START  = (TODAY - timedelta(days=365*3)).strftime('%Y-%m-%d')
RESULTS_DIR = Path("results/backtests")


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
    window['chg_pct'] = (window['close'] / window['prev_close'] - 1) * 100
    return bool((window['chg_pct'] >= ULIMIT_PCT).any())


def add_market_days(date: pd.Timestamp, days: int, market_dates: pd.DatetimeIndex) -> pd.Timestamp:
    """시장 거래일 캘린더 기준으로 date 이후 days번째 거래일을 반환한다."""
    pos = market_dates.searchsorted(date, side='right')
    target_pos = min(pos + days, len(market_dates) - 1)
    return market_dates[target_pos]


def cooldown_days_for(reason: str) -> int:
    if '손절' in reason:
        return REENTRY_AFTER_STOP_DAYS
    return REENTRY_COOLDOWN_DAYS


def net_return_pct(entry_exec: float, exit_exec: float) -> float:
    return (exit_exec / entry_exec - 1) * 100 - FEE_TAX_PCT


def prepare_ticker_data(code: str, name: str) -> pd.DataFrame | None:
    try:
        df = fdr.DataReader(code, START_DATE, END_DATE)
    except Exception:
        return None

    if df is None or len(df) < PERIOD + VOL_FILTER_DAYS + 5:
        return None

    df.columns = [c.lower() for c in df.columns]
    if not {'close', 'high', 'low', 'volume'}.issubset(df.columns):
        return None

    df = df.sort_index()
    df['env'] = envelope_down(df['close'])
    df['avg_val'] = avg_trading_value(df['close'], df['volume'])
    df['ma20'] = df['close'].rolling(20).mean()
    df['ret_5d'] = (df['close'] / df['close'].shift(5) - 1) * 100
    df['ret_10d'] = (df['close'] / df['close'].shift(10) - 1) * 100
    df['ma20_gap'] = (df['close'] / df['ma20'] - 1) * 100
    df['code'] = code
    df['name'] = name
    return df


def is_entry_signal(df: pd.DataFrame, date: pd.Timestamp, market_ok: pd.Series) -> bool:
    try:
        row = df.loc[date]
    except KeyError:
        return False

    if pd.isna(row['env']) or pd.isna(row['avg_val']) or pd.isna(row['ma20_gap']):
        return False

    try:
        if not market_ok.loc[date]:
            return False
    except KeyError:
        return False

    close = row['close']
    low = row['low']
    env = row['env']

    # 저가 밴드 터치 + 종가 회복
    if not (low <= env * (1 + TOUCH_MARGIN / 100) and
            close >= env * (1 - 3.0 / 100)):
        return False

    if row['avg_val'] < VOL_FILTER_MIN:
        return False

    if row['ret_5d'] <= DROP_5D_LIMIT:
        return False

    if row['ret_10d'] <= DROP_10D_LIMIT:
        return False

    if USE_MA20_GAP_FILTER and row['ma20_gap'] <= BELOW_MA20_LIMIT:
        return False

    if not has_upper_limit(df, date):
        return False

    return True


def entry_priority(df: pd.DataFrame, date: pd.Timestamp) -> tuple:
    row = df.loc[date]
    env_gap = abs((row['close'] / row['env'] - 1) * 100) if row['env'] else 999
    recent_ulimit_gap = 999

    cutoff = date - timedelta(days=ULIMIT_DAYS)
    window = df[(df.index >= cutoff) & (df.index < date)].copy()
    if len(window) >= 2:
        window['prev_close'] = window['close'].shift(1)
        window['chg_pct'] = (window['close'] / window['prev_close'] - 1) * 100
        hits = window[window['chg_pct'] >= ULIMIT_PCT]
        if len(hits):
            recent_ulimit_gap = (date - hits.index[-1]).days

    # 거래대금 큰 순, 밴드 과이탈 작은 순, 최근 상한가 가까운 순
    return (-row['avg_val'], env_gap, recent_ulimit_gap)


# ──────────────────────────────────────────
#  포트폴리오 백테스팅
# ──────────────────────────────────────────
def run_portfolio_backtest(ticker_frames: dict[str, pd.DataFrame],
                           market_ok: pd.Series) -> list:
    market_dates = pd.DatetimeIndex(market_ok.index[market_ok.index >= SIG_START])
    positions = {}
    cooldown_until = {}
    trades = []

    for date in tqdm(market_dates, ncols=72):
        # 1) 청산 먼저 처리해서 당일 신규 슬롯을 확보한다.
        for code in list(positions.keys()):
            df = ticker_frames[code]
            if date not in df.index:
                continue

            pos = positions[code]
            row = df.loc[date]
            hold = (date - pos['entry_date']).days
            ep = pos['entry_exec']
            high_ret = (row['high'] / ep - 1) * 100
            low_ret = (row['low'] / ep - 1) * 100

            xp_raw, reason = None, None

            # 우선순위: 손절 > 익절 > 만기
            # 같은 캔들에서 둘 다 터치 시 손절 우선으로 둔다.
            if low_ret <= STOP_LOSS:
                xp_raw = ep * (1 + STOP_LOSS / 100)
                reason = f'{STOP_LOSS:.0f}% 손절'
            elif high_ret >= TARGET:
                xp_raw = ep * (1 + TARGET / 100)
                reason = f'+{TARGET:.0f}% 익절'
            elif hold >= MAX_HOLD:
                xp_raw = row['close']
                reason = f'{MAX_HOLD}일 만기청산'

            if xp_raw is None:
                continue

            xp_exec = xp_raw * (1 - SELL_SLIPPAGE_PCT / 100)
            ret = net_return_pct(ep, xp_exec)
            trades.append({
                'code': code,
                'name': pos['name'],
                'entry_date': pos['entry_date'].strftime('%Y-%m-%d'),
                'exit_date': date.strftime('%Y-%m-%d'),
                'hold_days': hold,
                'entry_price': round(pos['entry_raw'], 1),
                'entry_exec_price': round(ep, 1),
                'exit_price': round(xp_raw, 1),
                'exit_exec_price': round(xp_exec, 1),
                'return_pct': round(ret, 2),
                'exit_reason': reason,
            })
            cooldown_until[code] = add_market_days(
                date, cooldown_days_for(reason), market_dates
            )
            del positions[code]

        # 2) 남은 슬롯에 신규 진입 후보를 우선순위대로 채운다.
        available_slots = MAX_POSITIONS - len(positions)
        if available_slots <= 0:
            continue

        candidates = []
        for code, df in ticker_frames.items():
            if code in positions:
                continue
            if code in cooldown_until and date <= cooldown_until[code]:
                continue
            if not is_entry_signal(df, date, market_ok):
                continue
            candidates.append((entry_priority(df, date), code))

        for _, code in sorted(candidates)[:available_slots]:
            row = ticker_frames[code].loc[date]
            entry_raw = max(row['low'], row['env'])
            entry_exec = entry_raw * (1 + BUY_SLIPPAGE_PCT / 100)
            positions[code] = {
                'name': row['name'],
                'entry_date': date,
                'entry_raw': entry_raw,
                'entry_exec': entry_exec,
            }

    return trades


# ──────────────────────────────────────────
#  메인
# ──────────────────────────────────────────
def main():
    print("=" * 66)
    print("  KOSPI EnvelopeDown 일봉 백테스팅  v10")
    print(f"  신호 기간  : {SIG_START} ~ {END_DATE}  (3년)")
    print(f"  진입 필터  : 최근 {ULIMIT_DAYS}일 이내 상한가(+{ULIMIT_PCT:.0f}%↑) 종목")
    print(f"  익절       : +{TARGET:.0f}%   손절: {STOP_LOSS:.0f}%   만기: {MAX_HOLD}일")
    print(f"  포지션     : 최대 {MAX_POSITIONS}개  |  재진입 {REENTRY_COOLDOWN_DAYS}/{REENTRY_AFTER_STOP_DAYS}거래일")
    ma20_filter = f"MA20 {BELOW_MA20_LIMIT:.0f}%↓" if USE_MA20_GAP_FILTER else "MA20 이격 필터 OFF"
    print(f"  급락 제외  : 5일 {DROP_5D_LIMIT:.0f}%↓  10일 {DROP_10D_LIMIT:.0f}%↓  {ma20_filter}")
    print(f"  비용       : 매수 슬리피지 {BUY_SLIPPAGE_PCT:.2f}%  매도 슬리피지 {SELL_SLIPPAGE_PCT:.2f}%  비용 {FEE_TAX_PCT:.2f}%")
    print("=" * 66)

    # 시장 필터
    print("\n[1/3] 시장 필터 (KOSPI MA20)...")
    mkt = fdr.DataReader(
        MARKET_TICKER,
        (TODAY - timedelta(days=365*3+90)).strftime('%Y-%m-%d'),
        END_DATE,
    )
    mkt.columns = [c.lower() for c in mkt.columns]
    mkt = mkt.sort_index()
    mkt['ma'] = mkt['close'].rolling(MARKET_MA_PERIOD).mean()
    mkt['ok'] = mkt['close'] >= mkt['ma']
    market_ok = mkt['ok']
    print(f"    KOSPI {len(mkt)}일  "
          f"상승장 {int(mkt['ok'].sum())}일 / 하락장 {int((~mkt['ok']).sum())}일")

    # 종목 리스트
    print("\n[2/3] 종목 리스트...")
    listing = fdr.StockListing('KOSPI')
    listing.columns = [c.strip() for c in listing.columns]
    code_col = next((c for c in listing.columns if 'code' in c.lower()), None)
    name_col = next((c for c in listing.columns if 'name' in c.lower()), None)
    tickers = list(zip(
        listing[code_col].astype(str).str.zfill(6),
        listing[name_col].astype(str),
    ))
    print(f"    → {len(tickers)}개 종목")

    print("\n[3/3] 데이터 수집 및 포트폴리오 백테스팅...")
    ticker_frames = {}
    skip = 0
    for code, name in tqdm(tickers, ncols=72):
        df = prepare_ticker_data(code, name)
        if df is None:
            skip += 1
            continue
        ticker_frames[code] = df
        time.sleep(0.03)

    print(f"    → 분석 가능 {len(ticker_frames)}개  |  건너뜀 {skip}개")
    all_trades = run_portfolio_backtest(ticker_frames, market_ok)
    print(f"    → 거래 {len(all_trades)}건")

    if not all_trades:
        print("\n⚠  거래 없음.")
        return

    # 결과 분석
    res = pd.DataFrame(all_trades).sort_values('entry_date')
    total = len(res)
    wins = res[res['return_pct'] > 0]
    loss = res[res['return_pct'] <= 0]
    wr = len(wins) / total * 100
    avg_r = res['return_pct'].mean()
    avg_w = wins['return_pct'].mean() if len(wins) else 0
    avg_l = loss['return_pct'].mean() if len(loss) else 0
    pf = (wins['return_pct'].sum() / abs(loss['return_pct'].sum())
          if len(loss) and loss['return_pct'].sum() != 0 else float('inf'))

    res['year'] = res['entry_date'].str[:4]
    yearly = res.groupby('year').agg(
        거래수=('return_pct', 'count'),
        승률=('return_pct', lambda x: round((x > 0).mean() * 100, 1)),
        평균수익=('return_pct', 'mean'),
        중앙값=('return_pct', 'median'),
    ).round(2)

    ec = res['exit_reason'].value_counts().to_string()

    hold_stat = res.groupby('hold_days').agg(
        건수=('return_pct', 'count'),
        승률=('return_pct', lambda x: round((x > 0).mean() * 100, 1)),
        평균=('return_pct', 'mean'),
    ).round(2)

    summary = f"""
{'='*66}
  📊 일봉 백테스팅 결과  v10  —  EnvelopeDown(Period={PERIOD}, Percent={PERCENT}%)
  기간: 3년 KOSPI  |  상한가 {ULIMIT_DAYS}일 이내 종목만
  익절 +{TARGET:.0f}%  |  손절 {STOP_LOSS:.0f}%  |  만기 {MAX_HOLD}일
  최대 포지션 {MAX_POSITIONS}개  |  재진입 제한 {REENTRY_COOLDOWN_DAYS}/{REENTRY_AFTER_STOP_DAYS}거래일
  급락 제외: 5일 {DROP_5D_LIMIT:.0f}%↓, 10일 {DROP_10D_LIMIT:.0f}%↓, {ma20_filter}
  비용: 매수 {BUY_SLIPPAGE_PCT:.2f}% + 매도 {SELL_SLIPPAGE_PCT:.2f}% + 기타 {FEE_TAX_PCT:.2f}%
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
  +9% 이상    {int((res['return_pct']>=9).sum()):>4}건  ({(res['return_pct']>=9).mean()*100:.1f}%)
  0%~+9%      {int(((res['return_pct']>=0)&(res['return_pct']<9)).sum()):>4}건  ({((res['return_pct']>=0)&(res['return_pct']<9)).mean()*100:.1f}%)
  -16%~0%     {int(((res['return_pct']>=-16)&(res['return_pct']<0)).sum()):>4}건  ({((res['return_pct']>=-16)&(res['return_pct']<0)).mean()*100:.1f}%)
  -16% 미만   {int((res['return_pct']<-16).sum()):>4}건  ({(res['return_pct']<-16).mean()*100:.1f}%)
{'='*66}
"""
    print(summary)

    cols = ['name', 'code', 'entry_date', 'exit_date', 'hold_days',
            'entry_price', 'entry_exec_price', 'exit_price', 'exit_exec_price',
            'return_pct', 'exit_reason']
    print("  🏆 수익 TOP 10")
    print(res.nlargest(10, 'return_pct')[cols].to_string(index=False))
    print()
    worst_losses = res[res['return_pct'] < 0].nsmallest(10, 'return_pct')
    print("  ⚠  손실 WORST 10")
    print(worst_losses[cols].to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / 'backtest_result_v10.csv'
    summary_path = RESULTS_DIR / 'backtest_summary_v10.txt'
    res.to_csv(result_path, index=False, encoding='utf-8-sig')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary)
        f.write("\n\n[ 수익 TOP 10 ]\n" + res.nlargest(10, 'return_pct')[cols].to_string(index=False))
        f.write("\n\n[ 손실 WORST 10 ]\n" + worst_losses[cols].to_string(index=False))

    print(f"\n  💾 {result_path} ({total}행) / {summary_path} 저장")
    print("=" * 66)


if __name__ == '__main__':
    main()
