import yfinance as yf
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

tickers = {
    '005930.KS': '삼성전자',
    '000660.KS': 'SK하이닉스',
    '005380.KS': '현대차',
    '035420.KS': 'NAVER',
    '005490.KS': 'POSCO',
    '051910.KS': 'LG화학',
    '006400.KS': '삼성SDI',
    '035720.KS': '카카오',
    '028260.KS': '삼성물산',
    '012330.KS': '현대모비스',
}

# 모든 종목 종가 한번에 가져오기
prices = pd.DataFrame()
for ticker, name in tickers.items():
    df = yf.download(ticker, start="2020-01-01", end="2024-12-31", progress=False)
    if not df.empty:
        prices[name] = df['Close']

# 일일 수익률
returns = prices.pct_change()

# 균등 비중 포트폴리오 (10종목 각 10%)
portfolio_return = returns.mean(axis=1)  # 매일 10종목 평균 수익률
portfolio_cumret = (1 + portfolio_return).cumprod()

# 개별 종목 누적 수익률
cumrets = (1 + returns).cumprod()

# MDD, 샤프 계산
mdd = ((portfolio_cumret - portfolio_cumret.cummax()) / portfolio_cumret.cummax()).min() * 100
sharpe = (portfolio_return.mean() / portfolio_return.std()) * np.sqrt(252)
ret = (portfolio_cumret.iloc[-1] - 1) * 100

print("=" * 35)
print(f"[균등 포트폴리오 결과]")
print(f"  수익률: {ret:.1f}%")
print(f"  MDD:   {mdd:.1f}%")
print(f"  샤프:   {sharpe:.2f}")
print("=" * 35)

# 그래프
plt.figure(figsize=(12, 6))
for col in cumrets.columns:
    plt.plot(cumrets[col], alpha=0.3, linewidth=1)
plt.plot(portfolio_cumret, color='black', linewidth=2.5, label='균등 포트폴리오')
plt.title("개별 종목 vs 균등 포트폴리오")
plt.xlabel("날짜")
plt.ylabel("누적 수익률")
plt.legend()
plt.grid(True)
plt.show()