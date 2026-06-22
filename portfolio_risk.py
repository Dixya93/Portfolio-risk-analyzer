import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 5 stocks
stocks = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS', 'HDFCBANK.NS', 'WIPRO.NS']

# Download 2 years of daily price data
print("Fetching stock data...")
raw = yf.download(stocks, start='2022-01-01', end='2024-01-01', auto_adjust=True)

# Extract close prices
data = raw['Close']

# Drop any columns that are all NaN
data = data.dropna(axis=1, how='all')

# Update stocks list to match what actually downloaded
stocks = list(data.columns)

print("Data shape:", data.shape)
print(data.head())

# Calculate daily returns
returns = data.pct_change().dropna()

# Risk Metrics
volatility = returns.std() * (252**0.5)
correlation = returns.corr()
VaR_95 = returns.quantile(0.05)
sharpe = (returns.mean() * 252) / (returns.std() * (252**0.5))

print("\nVolatility:\n", volatility)
print("\nVaR (95%):\n", VaR_95)
print("\nSharpe Ratio:\n", sharpe)

# Dashboard
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Portfolio Risk Dashboard', fontsize=16, fontweight='bold')

axes[0,0].bar(stocks, volatility, color='steelblue')
axes[0,0].set_title('Annualized Volatility')
axes[0,0].set_ylabel('Volatility')
axes[0,0].set_xticklabels(stocks, rotation=15)

sns.heatmap(correlation, annot=True, cmap='coolwarm', ax=axes[0,1])
axes[0,1].set_title('Correlation Matrix')

axes[1,0].bar(stocks, VaR_95, color='tomato')
axes[1,0].set_title('Value at Risk (95%)')
axes[1,0].set_ylabel('VaR')
axes[1,0].set_xticklabels(stocks, rotation=15)

axes[1,1].bar(stocks, sharpe, color='seagreen')
axes[1,1].set_title('Sharpe Ratio')
axes[1,1].set_ylabel('Sharpe')
axes[1,1].set_xticklabels(stocks, rotation=15)

plt.tight_layout()
plt.savefig('portfolio_dashboard.png')
plt.show()

print("\nDone! Dashboard saved as portfolio_dashboard.png")