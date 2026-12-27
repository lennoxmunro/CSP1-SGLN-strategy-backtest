# CSP1 & SGLN Strategy Backtests

Python backtesting scripts evaluating intraday FX momentum rules, multi-asset daily trend breakouts (S&P 500 & Gold), and Monte Carlo drawdown risk for a UK retail account.

---

## Backtest Results

### 1. 30-Minute GBP/USD Momentum (2021-2025)
![5-Year 30m GBP/USD Decay](images/01_fx_30m_decay.png)
Testing the 30-minute zero-line momentum rule across five years of GBP/USD data with realistic UK spreads and FCA leverage limits showed steady account decay (0.84 profit factor, -89.13% max drawdown).

### 2. Multi-Asset Breakout Stress Test (2004-2016)
![2004-2016 Blind Multi-Asset Test](images/02_blind_2008_crisis_test.png)
Moving to daily candles with a 200-day SMA filter, 50-day high breakouts, and 3.0x ATR trailing stops preserved capital through the 2008 financial crisis (-7.57% max drawdown), with S&P 500 and Gold outperforming the FTSE 100.

### 3. 10,000-Run Monte Carlo Simulation
![Monte Carlo Confidence Fan](images/03_monte_carlo_fan.png)
Bootstrapping 10,000 randomised 100-trade sequences from the 23-year S&P 500 and Gold breakout returns produced a 90.9% probability of profit and a -17.46% 95th-percentile worst-case drawdown.
