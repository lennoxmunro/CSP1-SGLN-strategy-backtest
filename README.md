# From Intraday FX Hype to 23-Year Trend Breakouts: A Quant Research Log

This repository documents an iterative, hypothesis-driven quantitative research journey starting from a viral 30-minute GBP/USD momentum strategy claim (+55.7% in 1 month) and evolving through multi-year out-of-sample testing, transaction cost modelling, cross-asset breakouts, and a 10,000-run Monte Carlo simulation.

---

## Summary of Research Iterations

| Stage | Hypothesis Tested | Dataset & Friction | Result | Key Quant Lesson Learned |
| :--- | :--- | :--- | :--- | :--- |
| **1. 30m FX Momentum** (01_fx_30m_momentum_hype) | Short GBP/USD on 30m zero-line momentum cross (1:1 R:R, 07:00-17:00 London). | 60 days (yfinance) -> expanded to **5 years (2021-2025, 60,634 bars)** with 1.2-pip spread & FCA 30:1 leverage. | 60-day run showed 2.18 PF, but 5-year test collapsed to **0.84 PF (-89.1% MaxDD)**. | **Regime Luck & Spread Drag:** Small 60-day samples hide negative expectancy; 1.2-pip spreads destroy tight 15-20 pip intraday targets. |
| **2. Zero-Lag & 30m Tournament** (01_fx_30m_momentum_hype) | Replace lagging indicators with RSI pullbacks, Bollinger fades, London breakouts, and zero-lag Asian liquidity sweeps. | **5 years (2021-2025)** GBP/USD 30m candles, including 0.6-pip raw ECN spreads & trailing stops. | Every 30m strategy bled out (0.67 to 0.85 PF). | **Intraday FX Efficiency:** 30-minute spot FX is dominated by non-technical institutional flow; removing indicator lag cannot create an edge where noise dominates. |
| **3. 4H Regime-Switching & Blind 2026** (02_fx_4h_regime_switching) | Move to **4-Hour (4h)** bars; combine ADX regime filter (Trend Sell + Range Fade Buy), overnight UK swap fees, multi-pair (EUR/USD, USD/JPY), and **2026 blind test**. | **2021-2025** resampled 4h bars + 22:00 London rollover & Wednesday 3x swaps + **2026 blind data**. | 2021-2025 GBP/USD reached 1.39 PF (+23.2%), but failed on USD/JPY (0.64 PF) and **2026 blind test (0.56 PF, £929)**. | **In-Sample Pruning Bias:** Pruning losing rules *after* seeing historical behaviour creates curve-fitting that fails immediately on unseen out-of-sample years. |
| **4. Multi-Asset Breakouts & Monte Carlo** (03 & 04) | Pivot to daily trend breakouts (**S&P 500** & **Gold**) using 200 SMA + 50-Day High + 3.0x ATR trailing stops (1x unleveraged), followed by a **10,000-path Monte Carlo bootstrap**. | **23 years (2004-2026)** split into 2017-2026 discovery, **2004-2016 blind crisis test** (incl. 2008 crash), and **10,000 simulated futures**. | Profitable across **both decades** (£1,000 -> **£1,354.39**, -6.92% MaxDD); Monte Carlo showed **90.9% win probability** (-17.5% 1-in-20 MaxDD). | **Cross-Decade Robustness & Tail Risk:** Uncapped ATR trailing stops above the 200 SMA survive 2008 and 2022 crashes without curve-fitting, while Monte Carlo quantifies realistic losing-streak drawdowns. |

---

## Repository Structure
- **01_fx_30m_momentum_hype/** - Initial 30m replication, UK session filters, multi-year CSV ingestion, and 30m strategy tournament.
- **02_fx_4h_regime_switching/** - 4-hour resampling, ADX regime switching, UK overnight swap modelling, multi-pair portfolio, and 2026 blind test.
- **03_multi_asset_breakout_23yr/** - 2017-2026 discovery and 2004-2016 unseen crisis stress tests across FTSE 100, S&P 500, and Gold.
- **04_monte_carlo_and_live_scanner/** - 10,000-run bootstrap Monte Carlo simulation and live daily breakout & ATR trailing-stop scanner.

## Setup & Usage
1. Install dependencies: pip install -r requirements.txt
2. Run the daily signal scanner: python 04_monte_carlo_and_live_scanner/live_isa_scanner.py

---

## Key Visual Results

### 1. Debunking the 30-Minute FX Strategy (2021-2025)
![5-Year 30m GBP/USD Decay](images/01_fx_30m_decay.png)

### 2. Blind Out-of-Sample Stress Test (2004-2016 incl. 2008 Crash)
![2004-2016 Blind Multi-Asset Test](images/02_blind_2008_crisis_test.png)

### 3. 10,000-Run Monte Carlo Risk Simulation
![Monte Carlo Confidence Fan](images/03_monte_carlo_fan.png)
