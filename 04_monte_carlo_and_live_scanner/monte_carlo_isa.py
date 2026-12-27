import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

def extract_historical_trade_returns() -> np.ndarray:
  tickers = {"SP_500": "^GSPC", "GOLD": "GC=F"}
  all_trade_pct_returns = []

  print("Extracting 23 years (2004-2026) of real trade outcomes for S&P 500 & Gold...")

  for name, ticker in tickers.items():
    df = yf.download(ticker, start="2003-01-01", end="2026-12-28", interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    df = df[list(("Open", "High", "Low", "Close"))].dropna()

    tr = pd.concat(
        list((
            df["High"] - df["Low"],
            (df["High"] - df["Close"].shift(1)).abs(),
            (df["Low"] - df["Close"].shift(1)).abs(),
        )),
        axis=1,
    ).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["High50"] = df["High"].rolling(50).max().shift(1)

    start_idx = max(201, df.index.get_indexer([pd.Timestamp("2004-01-01")], method="bfill")[0])

    in_pos = False
    entry_price = 0.0
    stop_loss = 0.0
    highest_high = 0.0
    pos_weight = 0.0
    cost_bps = 0.0005  # 0.05% round-trip UK ETF spread cost

    for i in range(start_idx, len(df)):
      row = df.iloc[i]
      prev = df.iloc[i - 1]

      if in_pos:
        highest_high = max(highest_high, row["High"])
        trail_stop = highest_high - (prev["ATR"] * 3.0)
        active_stop = max(stop_loss, trail_stop)

        if row["Low"] <= active_stop:
          exit_p = active_stop * (1 - cost_bps)
          raw_return = (exit_p - entry_price) / entry_price
          # Portfolio-level return contribution on this trade
          portfolio_trade_return = raw_return * pos_weight
          all_trade_pct_returns.append(portfolio_trade_return)
          in_pos = False

      if not in_pos and pd.notna(prev["SMA200"]) and pd.notna(prev["ATR"]):
        if prev["Close"] > prev["SMA200"] and prev["Close"] > prev["High50"]:
          sl_dist = prev["ATR"] * 2.5
          if sl_dist > 0:
            raw_open = row["Open"]
            entry_price = raw_open * (1 + cost_bps)
            stop_loss = entry_price - sl_dist
            highest_high = entry_price

            # Matches our 2% risk sizing capped at 50% portfolio bucket (1x cash)
            stop_pct = sl_dist / entry_price
            pos_weight = min(0.02 / stop_pct, 0.50)
            in_pos = True

  returns_arr = np.array(all_trade_pct_returns)
  print(f"Collected {len(returns_arr)} historical trades across S&P 500 and Gold.\n")
  return returns_arr
def run_monte_carlo(
    trade_returns: np.ndarray,
    num_simulations: int = 10000,
    trades_per_sim: int = 100,  # ~12-14 years of trading
    initial_capital: float = 1000.0,
):
  rng = np.random.default_rng(seed=42)

  # Bootstrap sampling WITH replacement across 10,000 randomized paths
  sampled_returns = rng.choice(
      trade_returns, size=(num_simulations, trades_per_sim), replace=True
  )

  # Compound equity paths
  growth_factors = 1.0 + sampled_returns
  equity_paths = np.column_stack([
      np.full(num_simulations, initial_capital),
      initial_capital * np.cumprod(growth_factors, axis=1),
  ])

  final_balances = equity_paths[:, -1]

  # Calculate Max Drawdown for every single simulated future
  running_peaks = np.maximum.accumulate(equity_paths, axis=1)
  drawdowns = (equity_paths - running_peaks) / running_peaks * 100.0
  max_drawdowns = drawdowns.min(axis=1)

  prob_profit = np.mean(final_balances > initial_capital) * 100.0
  prob_ruin_20 = np.mean(max_drawdowns < -20.0) * 100.0

  print("=====================================================================")
  print(f" MONTE CARLO SIMULATION ({num_simulations:,} Futures x {trades_per_sim} Trades | £1,000)")
  print("=====================================================================")
  print(f"Probability of Profit (>£1,000):    {prob_profit:.1f}%")
  print(f"Chance of >20% Drawdown:            {prob_ruin_20:.1f}%\n")

  print("--- Ending Balance Distribution ---")
  print(f"  95th Percentile (Lucky Streak):   £{np.percentile(final_balances, 95):,.2f}")
  print(f"  75th Percentile (Good Run):       £{np.percentile(final_balances, 75):,.2f}")
  print(f"  50th Percentile (Median Future):  £{np.percentile(final_balances, 50):,.2f}")
  print(f"  25th Percentile (Slow Run):       £{np.percentile(final_balances, 25):,.2f}")
  print(f"   5th Percentile (Unlucky Streak): £{np.percentile(final_balances, 5):,.2f}\n")

  print("--- Maximum Drawdown Risk ---")
  print(f"  Median Max Drawdown:              {np.median(max_drawdowns):.2f}%")
  print(f"  95th Percentile Worst Drawdown:   {np.percentile(max_drawdowns, 5):.2f}% (1-in-20 worst case)")
  print(f"  99th Percentile Worst Drawdown:   {np.percentile(max_drawdowns, 1):.2f}% (1-in-100 worst case)")

  # Plot Confidence Fan Chart + 50 Sample Paths
  plt.figure(figsize=(12, 6))
  x_axis = np.arange(trades_per_sim + 1)

  # Plot 50 faint individual random paths
  for idx in range(50):
    plt.plot(x_axis, equity_paths[idx], color="gray", alpha=0.15, linewidth=0.8)

  # Shaded confidence intervals
  p5 = np.percentile(equity_paths, 5, axis=0)
  p25 = np.percentile(equity_paths, 25, axis=0)
  p50 = np.percentile(equity_paths, 50, axis=0)
  p75 = np.percentile(equity_paths, 75, axis=0)
  p95 = np.percentile(equity_paths, 95, axis=0)

  plt.fill_between(x_axis, p5, p95, color="#1f77b4", alpha=0.15, label="5th–95th Percentile (90% Confidence)")
  plt.fill_between(x_axis, p25, p75, color="#1f77b4", alpha=0.30, label="25th–75th Percentile (Middle 50%)")
  plt.plot(x_axis, p50, color="#1f77b4", linewidth=2.5, label=f"Median Path (£{p50[-1]:,.0f})")
  plt.plot(x_axis, p5, color="#d62728", linestyle="--", linewidth=1.4, label=f"5th Percentile Unlucky (£{p5[-1]:,.0f})")
  plt.axhline(initial_capital, color="black", linestyle=":", linewidth=1.2, label="Start (£1,000)")

  plt.title("Monte Carlo Simulation: 10,000 Randomized Futures (S&P 500 + Gold Breakout | UK £1,000)")
  plt.xlabel("Trade Number (100 Trades ≈ 12-14 Years)")
  plt.ylabel("Account Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend(loc="upper left")
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  hist_returns = extract_historical_trade_returns()
  run_monte_carlo(hist_returns)
