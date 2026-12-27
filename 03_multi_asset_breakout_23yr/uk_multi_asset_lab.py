import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

def fetch_10yr_assets() -> dict:
  tickers = {
      "FTSE_100": "^FTSE",
      "SP_500": "^GSPC",
      "GOLD": "GC=F",
  }
  assets = {}
  print("Downloading 10 years (2016-2026) of daily data for FTSE 100, S&P 500, and Gold...")

  for name, ticker in tickers.items():
    df = yf.download(ticker, start="2016-01-01", end="2026-12-28", interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    df = df[list(("Open", "High", "Low", "Close"))].dropna()

    # Core structural indicators
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift(1)).abs()
    low_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)

    df["ATR"] = tr.rolling(14).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["SMA5"] = df["Close"].rolling(5).mean()
    df["High50"] = df["High"].rolling(50).max().shift(1)

    # Short-term RSI(3) for sharp institutional pullback detection
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 3, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 3, adjust=False).mean()
    df["RSI3"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    assets[name] = df
    print(f"  Loaded {name}: {len(df):,} trading days.")
  return assets
def backtest_single_asset(
    df: pd.DataFrame,
    mode: str = "pullback",  # "pullback" or "breakout"
    initial_capital: float = 1000.0,
    risk_pct: float = 0.02,
    cost_bps: float = 0.0005,  # Realistic UK spread/ETF cost (0.05% round-trip)
):
  data = df.copy()
  start_idx = data.index.get_indexer([pd.Timestamp("2017-01-01")], method="bfill")[0]
  start_idx = max(201, start_idx)

  capital = initial_capital
  equity_curve = list((capital,))
  equity_dates = list((data.index[start_idx],))

  in_pos = False
  entry_price = 0.0
  stop_loss = 0.0
  shares = 0.0
  highest_high = 0.0
  records = []

  for i in range(start_idx, len(data)):
    row = data.iloc[i]
    prev = data.iloc[i - 1]
    ts = data.index[i]

    if in_pos:
      if mode == "pullback":
        # Exit on Stop-Loss OR when price snaps back above 5-day SMA
        if row["Low"] <= stop_loss:
          exit_p = stop_loss * (1 - cost_bps)
          pnl = (exit_p - entry_price) * shares
          capital += pnl
          records.append({"date": ts, "pnl": pnl, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          in_pos = False
        elif prev["Close"] > prev["SMA5"]:
          exit_p = row["Open"] * (1 - cost_bps)
          pnl = (exit_p - entry_price) * shares
          capital += pnl
          records.append({"date": ts, "pnl": pnl, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          in_pos = False

      elif mode == "breakout":
        # Uncapped 3.0x ATR Chandelier Trailing Stop
        highest_high = max(highest_high, row["High"])
        trail_stop = highest_high - (prev["ATR"] * 3.0)
        active_stop = max(stop_loss, trail_stop)
        if row["Low"] <= active_stop:
          exit_p = active_stop * (1 - cost_bps)
          pnl = (exit_p - entry_price) * shares
          capital += pnl
          records.append({"date": ts, "pnl": pnl, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          in_pos = False

    if not in_pos and pd.notna(prev["SMA200"]) and pd.notna(prev["ATR"]):
      enter = False
      if mode == "pullback" and prev["Close"] > prev["SMA200"] and prev["RSI3"] < 20:
        enter = True
        sl_dist = prev["ATR"] * 2.5
      elif mode == "breakout" and prev["Close"] > prev["SMA200"] and prev["Close"] > prev["High50"]:
        enter = True
        sl_dist = prev["ATR"] * 2.5

      if enter and sl_dist > 0:
        raw_open = row["Open"]
        entry_price = raw_open * (1 + cost_bps)
        stop_loss = entry_price - sl_dist
        highest_high = entry_price

        # Risk 2% of capital, capped at 100% cash (1x unleveraged) for safety
        risk_shares = (capital * risk_pct) / sl_dist
        max_cash_shares = capital / entry_price
        shares = min(risk_shares, max_cash_shares)

        if shares > 0:
          in_pos = True

  trades_df = pd.DataFrame(records)
  eq_series = pd.Series(equity_curve, index=equity_dates)
  wins = trades_df[trades_df["pnl"] > 0]["pnl"] if len(trades_df) else pd.Series(dtype=float)
  losses = trades_df[trades_df["pnl"] < 0]["pnl"] if len(trades_df) else pd.Series(dtype=float)

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_series.values)
  max_dd = ((eq_series.values - peak) / peak * 100).min()

  return {
      "trades": len(trades_df),
      "win_rate": win_rate,
      "pf": pf,
      "max_dd": max_dd,
      "final": capital,
      "eq": eq_series,
      "df": trades_df,
  }

def run_multi_asset_lab(assets: dict):
  print("\n=========================================================================")
  print(" 10-YEAR UK MULTI-ASSET QUANT LAB (2017-2026 | £1,000 Start | 1x Unleveraged)")
  print("=========================================================================")
  print(f"{'Asset & Strategy':<32} | {'Trades':<6} | {'Win%':<7} | {'PF':<6} | {'MaxDD%':<8} | {'End (£)':<10}")
  print("-" * 82)

  results = {}
  for asset_name, df in assets.items():
    for mode in list(("pullback", "breakout")):
      label = f"{asset_name} ({mode.capitalize()})"
      res = backtest_single_asset(df, mode=mode)
      results[label] = res
      print(
          f"{label:<32} | {res['trades']:<6} | {res['win_rate']:<6.1f}% |"
          f" {res['pf']:<6.2f} | {res['max_dd']:<7.2f}% | £{res['final']:,.2f}"
      )

  # Build COMBINED 3-ASSET BREAKOUT Portfolio (£333.33 allocated to each)
  p_ftse = backtest_single_asset(assets["FTSE_100"], "breakout", initial_capital=333.33)["eq"]
  p_sp500 = backtest_single_asset(assets["SP_500"], "breakout", initial_capital=333.33)["eq"]
  p_gold = backtest_single_asset(assets["GOLD"], "breakout", initial_capital=333.34)["eq"]

  master_idx = p_ftse.index.union(p_sp500.index).union(p_gold.index).sort_values()
  comb_eq = (
      p_ftse.reindex(master_idx).ffill().fillna(333.33)
      + p_sp500.reindex(master_idx).ffill().fillna(333.33)
      + p_gold.reindex(master_idx).ffill().fillna(333.34)
  )
  comb_peak = np.maximum.accumulate(comb_eq.values)
  comb_dd = ((comb_eq.values - comb_peak) / comb_peak * 100).min()

  print("-" * 82)
  print(
      f"{'COMBINED 3-ASSET BREAKOUT':<32} | {'ALL':<6} | {'---':<7} |"
      f" {'---':<6} | {comb_dd:<7.2f}% | £{comb_eq.iloc[-1]:,.2f}"
  )

  # Plot Top Curves + Combined Portfolio
  plt.figure(figsize=(12, 6))
  plt.plot(comb_eq.index, comb_eq.values, color="black", linewidth=2.4, label=f"Combined Portfolio (£{comb_eq.iloc[-1]:,.0f})")
  for label in list(("FTSE_100 (Pullback)", "SP_500 (Pullback)", "GOLD (Pullback)", "GOLD (Breakout)")):
    r = results[label]
    plt.plot(r["eq"].index, r["eq"].values, linewidth=1.4, alpha=0.85, label=f"{label} (£{r['final']:,.0f})")

  plt.axhline(1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)")
  plt.title("10-Year UK Multi-Asset Quant Lab: FTSE 100, S&P 500 & Gold (2017-2026)")
  plt.ylabel("Account Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  asset_data = fetch_10yr_assets()
  run_multi_asset_lab(asset_data)
