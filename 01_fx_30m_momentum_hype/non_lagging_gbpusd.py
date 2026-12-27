import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_historical_gbpusd(data_folder: str) -> pd.DataFrame:
  csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))
  frames = []
  for file_path in csv_files:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
      first_line = f.readline()
    if ";" in first_line:
      temp = pd.read_csv(
          file_path,
          sep=";",
          header=None,
          names=list(("DateTime", "Open", "High", "Low", "Close", "Volume")),
      )
      temp["DateTime"] = pd.to_datetime(
          temp["DateTime"], format="%Y%m%d %H%M%S", errors="coerce"
      )
      temp = temp.dropna(subset=list(("DateTime",))).set_index("DateTime")
      temp.index = temp.index.tz_localize("Etc/GMT+5").tz_convert(
          "Europe/London"
      )
    else:
      temp = pd.read_csv(file_path)
      time_col = temp.columns[0]
      temp[time_col] = pd.to_datetime(
          temp[time_col], dayfirst=True, errors="coerce"
      )
      temp = temp.dropna(subset=list((time_col,))).set_index(time_col)
      temp.columns = [c.strip().capitalize() for c in temp.columns]
      temp.index = (
          temp.index.tz_localize("UTC").tz_convert("Europe/London")
          if temp.index.tz is None
          else temp.index.tz_convert("Europe/London")
      )
    frames.append(temp[list(("Open", "High", "Low", "Close"))])

  full_df = pd.concat(frames).sort_index()
  full_df = full_df[~full_df.index.duplicated(keep="first")]
  return (
      full_df.resample("30min")
      .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
      .dropna()
  )


def run_liquidity_sweep_backtest(
    df: pd.DataFrame,
    atr_sl_mult: float = 1.5,
    trail_atr_mult: float = 2.5,
    spread_pips: float = 0.6,  # UK raw-spread ECN + commission equivalent (e.g., Pepperstone UK)
    initial_capital: float = 1000.0,
    risk_pct: float = 0.02,
    max_leverage: float = 30.0,
):
  data = df.copy()
  pip_size = 0.0001
  spread_cost = spread_pips * pip_size

  # 1. Pure Volatility (ATR 14) - no lagging moving averages or oscillators
  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)
  data["ATR"] = tr.rolling(14).mean()

  # 2. Overnight Asian Session Range (00:00 to 07:30 London Time)
  asian = data[data.index.hour < 8]
  asian_high_map = asian["High"].groupby(asian.index.date).max()
  asian_low_map = asian["Low"].groupby(asian.index.date).min()

  data["Asian_High"] = pd.Series(data.index.date, index=data.index).map(
      asian_high_map
  )
  data["Asian_Low"] = pd.Series(data.index.date, index=data.index).map(
      asian_low_map
  )

  # 3. Zero-Lag Liquidity Sweep Triggers (08:00 - 11:30 London Morning)
  # Bullish Sweep: Candle wicks below Asian Low (sweeps stops) but closes back ABOVE Asian Low
  in_london_open = (data.index.hour >= 8) & (data.index.hour <= 11)
  data["Sweep_Long"] = (
      in_london_open
      & (data["Low"] < data["Asian_Low"])
      & (data["Close"] > data["Asian_Low"])
  )
  # Bearish Sweep: Candle wicks above Asian High (sweeps stops) but closes back BELOW Asian High
  data["Sweep_Short"] = (
      in_london_open
      & (data["High"] > data["Asian_High"])
      & (data["Close"] < data["Asian_High"])
  )

  capital = initial_capital
  equity_curve = list((capital,))
  equity_dates = list((data.index[20],))

  position = 0
  entry_price = 0.0
  stop_loss = 0.0
  risk_per_pip_gbp = 0.0
  highest_since_entry = 0.0
  lowest_since_entry = 0.0
  records = []

  for i in range(20, len(data)):
    row = data.iloc[i]
    prev_row = data.iloc[i - 1]
    ts = data.index[i]

    # Manage Open Long with Asymmetric Trailing Stop + End-of-Day Flat (21:00 London)
    if position == 1:
      highest_since_entry = max(highest_since_entry, row["High"])
      trailing_stop = highest_since_entry - (prev_row["ATR"] * trail_atr_mult)
      active_stop = max(stop_loss, trailing_stop)

      if row["Low"] <= active_stop or ts.hour >= 21:
        exit_price = active_stop if row["Low"] <= active_stop else row["Close"]
        pnl_pips = (exit_price - entry_price) / pip_size
        pnl_gbp = pnl_pips * risk_per_pip_gbp
        capital += pnl_gbp
        records.append({"time": ts, "pnl": pnl_gbp, "year": ts.year})
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    # Manage Open Short with Asymmetric Trailing Stop + End-of-Day Flat (21:00 London)
    elif position == -1:
      lowest_since_entry = min(lowest_since_entry, row["Low"])
      trailing_stop = lowest_since_entry + (prev_row["ATR"] * trail_atr_mult)
      active_stop = min(stop_loss, trailing_stop)

      if row["High"] + spread_cost >= active_stop or ts.hour >= 21:
        exit_price = (
            active_stop
            if row["High"] + spread_cost >= active_stop
            else row["Close"] + spread_cost
        )
        pnl_pips = (entry_price - exit_price) / pip_size
        pnl_gbp = pnl_pips * risk_per_pip_gbp
        capital += pnl_gbp
        records.append({"time": ts, "pnl": pnl_gbp, "year": ts.year})
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    # Zero-Lag Entry on Open immediately after Liquidity Sweep candle closes
    if position == 0 and pd.notna(prev_row["ATR"]):
      if prev_row["Sweep_Long"] or prev_row["Sweep_Short"]:
        atr_dist = prev_row["ATR"] * atr_sl_mult
        sl_pips = atr_dist / pip_size
        if sl_pips > 0:
          raw_open = row["Open"]
          pip_val_per_lot = 10.0 / raw_open
          lots = (
              np.floor(((capital * risk_pct) / (sl_pips * pip_val_per_lot)) * 100)
              / 100.0
          )
          max_lots = (
              np.floor(((capital * max_leverage) / 100000.0) * 100) / 100.0
          )
          lots = min(lots, max_lots)

          if lots >= 0.01:
            risk_per_pip_gbp = lots * pip_val_per_lot
            if prev_row["Sweep_Long"]:
              position = 1
              entry_price = raw_open + spread_cost
              stop_loss = entry_price - atr_dist
              highest_since_entry = entry_price
            else:
              position = -1
              entry_price = raw_open
              stop_loss = entry_price + atr_dist
              lowest_since_entry = entry_price

  trades_df = pd.DataFrame(records)
  eq_arr = np.array(equity_curve)
  wins = trades_df[trades_df["pnl"] > 0]["pnl"]
  losses = trades_df[trades_df["pnl"] < 0]["pnl"]

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_arr)
  max_dd = ((eq_arr - peak) / peak * 100).min()

  print("\n--- Zero-Lag London Liquidity Sweep (2021-2025 | UK £1,000) ---")
  print(f"Total Trades:   {len(trades_df)}")
  print(f"Win Rate:       {win_rate:.2f}%")
  print(f"Profit Factor:  {pf:.2f}")
  print(f"Max Drawdown:   {max_dd:.2f}%")
  print(f"Final Capital:  £{capital:,.2f}\n")

  for yr, grp in trades_df.groupby("year"):
    w = grp[grp["pnl"] > 0]["pnl"]
    l = grp[grp["pnl"] < 0]["pnl"]
    yr_pf = (w.sum() / abs(l.sum())) if abs(l.sum()) > 0 else 0.0
    print(
        f"{yr} | Trades: {len(grp):<4} | Win%: {len(w)/len(grp)*100:<5.1f}% |"
        f" PF: {yr_pf:<5.2f} | Net: £{grp['pnl'].sum():+,.2f}"
    )

  plt.figure(figsize=(11, 5))
  plt.plot(equity_dates, eq_arr, color="#2ca02c", linewidth=1.8, label="Zero-Lag Liquidity Sweep (£)")
  plt.axhline(1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)")
  plt.title(f"Zero-Lag GBP/USD 30m London Liquidity Sweep (2021-2025) | PF: {pf:.2f}")
  plt.ylabel("Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()


if __name__ == "__main__":
  script_dir = os.path.dirname(os.path.abspath(__file__))
  data_dir = os.path.join(script_dir, "data")
  gbpusd = load_historical_gbpusd(data_dir)
  run_liquidity_sweep_backtest(gbpusd)
