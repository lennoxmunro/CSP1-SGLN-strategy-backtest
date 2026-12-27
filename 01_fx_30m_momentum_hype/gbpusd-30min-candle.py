import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf


def load_historical_gbpusd(data_folder: str = "data") -> pd.DataFrame:
  csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))
  if not csv_files:
    print(f"No CSVs found in '{data_folder}/'. Falling back to 60d yfinance...")
    df = yf.download("GBPUSD=X", period="60d", interval="30m")
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    return df

  print(f"Found {len(csv_files)} CSV file(s). Parsing and merging...")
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
      if temp.index.tz is None:
        temp.index = temp.index.tz_localize("UTC").tz_convert("Europe/London")
      else:
        temp.index = temp.index.tz_convert("Europe/London")

    frames.append(temp[list(("Open", "High", "Low", "Close"))])

  full_df = pd.concat(frames).sort_index()
  full_df = full_df[~full_df.index.duplicated(keep="first")]

  ohlc_30m = (
      full_df.resample("30min")
      .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
      .dropna()
  )
  print(
      f"Loaded {len(ohlc_30m):,} 30-minute candles ({ohlc_30m.index.min().date()}"
      f" to {ohlc_30m.index.max().date()})."
  )
  return ohlc_30m
def run_upgraded_uk_backtest(
    df: pd.DataFrame,
    mom_period: int = 20,
    ema_period: int = 200,
    atr_period: int = 14,
    atr_mult: float = 2.0,
    rr_ratio: float = 1.0,
    risk_per_trade: float = 0.02,
    spread_pips: float = 1.2,
    initial_capital_gbp: float = 1000.0,
    max_leverage: float = 30.0,
    session_start_hour: int = 7,
    session_end_hour: int = 17,
):
  data = df.copy()
  if data.index.tz is None:
    data.index = data.index.tz_localize("UTC").tz_convert("Europe/London")
  else:
    data.index = data.index.tz_convert("Europe/London")

  pip_size = 0.0001
  spread_cost = spread_pips * pip_size

  data["Momentum"] = data["Close"] - data["Close"].shift(mom_period)
  data["EMA200"] = data["Close"].ewm(span=ema_period, adjust=False).mean()

  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  true_range = pd.concat(
      list((high_low, high_close, low_close)), axis=1
  ).max(axis=1)
  data["ATR"] = true_range.rolling(atr_period).mean()

  data["Long_Signal"] = (
      (data["Momentum"] > 0)
      & (data["Momentum"].shift(1) <= 0)
      & (data["Close"] > data["EMA200"])
  )
  data["Short_Signal"] = (
      (data["Momentum"] < 0)
      & (data["Momentum"].shift(1) >= 0)
      & (data["Close"] < data["EMA200"])
  )
  data["In_UK_Session"] = (data.index.hour >= session_start_hour) & (
      data.index.hour < session_end_hour
  )

  capital = initial_capital_gbp
  equity_curve = list((capital,))
  equity_dates = list((data.index[ema_period],))

  position = 0
  stop_loss = 0.0
  take_profit = 0.0
  trade_risk_gbp = 0.0
  trade_records = []

  start_idx = max(mom_period, ema_period, atr_period) + 1

  for i in range(start_idx, len(data)):
    row = data.iloc[i]
    prev_row = data.iloc[i - 1]
    timestamp = data.index[i]

    if position == 1:
      if row["Low"] <= stop_loss:
        capital -= trade_risk_gbp
        trade_records.append({
            "exit_time": timestamp,
            "side": "LONG",
            "pnl": -trade_risk_gbp,
            "year": timestamp.year,
        })
        equity_curve.append(capital)
        equity_dates.append(timestamp)
        position = 0
      elif row["High"] >= take_profit:
        capital += trade_risk_gbp * rr_ratio
        trade_records.append({
            "exit_time": timestamp,
            "side": "LONG",
            "pnl": trade_risk_gbp * rr_ratio,
            "year": timestamp.year,
        })
        equity_curve.append(capital)
        equity_dates.append(timestamp)
        position = 0

    elif position == -1:
      if row["High"] + spread_cost >= stop_loss:
        capital -= trade_risk_gbp
        trade_records.append({
            "exit_time": timestamp,
            "side": "SHORT",
            "pnl": -trade_risk_gbp,
            "year": timestamp.year,
        })
        equity_curve.append(capital)
        equity_dates.append(timestamp)
        position = 0
      elif row["Low"] + spread_cost <= take_profit:
        capital += trade_risk_gbp * rr_ratio
        trade_records.append({
            "exit_time": timestamp,
            "side": "SHORT",
            "pnl": trade_risk_gbp * rr_ratio,
            "year": timestamp.year,
        })
        equity_curve.append(capital)
        equity_dates.append(timestamp)
        position = 0

    if position == 0 and row["In_UK_Session"] and pd.notna(prev_row["ATR"]):
      atr_dist = prev_row["ATR"] * atr_mult
      sl_pips = atr_dist / pip_size

      if sl_pips > 0 and (prev_row["Long_Signal"] or prev_row["Short_Signal"]):
        raw_open = row["Open"]
        pip_value_per_lot_gbp = 10.0 / raw_open
        risk_per_lot_gbp = sl_pips * pip_value_per_lot_gbp

        target_risk_gbp = capital * risk_per_trade
        raw_lots = target_risk_gbp / risk_per_lot_gbp
        lots = np.floor(raw_lots * 100) / 100.0

        max_allowed_lots = (
            np.floor(((capital * max_leverage) / 100000.0) * 100) / 100.0
        )
        lots = min(lots, max_allowed_lots)

        if lots >= 0.01:
          trade_risk_gbp = lots * risk_per_lot_gbp
          if prev_row["Long_Signal"]:
            position = 1
            entry_price = raw_open + spread_cost
            stop_loss = entry_price - atr_dist
            take_profit = entry_price + (atr_dist * rr_ratio)
          elif prev_row["Short_Signal"]:
            position = -1
            entry_price = raw_open
            stop_loss = entry_price + atr_dist
            take_profit = entry_price - (atr_dist * rr_ratio)

  trades_df = pd.DataFrame(trade_records)
  equity_arr = np.array(equity_curve)

  if len(trades_df) > 0:
    wins = trades_df[trades_df["pnl"] > 0]["pnl"]
    losses = trades_df[trades_df["pnl"] < 0]["pnl"]
    total_trades = len(trades_df)
    win_rate = len(wins) / total_trades * 100
    profit_factor = (
        (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
    )
  else:
    total_trades, win_rate, profit_factor = 0, 0.0, 0.0

  running_peak = np.maximum.accumulate(equity_arr)
  drawdowns = (equity_arr - running_peak) / running_peak * 100
  max_drawdown = drawdowns.min()

  return {
      "trades": total_trades,
      "win_rate": win_rate,
      "final_capital": capital,
      "profit_factor": profit_factor,
      "max_drawdown": max_drawdown,
      "equity_curve": equity_arr,
      "equity_dates": equity_dates,
      "drawdowns": drawdowns,
      "trades_df": trades_df,
  }
def print_breakdown(trades_df: pd.DataFrame):
  if trades_df.empty:
    return

  print("\n--- Long vs. Short Performance ---")
  for side, group in trades_df.groupby("side"):
    wins = group[group["pnl"] > 0]["pnl"]
    losses = group[group["pnl"] < 0]["pnl"]
    win_pct = len(wins) / len(group) * 100
    pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
    print(
        f"{side:<6} | Trades: {len(group):<4} | Win%: {win_pct:<5.1f}% | PF:"
        f" {pf:<5.2f} | Net PnL: £{group['pnl'].sum():+,.2f}"
    )

  print("\n--- Year-by-Year Consistency Check (2021-2025) ---")
  print(
      f"{'Year':<6} | {'Trades':<6} | {'Win%':<7} | {'PF':<6} | {'Net PnL (£)':<12}"
  )
  print("-" * 48)
  for year, group in trades_df.groupby("year"):
    wins = group[group["pnl"] > 0]["pnl"]
    losses = group[group["pnl"] < 0]["pnl"]
    win_pct = len(wins) / len(group) * 100
    pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
    print(
        f"{year:<6} | {len(group):<6} | {win_pct:<6.1f}% | {pf:<6.2f} |"
        f" £{group['pnl'].sum():+,.2f}"
    )


def plot_results(res: dict):
  fig, (ax1, ax2) = plt.subplots(
      2,
      1,
      figsize=(11, 7),
      sharex=True,
      gridspec_kw={"height_ratios": list((3, 1))},
  )

  ax1.plot(
      res["equity_dates"],
      res["equity_curve"],
      color="#1f77b4",
      linewidth=1.8,
      label="Account Balance (£)",
  )
  ax1.axhline(
      1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)"
  )
  ax1.set_title(
      "Upgraded GBP/USD 30m: Long+Short | 200 EMA Filter | 2.0x ATR Stops"
      f" (PF: {res['profit_factor']:.2f})"
  )
  ax1.set_ylabel("Equity (£ GBP)")
  ax1.grid(True, alpha=0.3)
  ax1.legend()

  ax2.fill_between(
      res["equity_dates"],
      res["drawdowns"],
      0,
      color="#d62728",
      alpha=0.4,
  )
  ax2.plot(res["equity_dates"], res["drawdowns"], color="#d62728", linewidth=1)
  ax2.set_ylabel("Drawdown (%)")
  ax2.set_xlabel("Date")
  ax2.grid(True, alpha=0.3)

  plt.tight_layout()
  plt.show()


if __name__ == "__main__":
  script_dir = os.path.dirname(os.path.abspath(__file__))
  data_dir = os.path.join(script_dir, "data")

  gbpusd = load_historical_gbpusd(data_dir)
  res = run_upgraded_uk_backtest(
      gbpusd, mom_period=20, ema_period=200, atr_mult=2.0, rr_ratio=1.0
  )

  print("\n--- Upgraded 5-Year UK Backtest Summary (£1,000 Start) ---")
  print(f"Total Trades:   {res['trades']}")
  print(f"Win Rate:       {res['win_rate']:.2f}%")
  print(f"Profit Factor:  {res['profit_factor']:.2f}")
  print(f"Max Drawdown:   {res['max_drawdown']:.2f}%")
  print(f"Final Capital:  £{res['final_capital']:,.2f}")

  print_breakdown(res["trades_df"])
  plot_results(res)
