import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def load_4hr_gbpusd(data_folder: str) -> pd.DataFrame:
  csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))
  if not csv_files:
    raise FileNotFoundError(
        f"No CSVs found in '{data_folder}'. Put your 2021-2025 CSVs there"
        " first."
    )

  print(f"Loading {len(csv_files)} CSV file(s) and resampling to 4-Hour bars...")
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

  # Resample 1-minute bars into clean 4-Hour OHLC candles
  ohlc_4h = (
      full_df.resample("4h")
      .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
      .dropna()
  )
  print(f"Ready: {len(ohlc_4h):,} 4-Hour candles (2021-2025).\n")
  return ohlc_4h

def prepare_4h_indicators(df: pd.DataFrame) -> pd.DataFrame:
  data = df.copy()

  # ATR (14) on 4H candles
  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)
  data["ATR"] = tr.rolling(14).mean()

  # 200 EMA (~33 trading days macro trend on 4H) & 50 EMA
  data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()
  data["EMA50"] = data["Close"].ewm(span=50, adjust=False).mean()

  # Donchian Channels (20-period & 55-period Turtle Breakout levels)
  data["Donchian_High_20"] = data["High"].rolling(20).max().shift(1)
  data["Donchian_Low_20"] = data["Low"].rolling(20).min().shift(1)
  data["Donchian_High_55"] = data["High"].rolling(55).max().shift(1)
  data["Donchian_Low_55"] = data["Low"].rolling(55).min().shift(1)

  # Momentum (20) on 4H candles
  data["Mom20"] = data["Close"] - data["Close"].shift(20)

  # RSI (14) on 4H candles
  delta = data["Close"].diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  data["RSI"] = 100 - (100 / (1 + rs))

  return data
def run_4h_simulation(
    data: pd.DataFrame,
    long_cond: pd.Series,
    short_cond: pd.Series,
    initial_sl_atr: float = 2.0,
    trail_atr: float = 3.0,  # 0.0 = fixed TP, >0 = uncapped ATR trailing stop
    fixed_rr: float = 1.5,
    spread_pips: float = 1.2,
    initial_capital: float = 1000.0,
    risk_pct: float = 0.02,
    max_leverage: float = 30.0,
):
  pip_size = 0.0001
  spread_cost = spread_pips * pip_size

  capital = initial_capital
  equity_curve = list((capital,))
  equity_dates = list((data.index[200],))

  position = 0
  entry_price = 0.0
  stop_loss = 0.0
  take_profit = 0.0
  risk_per_pip_gbp = 0.0
  highest_high = 0.0
  lowest_low = 0.0
  records = []

  long_arr = long_cond.to_numpy()
  short_arr = short_cond.to_numpy()
  open_arr = data["Open"].to_numpy()
  high_arr = data["High"].to_numpy()
  low_arr = data["Low"].to_numpy()
  atr_arr = data["ATR"].to_numpy()
  times = data.index

  for i in range(201, len(data)):
    ts = times[i]

    if position == 1:
      if trail_atr > 0:
        highest_high = max(highest_high, high_arr[i])
        active_stop = max(stop_loss, highest_high - (atr_arr[i - 1] * trail_atr))
        if low_arr[i] <= active_stop:
          pnl_pips = (active_stop - entry_price) / pip_size
          pnl_gbp = pnl_pips * risk_per_pip_gbp
          capital += pnl_gbp
          records.append({"time": ts, "side": "LONG", "pnl": pnl_gbp, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          position = 0
      else:
        if low_arr[i] <= stop_loss:
          pnl_gbp = ((stop_loss - entry_price) / pip_size) * risk_per_pip_gbp
          capital += pnl_gbp
          records.append({"time": ts, "side": "LONG", "pnl": pnl_gbp, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          position = 0
        elif high_arr[i] >= take_profit:
          pnl_gbp = ((take_profit - entry_price) / pip_size) * risk_per_pip_gbp
          capital += pnl_gbp
          records.append({"time": ts, "side": "LONG", "pnl": pnl_gbp, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          position = 0

    elif position == -1:
      if trail_atr > 0:
        lowest_low = min(lowest_low, low_arr[i])
        active_stop = min(stop_loss, lowest_low + (atr_arr[i - 1] * trail_atr))
        if high_arr[i] + spread_cost >= active_stop:
          pnl_pips = (entry_price - active_stop) / pip_size
          pnl_gbp = pnl_pips * risk_per_pip_gbp
          capital += pnl_gbp
          records.append({"time": ts, "side": "SHORT", "pnl": pnl_gbp, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          position = 0
      else:
        if high_arr[i] + spread_cost >= stop_loss:
          pnl_gbp = ((entry_price - stop_loss) / pip_size) * risk_per_pip_gbp
          capital += pnl_gbp
          records.append({"time": ts, "side": "SHORT", "pnl": pnl_gbp, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          position = 0
        elif low_arr[i] + spread_cost <= take_profit:
          pnl_gbp = ((entry_price - take_profit) / pip_size) * risk_per_pip_gbp
          capital += pnl_gbp
          records.append({"time": ts, "side": "SHORT", "pnl": pnl_gbp, "year": ts.year})
          equity_curve.append(capital)
          equity_dates.append(ts)
          position = 0

    if position == 0 and pd.notna(atr_arr[i - 1]):
      if long_arr[i - 1] or short_arr[i - 1]:
        atr_dist = atr_arr[i - 1] * initial_sl_atr
        sl_pips = atr_dist / pip_size
        if sl_pips > 0:
          raw_open = open_arr[i]
          pip_val_per_lot = 10.0 / raw_open
          lots = np.floor(((capital * risk_pct) / (sl_pips * pip_val_per_lot)) * 100) / 100.0
          max_lots = np.floor(((capital * max_leverage) / 100000.0) * 100) / 100.0
          lots = min(lots, max_lots)

          if lots >= 0.01:
            risk_per_pip_gbp = lots * pip_val_per_lot
            if long_arr[i - 1]:
              position = 1
              entry_price = raw_open + spread_cost
              stop_loss = entry_price - atr_dist
              take_profit = entry_price + (atr_dist * fixed_rr)
              highest_high = entry_price
            else:
              position = -1
              entry_price = raw_open
              stop_loss = entry_price + atr_dist
              take_profit = entry_price - (atr_dist * fixed_rr)
              lowest_low = entry_price

  trades_df = pd.DataFrame(records)
  eq_arr = np.array(equity_curve)
  wins = trades_df[trades_df["pnl"] > 0]["pnl"] if len(trades_df) else pd.Series(dtype=float)
  losses = trades_df[trades_df["pnl"] < 0]["pnl"] if len(trades_df) else pd.Series(dtype=float)

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_arr)
  max_dd = ((eq_arr - peak) / peak * 100).min()

  return {
      "trades": len(trades_df),
      "win_rate": win_rate,
      "pf": pf,
      "max_dd": max_dd,
      "final": capital,
      "eq": eq_arr,
      "dates": equity_dates,
      "df": trades_df,
  }

def run_4h_tournament(data: pd.DataFrame):
  strategies = {}

  # 1. Classic Turtle Breakout (55-bar Donchian Channel + 3.0x ATR Trailing Stop)
  s1_long = data["Close"] > data["Donchian_High_55"]
  s1_short = data["Close"] < data["Donchian_Low_55"]
  strategies["1. Turtle 55 Breakout"] = run_4h_simulation(
      data, s1_long, s1_short, initial_sl_atr=2.0, trail_atr=3.0
  )

  # 2. 4H Momentum + 200 EMA + ATR Trailing Stop (Original idea scaled to 4H!)
  s2_long = (data["Mom20"] > 0) & (data["Mom20"].shift(1) <= 0) & (data["Close"] > data["EMA200"])
  s2_short = (data["Mom20"] < 0) & (data["Mom20"].shift(1) >= 0) & (data["Close"] < data["EMA200"])
  strategies["2. 4H Mom20 + 200EMA Trail"] = run_4h_simulation(
      data, s2_long, s2_short, initial_sl_atr=2.0, trail_atr=3.0
  )

  # 3. 50/200 EMA Golden/Death Cross + 3.5x ATR Trailing Stop
  s3_long = (data["EMA50"] > data["EMA200"]) & (data["EMA50"].shift(1) <= data["EMA200"].shift(1))
  s3_short = (data["EMA50"] < data["EMA200"]) & (data["EMA50"].shift(1) >= data["EMA200"].shift(1))
  strategies["3. 50/200 EMA Cross Trail"] = run_4h_simulation(
      data, s3_long, s3_short, initial_sl_atr=2.5, trail_atr=3.5
  )

  # 4. 4H 200EMA + RSI(14) Trend Pullback (Fixed 1.5:1 Target)
  s4_long = (data["Close"] > data["EMA200"]) & (data["RSI"] < 35)
  s4_short = (data["Close"] < data["EMA200"]) & (data["RSI"] > 65)
  strategies["4. 4H 200EMA + RSI Pullback"] = run_4h_simulation(
      data, s4_long, s4_short, initial_sl_atr=2.0, trail_atr=0.0, fixed_rr=1.5
  )

  print(
      f"{'4H Strategy':<28} | {'Trades':<6} | {'Win%':<7} | {'PF':<6} |"
      f" {'MaxDD%':<8} | {'End (£)':<10}"
  )
  print("-" * 78)
  for name, res in strategies.items():
    print(
        f"{name:<28} | {res['trades']:<6} | {res['win_rate']:<6.1f}% |"
        f" {res['pf']:<6.2f} | {res['max_dd']:<7.2f}% | £{res['final']:,.2f}"
    )

  best_name = max(strategies, key=lambda k: strategies[k]["final"])
  best_res = strategies[best_name]
  print(f"\n>>> Top 4H Performer: {best_name} (£{best_res['final']:,.2f}) <<<")

  if not best_res["df"].empty:
    print(f"\n--- Year-by-Year Breakdown: {best_name} ---")
    for yr, grp in best_res["df"].groupby("year"):
      w = grp[grp["pnl"] > 0]["pnl"]
      l = grp[grp["pnl"] < 0]["pnl"]
      pf = (w.sum() / abs(l.sum())) if abs(l.sum()) > 0 else 0.0
      print(
          f"{yr} | Trades: {len(grp):<4} | Win%: {len(w)/len(grp)*100:<5.1f}% |"
          f" PF: {pf:<5.2f} | Net: £{grp['pnl'].sum():+,.2f}"
      )

  plt.figure(figsize=(12, 6))
  for name, res in strategies.items():
    plt.plot(res["dates"], res["eq"], linewidth=1.8, label=f"{name} (£{res['final']:,.0f})")
  plt.axhline(1000, color="black", linestyle="--", linewidth=1, label="Start (£1,000)")
  plt.title("5-Year GBP/USD 4-Hour Quant Tournament (2021-2025 | UK £1,000 Account)")
  plt.ylabel("Account Equity (£ GBP)")
  plt.xlabel("Date")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  script_dir = os.path.dirname(os.path.abspath(__file__))
  data_dir = os.path.join(script_dir, "data")
  raw_4h = load_4hr_gbpusd(data_dir)
  prepared_4h = prepare_4h_indicators(raw_4h)
  run_4h_tournament(prepared_4h)
