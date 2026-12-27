import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_historical_gbpusd(data_folder: str) -> pd.DataFrame:
  csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))
  if not csv_files:
    raise FileNotFoundError(
        f"No CSVs found in '{data_folder}'. Put your 2021-2025 CSVs there"
        " first."
    )

  print(f"Loading {len(csv_files)} CSV file(s)...")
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
  print(f"Ready: {len(ohlc_30m):,} 30-minute candles (2021-2025).\n")
  return ohlc_30m


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
  data = df.copy()

  # ATR (14)
  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)
  data["ATR"] = tr.rolling(14).mean()

  # 200 EMA
  data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()

  # RSI (14)
  delta = data["Close"].diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  rs = gain / loss.replace(0, np.nan)
  data["RSI"] = 100 - (100 / (1 + rs))

  # Bollinger Bands (20, 2.2)
  data["BB_Mid"] = data["Close"].rolling(20).mean()
  data["BB_Std"] = data["Close"].rolling(20).std()
  data["BB_Upper"] = data["BB_Mid"] + 2.2 * data["BB_Std"]
  data["BB_Lower"] = data["BB_Mid"] - 2.2 * data["BB_Std"]

  # Momentum (20)
  data["Mom20"] = data["Close"] - data["Close"].shift(20)

  # UK Session (07:00 - 17:00 London)
  data["In_UK"] = (data.index.hour >= 7) & (data.index.hour < 17)
  return data

def execute_uk_simulation(
    data: pd.DataFrame,
    long_cond: pd.Series,
    short_cond: pd.Series,
    sl_atr_mult: float = 2.0,
    rr_ratio: float = 1.0,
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
  stop_loss = 0.0
  take_profit = 0.0
  trade_risk_gbp = 0.0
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
      if low_arr[i] <= stop_loss:
        capital -= trade_risk_gbp
        records.append({
            "time": ts,
            "side": "LONG",
            "pnl": -trade_risk_gbp,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif high_arr[i] >= take_profit:
        capital += trade_risk_gbp * rr_ratio
        records.append({
            "time": ts,
            "side": "LONG",
            "pnl": trade_risk_gbp * rr_ratio,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    elif position == -1:
      if high_arr[i] + spread_cost >= stop_loss:
        capital -= trade_risk_gbp
        records.append({
            "time": ts,
            "side": "SHORT",
            "pnl": -trade_risk_gbp,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif low_arr[i] + spread_cost <= take_profit:
        capital += trade_risk_gbp * rr_ratio
        records.append({
            "time": ts,
            "side": "SHORT",
            "pnl": trade_risk_gbp * rr_ratio,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    if position == 0 and pd.notna(atr_arr[i - 1]):
      if long_arr[i - 1] or short_arr[i - 1]:
        atr_dist = atr_arr[i - 1] * sl_atr_mult
        sl_pips = atr_dist / pip_size
        if sl_pips > 0:
          raw_open = open_arr[i]
          risk_per_lot_gbp = sl_pips * (10.0 / raw_open)
          lots = np.floor(((capital * risk_pct) / risk_per_lot_gbp) * 100) / 100.0
          max_lots = (
              np.floor(((capital * max_leverage) / 100000.0) * 100) / 100.0
          )
          lots = min(lots, max_lots)

          if lots >= 0.01:
            trade_risk_gbp = lots * risk_per_lot_gbp
            if long_arr[i - 1]:
              position = 1
              entry = raw_open + spread_cost
              stop_loss = entry - atr_dist
              take_profit = entry + (atr_dist * rr_ratio)
            else:
              position = -1
              entry = raw_open
              stop_loss = entry + atr_dist
              take_profit = entry - (atr_dist * rr_ratio)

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

def run_tournament(data: pd.DataFrame):
  strategies = {}

  # 1. Trend Pullback: 200 EMA + RSI(14) Oversold/Overbought
  s1_long = data["In_UK"] & (data["Close"] > data["EMA200"]) & (data["RSI"] < 30)
  s1_short = data["In_UK"] & (data["Close"] < data["EMA200"]) & (data["RSI"] > 70)
  strategies["1. 200EMA + RSI Pullback"] = execute_uk_simulation(
      data, s1_long, s1_short, sl_atr_mult=2.0, rr_ratio=1.2
  )

  # 2. Bollinger Band Mean Reversion (Fade 2.2 SD extremes)
  s2_long = data["In_UK"] & (data["Close"] < data["BB_Lower"])
  s2_short = data["In_UK"] & (data["Close"] > data["BB_Upper"])
  strategies["2. Bollinger Mean-Rev"] = execute_uk_simulation(
      data, s2_long, s2_short, sl_atr_mult=1.8, rr_ratio=1.0
  )

  # 3. London Open Breakout (08:00 London breaks 00:00-07:30 Asian Range)
  asian = data[data.index.hour < 8]
  asian_high = asian["High"].groupby(asian.index.date).max()
  asian_low = asian["Low"].groupby(asian.index.date).min()
  day_high = pd.Series(data.index.date, index=data.index).map(asian_high)
  day_low = pd.Series(data.index.date, index=data.index).map(asian_low)

  is_london_morning = (data.index.hour >= 8) & (data.index.hour <= 11)
  s3_long = (
      is_london_morning
      & (data["Close"] > day_high)
      & (data["Close"].shift(1) <= day_high.shift(1))
  )
  s3_short = (
      is_london_morning
      & (data["Close"] < day_low)
      & (data["Close"].shift(1) >= day_low.shift(1))
  )
  strategies["3. London Open Breakout"] = execute_uk_simulation(
      data, s3_long, s3_short, sl_atr_mult=2.0, rr_ratio=1.5
  )

  # 4. Inverted Momentum (Fade zero-line crosses instead of chasing)
  s4_long = data["In_UK"] & (data["Mom20"] < 0) & (data["Mom20"].shift(1) >= 0)
  s4_short = data["In_UK"] & (data["Mom20"] > 0) & (data["Mom20"].shift(1) <= 0)
  strategies["4. Inverted Mom20 Fade"] = execute_uk_simulation(
      data, s4_long, s4_short, sl_atr_mult=2.0, rr_ratio=1.0
  )

  print(
      f"{'Strategy':<25} | {'Trades':<6} | {'Win%':<7} | {'PF':<6} |"
      f" {'MaxDD%':<8} | {'End (£)':<10}"
  )
  print("-" * 75)
  for name, res in strategies.items():
    print(
        f"{name:<25} | {res['trades']:<6} | {res['win_rate']:<6.1f}% |"
        f" {res['pf']:<6.2f} | {res['max_dd']:<7.2f}% | £{res['final']:,.2f}"
    )

  best_name = max(strategies, key=lambda k: strategies[k]["final"])
  best_res = strategies[best_name]
  print(f"\n>>> Top Performer: {best_name} (£{best_res['final']:,.2f}) <<<")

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
    plt.plot(
        res["dates"],
        res["eq"],
        linewidth=1.6,
        label=f"{name} (£{res['final']:,.0f})",
    )
  plt.axhline(
      1000, color="black", linestyle="--", linewidth=1, label="Start (£1,000)"
  )
  plt.title(
      "5-Year GBP/USD 30m Quant Tournament (2021-2025 | UK £1,000 Account)"
  )
  plt.ylabel("Account Equity (£ GBP)")
  plt.xlabel("Date")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  script_dir = os.path.dirname(os.path.abspath(__file__))
  data_dir = os.path.join(script_dir, "data")
  raw_df = load_historical_gbpusd(data_dir)
  prepared_df = prepare_indicators(raw_df)
  run_tournament(prepared_df)

