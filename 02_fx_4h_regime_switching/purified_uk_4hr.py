import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def load_4hr_gbpusd(data_folder: str) -> pd.DataFrame:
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
      full_df.resample("4h")
      .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
      .dropna()
  )

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
  data = df.copy()

  # ATR (14)
  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)
  data["ATR"] = tr.rolling(14).mean()

  # ADX (14)
  up_move = data["High"].diff()
  down_move = -data["Low"].diff()
  plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
  minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

  atr_smooth = tr.ewm(alpha=1 / 14, adjust=False).mean()
  plus_di = 100 * (
      pd.Series(plus_dm, index=data.index).ewm(alpha=1 / 14, adjust=False).mean()
      / atr_smooth
  )
  minus_di = 100 * (
      pd.Series(minus_dm, index=data.index).ewm(alpha=1 / 14, adjust=False).mean()
      / atr_smooth
  )
  dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
  data["ADX"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

  # 200 EMA, Momentum (20), RSI (14)
  data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()
  data["Mom20"] = data["Close"] - data["Close"].shift(20)

  delta = data["Close"].diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  data["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

  return data

def count_rollover_days(prev_ts: pd.Timestamp, curr_ts: pd.Timestamp) -> int:
  """Counts 22:00 London rollover deadlines crossed, with 3x swap on Wednesday."""
  rollovers = 0
  shifted_prev = prev_ts + pd.Timedelta(hours=2)
  shifted_curr = curr_ts + pd.Timedelta(hours=2)

  days_crossed = (shifted_curr.date() - shifted_prev.date()).days
  for d in range(1, days_crossed + 1):
    rollover_day = shifted_prev.date() + pd.Timedelta(days=d)
    if rollover_day.weekday() == 3:
      rollovers += 3
    elif rollover_day.weekday() in list((1, 2, 4, 5)):
      rollovers += 1
  return rollovers
def run_purified_uk_backtest(
    df: pd.DataFrame,
    adx_threshold: float = 25.0,
    spread_pips: float = 1.2,
    swap_per_microlot_gbp: float = 0.03,
    initial_capital: float = 1000.0,
    risk_pct: float = 0.02,
    max_leverage: float = 30.0,
):
  data = df.copy()
  pip_size = 0.0001
  spread_cost = spread_pips * pip_size

  capital = initial_capital
  equity_curve = list((capital,))
  equity_dates = list((data.index[200],))

  position = 0
  active_regime = ""
  active_lots = 0.0
  accumulated_swap_gbp = 0.0
  total_swap_paid_gbp = 0.0

  entry_price = 0.0
  stop_loss = 0.0
  take_profit = 0.0
  risk_per_pip_gbp = 0.0
  records = []

  for i in range(201, len(data)):
    row = data.iloc[i]
    prev = data.iloc[i - 1]
    prev_ts = data.index[i - 1]
    ts = data.index[i]

    if position != 0:
      nights = count_rollover_days(prev_ts, ts)
      if nights > 0:
        swap_fee = nights * swap_per_microlot_gbp * (active_lots / 0.01)
        accumulated_swap_gbp += swap_fee
        total_swap_paid_gbp += swap_fee

    if position == 1:
      if row["Low"] <= stop_loss:
        gross_pnl = ((stop_loss - entry_price) / pip_size) * risk_per_pip_gbp
        net_pnl = gross_pnl - accumulated_swap_gbp
        capital += net_pnl
        records.append({
            "time": ts,
            "regime": active_regime,
            "gross_pnl": gross_pnl,
            "swap": -accumulated_swap_gbp,
            "net_pnl": net_pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif row["High"] >= take_profit:
        gross_pnl = ((take_profit - entry_price) / pip_size) * risk_per_pip_gbp
        net_pnl = gross_pnl - accumulated_swap_gbp
        capital += net_pnl
        records.append({
            "time": ts,
            "regime": active_regime,
            "gross_pnl": gross_pnl,
            "swap": -accumulated_swap_gbp,
            "net_pnl": net_pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    elif position == -1:
      if row["High"] + spread_cost >= stop_loss:
        gross_pnl = ((entry_price - stop_loss) / pip_size) * risk_per_pip_gbp
        net_pnl = gross_pnl - accumulated_swap_gbp
        capital += net_pnl
        records.append({
            "time": ts,
            "regime": active_regime,
            "gross_pnl": gross_pnl,
            "swap": -accumulated_swap_gbp,
            "net_pnl": net_pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif row["Low"] + spread_cost <= take_profit:
        gross_pnl = ((entry_price - take_profit) / pip_size) * risk_per_pip_gbp
        net_pnl = gross_pnl - accumulated_swap_gbp
        capital += net_pnl
        records.append({
            "time": ts,
            "regime": active_regime,
            "gross_pnl": gross_pnl,
            "swap": -accumulated_swap_gbp,
            "net_pnl": net_pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    if position == 0 and pd.notna(prev["ATR"]) and pd.notna(prev["ADX"]):
      prev2 = data.iloc[i - 2]
      signal = 0
      regime_label = ""
      rr_target = 1.5

      if prev["ADX"] > adx_threshold:
        if (
            prev["Close"] < prev["EMA200"]
            and prev["Mom20"] < 0
            and prev2["Mom20"] >= 0
        ):
          signal = -1
          regime_label = "Trend Sell"
          rr_target = 1.8
      else:
        if prev["RSI"] < 30:
          signal = 1
          regime_label = "Range Fade Buy"
          rr_target = 1.3

      if signal != 0:
        sl_dist = prev["ATR"] * 2.0
        sl_pips = sl_dist / pip_size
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
          active_lots = lots
          accumulated_swap_gbp = 0.0
          risk_per_pip_gbp = lots * pip_val_per_lot
          active_regime = regime_label

          if signal == 1:
            position = 1
            entry_price = raw_open + spread_cost
            stop_loss = entry_price - sl_dist
            take_profit = entry_price + (sl_dist * rr_target)
          else:
            position = -1
            entry_price = raw_open
            stop_loss = entry_price + sl_dist
            take_profit = entry_price - (sl_dist * rr_target)

  trades_df = pd.DataFrame(records)
  eq_arr = np.array(equity_curve)
  wins = trades_df[trades_df["net_pnl"] > 0]["net_pnl"]
  losses = trades_df[trades_df["net_pnl"] < 0]["net_pnl"]

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_arr)
  max_dd = ((eq_arr - peak) / peak * 100).min()

  return {
      "trades_df": trades_df,
      "equity_curve": eq_arr,
      "equity_dates": equity_dates,
      "win_rate": win_rate,
      "pf": pf,
      "max_dd": max_dd,
      "total_swap": total_swap_paid_gbp,
      "final_capital": capital,
  }
def report_and_plot(res: dict):
  trades_df = res["trades_df"]
  print("\n--- Purified 2-Rule UK Strategy WITH Overnight Swaps (2021-2025) ---")
  print(f"Total Trades:       {len(trades_df)}")
  print(f"Win Rate:           {res['win_rate']:.2f}%")
  print(f"Net Profit Factor:  {res['pf']:.2f}")
  print(f"Max Drawdown:       {res['max_dd']:.2f}%")
  print(f"Total Swaps Paid:   -£{res['total_swap']:,.2f}")
  print(f"Final Capital:      £{res['final_capital']:,.2f}")

  print("\n--- Year-by-Year Net Performance (After Spread & Overnight Swaps) ---")
  for yr, grp in trades_df.groupby("year"):
    w = grp[grp["net_pnl"] > 0]["net_pnl"]
    l = grp[grp["net_pnl"] < 0]["net_pnl"]
    y_pf = (w.sum() / abs(l.sum())) if abs(l.sum()) > 0 else 0.0
    print(
        f"{yr} | Trades: {len(grp):<3} | Win%: {len(w)/len(grp)*100:<5.1f}% |"
        f" PF: {y_pf:<5.2f} | Swaps: £{grp['swap'].sum():+6.2f} | Net:"
        f" £{grp['net_pnl'].sum():+,.2f}"
    )

  plt.figure(figsize=(11, 5))
  plt.plot(
      res["equity_dates"],
      res["equity_curve"],
      color="#2ca02c",
      linewidth=1.8,
      label=f"Net Equity After Swaps (£{res['final_capital']:,.2f})",
  )
  plt.axhline(
      1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)"
  )
  plt.title(
      "Purified 4H GBP/USD Strategy incl. UK Overnight Rollover & Wed 3x Swaps"
      f" (PF: {res['pf']:.2f})"
  )
  plt.ylabel("Account Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  script_dir = os.path.dirname(os.path.abspath(__file__))
  data_dir = os.path.join(script_dir, "data")
  gbpusd_4h = load_4hr_gbpusd(data_dir)
  gbpusd_4h = add_indicators(gbpusd_4h)
  results = run_purified_uk_backtest(gbpusd_4h)
  report_and_plot(results)
