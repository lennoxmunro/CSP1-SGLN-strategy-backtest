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

def add_regime_indicators(df: pd.DataFrame) -> pd.DataFrame:
  data = df.copy()

  # 1. ATR (14)
  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)
  data["ATR"] = tr.rolling(14).mean()

  # 2. ADX (14) - Measures Trend Strength (Trending > 25, Ranging <= 25)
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

  # 3. 200 EMA, Momentum (20), and RSI (14)
  data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()
  data["Mom20"] = data["Close"] - data["Close"].shift(20)

  delta = data["Close"].diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  data["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

  return data
def run_regime_backtest(
    df: pd.DataFrame,
    adx_threshold: float = 25.0,
    spread_pips: float = 1.2,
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
  entry_price = 0.0
  stop_loss = 0.0
  take_profit = 0.0
  risk_per_pip_gbp = 0.0
  records = []

  for i in range(201, len(data)):
    row = data.iloc[i]
    prev = data.iloc[i - 1]
    ts = data.index[i]

    if position == 1:
      if row["Low"] <= stop_loss:
        pnl = ((stop_loss - entry_price) / pip_size) * risk_per_pip_gbp
        capital += pnl
        records.append({
            "time": ts,
            "side": "BUY",
            "regime": active_regime,
            "pnl": pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif row["High"] >= take_profit:
        pnl = ((take_profit - entry_price) / pip_size) * risk_per_pip_gbp
        capital += pnl
        records.append({
            "time": ts,
            "side": "BUY",
            "regime": active_regime,
            "pnl": pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    elif position == -1:
      if row["High"] + spread_cost >= stop_loss:
        pnl = ((entry_price - stop_loss) / pip_size) * risk_per_pip_gbp
        capital += pnl
        records.append({
            "time": ts,
            "side": "SELL",
            "regime": active_regime,
            "pnl": pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif row["Low"] + spread_cost <= take_profit:
        pnl = ((entry_price - take_profit) / pip_size) * risk_per_pip_gbp
        capital += pnl
        records.append({
            "time": ts,
            "side": "SELL",
            "regime": active_regime,
            "pnl": pnl,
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
            False and prev["Close"] > prev["EMA200"]
            and prev["Mom20"] > 0
            and prev2["Mom20"] <= 0
        ):
          signal = 1
          regime_label = "Trend Buy"
          rr_target = 1.8
        elif (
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
        elif False and prev["RSI"] > 70:
          signal = -1
          regime_label = "Range Fade Sell"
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
  wins = trades_df[trades_df["pnl"] > 0]["pnl"]
  losses = trades_df[trades_df["pnl"] < 0]["pnl"]

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_arr)
  max_dd = ((eq_arr - peak) / peak * 100).min()

  print("\n--- 3-Regime Adaptive Strategy (2021-2025 | UK £1,000) ---")
  print(f"Total Trades:   {len(trades_df)}")
  print(f"Win Rate:       {win_rate:.2f}%")
  print(f"Profit Factor:  {pf:.2f}")
  print(f"Max Drawdown:   {max_dd:.2f}%")
  print(f"Final Capital:  £{capital:,.2f}")

  print("\n--- Performance by Decision Type ---")
  for reg, grp in trades_df.groupby("regime"):
    w = grp[grp["pnl"] > 0]["pnl"]
    l = grp[grp["pnl"] < 0]["pnl"]
    r_pf = (w.sum() / abs(l.sum())) if abs(l.sum()) > 0 else 0.0
    print(
        f"{reg:<18} | Trades: {len(grp):<4} | Win%: {len(w)/len(grp)*100:<5.1f}% |"
        f" PF: {r_pf:<5.2f} | Net: £{grp['pnl'].sum():+,.2f}"
    )

  plt.figure(figsize=(11, 5))
  plt.plot(
      equity_dates,
      eq_arr,
      color="#9467bd",
      linewidth=1.8,
      label="Regime-Switching Equity (£)",
  )
  plt.axhline(
      1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)"
  )
  plt.title(
      f"4H GBP/USD Adaptive Regime-Switching Strategy (2021-2025) | PF: {pf:.2f}"
  )
  plt.ylabel("Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  script_dir = os.path.dirname(os.path.abspath(__file__))
  data_dir = os.path.join(script_dir, "data")
  gbpusd_4h = load_4hr_gbpusd(data_dir)
  gbpusd_4h = add_regime_indicators(gbpusd_4h)
  run_regime_backtest(gbpusd_4h)
