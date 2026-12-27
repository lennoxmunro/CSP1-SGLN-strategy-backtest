import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def load_pair_4h(data_folder: str, pair_name: str) -> pd.DataFrame | None:
  csv_files = sorted(glob.glob(os.path.join(data_folder, "*.csv")))
  if not csv_files:
    print(f"[{pair_name}] No CSVs found in '{data_folder}' — skipping pair.")
    return None

  print(f"[{pair_name}] Loading {len(csv_files)} CSV file(s)...")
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
  ohlc_4h = (
      full_df.resample("4h")
      .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
      .dropna()
  )
  return add_indicators(ohlc_4h)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
  data = df.copy()
  high_low = data["High"] - data["Low"]
  high_close = (data["High"] - data["Close"].shift(1)).abs()
  low_close = (data["Low"] - data["Close"].shift(1)).abs()
  tr = pd.concat(list((high_low, high_close, low_close)), axis=1).max(axis=1)
  data["ATR"] = tr.rolling(14).mean()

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

  data["EMA200"] = data["Close"].ewm(span=200, adjust=False).mean()
  data["Mom20"] = data["Close"] - data["Close"].shift(20)

  delta = data["Close"].diff()
  gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
  loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
  data["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
  return data

def count_rollover_days(prev_ts: pd.Timestamp, curr_ts: pd.Timestamp) -> int:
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
def run_portfolio_backtest(
    pairs_dict: dict,
    adx_threshold: float = 25.0,
    spread_pips: float = 1.2,
    swap_per_microlot_gbp: float = 0.03,
    initial_capital: float = 1000.0,
    risk_pct: float = 0.02,
    max_open_trades: int = 2,
    max_leverage: float = 30.0,
):
  # Build unified master timeline across all loaded pairs
  all_times = sorted(
      set().union(*(df.index[201:] for df in pairs_dict.values()))
  )
  gbpusd_df = pairs_dict.get("GBPUSD")

  capital = initial_capital
  equity_curve = list((capital,))
  equity_dates = list((all_times[0],))

  # Track open positions by pair name: {pair: dict_of_trade_details}
  open_positions = {}
  total_swap_paid = 0.0
  records = []
  prev_ts = all_times[0]

  for ts in all_times:
    # Live GBP/USD rate for accurate GBP pip conversion
    gbp_rate = 1.27
    if gbpusd_df is not None and ts in gbpusd_df.index:
      gbp_rate = gbpusd_df.loc[ts, "Open"]

    # 1. Process Rollover Swaps & Exits for all active positions
    for pair in list(open_positions.keys()):
      df = pairs_dict[pair]
      if ts not in df.index:
        continue

      pos = open_positions[pair]
      row = df.loc[ts]
      pip_size = 0.01 if "JPY" in pair else 0.0001
      spread_cost = spread_pips * pip_size

      nights = count_rollover_days(prev_ts, ts)
      if nights > 0:
        swap_fee = nights * swap_per_microlot_gbp * (pos["lots"] / 0.01)
        pos["swap"] += swap_fee
        total_swap_paid += swap_fee

      closed = False
      gross_pnl = 0.0

      if pos["side"] == 1:
        if row["Low"] <= pos["sl"]:
          gross_pnl = ((pos["sl"] - pos["entry"]) / pip_size) * pos["pip_val_gbp"]
          closed = True
        elif row["High"] >= pos["tp"]:
          gross_pnl = ((pos["tp"] - pos["entry"]) / pip_size) * pos["pip_val_gbp"]
          closed = True
      else:
        if row["High"] + spread_cost >= pos["sl"]:
          gross_pnl = ((pos["entry"] - pos["sl"]) / pip_size) * pos["pip_val_gbp"]
          closed = True
        elif row["Low"] + spread_cost <= pos["tp"]:
          gross_pnl = ((pos["entry"] - pos["tp"]) / pip_size) * pos["pip_val_gbp"]
          closed = True

      if closed:
        net_pnl = gross_pnl - pos["swap"]
        capital += net_pnl
        records.append({
            "time": ts,
            "pair": pair,
            "regime": pos["regime"],
            "swap": -pos["swap"],
            "net_pnl": net_pnl,
            "year": ts.year,
        })
        equity_curve.append(capital)
        equity_dates.append(ts)
        del open_positions[pair]

    # 2. Check New Signals across pairs (up to max_open_trades concurrently)
    for pair, df in pairs_dict.items():
      if len(open_positions) >= max_open_trades:
        break
      if pair in open_positions or ts not in df.index:
        continue

      idx_loc = df.index.get_loc(ts)
      if idx_loc < 201:
        continue

      row = df.iloc[idx_loc]
      prev = df.iloc[idx_loc - 1]
      prev2 = df.iloc[idx_loc - 2]

      if pd.isna(prev["ATR"]) or pd.isna(prev["ADX"]):
        continue

      signal = 0
      regime = ""
      rr = 1.5

      if prev["ADX"] > adx_threshold:
        if (
            prev["Close"] < prev["EMA200"]
            and prev["Mom20"] < 0
            and prev2["Mom20"] >= 0
        ):
          signal = -1
          regime = "Trend Sell"
          rr = 1.8
      else:
        if prev["RSI"] < 30:
          signal = 1
          regime = "Range Fade Buy"
          rr = 1.3

      if signal != 0:
        pip_size = 0.01 if "JPY" in pair else 0.0001
        spread_cost = spread_pips * pip_size
        sl_dist = prev["ATR"] * 2.0
        sl_pips = sl_dist / pip_size
        raw_open = row["Open"]

        # Pip value in GBP for 1 standard lot (100,000 base units)
        if "JPY" in pair:
          # 1 pip = 1000 JPY -> convert JPY to USD, then USD to GBP
          pip_val_per_lot_gbp = (1000.0 / raw_open) / gbp_rate
        else:
          # USD-quoted (GBPUSD, EURUSD): 1 pip = $10 USD -> convert to GBP
          pip_val_per_lot_gbp = 10.0 / gbp_rate

        lots = (
            np.floor(((capital * risk_pct) / (sl_pips * pip_val_per_lot_gbp)) * 100)
            / 100.0
        )

        # Enforce UK FCA 30:1 total portfolio margin limit
        used_notional_gbp = sum(
            p["notional_gbp"] for p in open_positions.values()
        )
        avail_notional_gbp = max(0.0, (capital * max_leverage) - used_notional_gbp)
        notional_per_lot_gbp = (
            100000.0 if pair.startswith("GBP") else (100000.0 / gbp_rate)
        )
        max_lots = np.floor((avail_notional_gbp / notional_per_lot_gbp) * 100) / 100.0
        lots = min(lots, max_lots)

        if lots >= 0.01:
          entry = (raw_open + spread_cost) if signal == 1 else raw_open
          open_positions[pair] = {
              "side": signal,
              "regime": regime,
              "lots": lots,
              "notional_gbp": lots * notional_per_lot_gbp,
              "pip_val_gbp": lots * pip_val_per_lot_gbp,
              "entry": entry,
              "sl": (entry - sl_dist) if signal == 1 else (entry + sl_dist),
              "tp": (
                  (entry + sl_dist * rr)
                  if signal == 1
                  else (entry - sl_dist * rr)
              ),
              "swap": 0.0,
          }

    prev_ts = ts

  trades_df = pd.DataFrame(records)
  eq_arr = np.array(equity_curve)
  wins = trades_df[trades_df["net_pnl"] > 0]["net_pnl"] if len(trades_df) else pd.Series(dtype=float)
  losses = trades_df[trades_df["net_pnl"] < 0]["net_pnl"] if len(trades_df) else pd.Series(dtype=float)

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_arr)
  max_dd = ((eq_arr - peak) / peak * 100).min()

  return {
      "trades_df": trades_df,
      "eq": eq_arr,
      "dates": equity_dates,
      "win_rate": win_rate,
      "pf": pf,
      "max_dd": max_dd,
      "total_swap": total_swap_paid,
      "final": capital,
  }
def report_portfolio(res: dict, loaded_pairs: list):
  df = res["trades_df"]
  print("\n========================================================")
  print(f" MULTI-PAIR UK PORTFOLIO ({', '.join(loaded_pairs)})")
  print("========================================================")
  print(f"Total Trades:       {len(df)}")
  print(f"Win Rate:           {res['win_rate']:.2f}%")
  print(f"Net Profit Factor:  {res['pf']:.2f}")
  print(f"Max Drawdown:       {res['max_dd']:.2f}%")
  print(f"Total Swaps Paid:   -£{res['total_swap']:,.2f}")
  print(f"Final Capital:      £{res['final']:,.2f}")

  if df.empty:
    return

  print("\n--- Breakdown by Currency Pair ---")
  for pair, grp in df.groupby("pair"):
    w = grp[grp["net_pnl"] > 0]["net_pnl"]
    l = grp[grp["net_pnl"] < 0]["net_pnl"]
    p_pf = (w.sum() / abs(l.sum())) if abs(l.sum()) > 0 else 0.0
    print(
        f"{pair:<8} | Trades: {len(grp):<3} | Win%: {len(w)/len(grp)*100:<5.1f}% |"
        f" PF: {p_pf:<5.2f} | Net: £{grp['net_pnl'].sum():+,.2f}"
    )

  print("\n--- Year-by-Year Portfolio Performance (2021-2025) ---")
  for yr, grp in df.groupby("year"):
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
      res["dates"],
      res["eq"],
      color="#1f77b4",
      linewidth=1.8,
      label=f"Portfolio Equity (£{res['final']:,.2f})",
  )
  plt.axhline(
      1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)"
  )
  plt.title(
      f"Multi-Pair 4H UK Portfolio ({', '.join(loaded_pairs)}) | PF:"
      f" {res['pf']:.2f}"
  )
  plt.ylabel("Shared Account Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  base_dir = os.path.dirname(os.path.abspath(__file__))

  # Automatically creates folders for EURUSD and USDJPY if they don't exist yet
  folders = {
      "GBPUSD": os.path.join(base_dir, "data"),
      "EURUSD": os.path.join(base_dir, "data_eurusd"),
      "USDJPY": os.path.join(base_dir, "data_usdjpy"),
  }
  for path in folders.values():
    os.makedirs(path, exist_ok=True)

  loaded = {}
  for pair, folder in folders.items():
    df_pair = load_pair_4h(folder, pair)
    if df_pair is not None:
      loaded[pair] = df_pair

  if loaded:
    res = run_portfolio_backtest(loaded)
    report_portfolio(res, list(loaded.keys()))
