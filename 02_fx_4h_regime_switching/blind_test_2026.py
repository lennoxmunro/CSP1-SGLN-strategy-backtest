import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

def fetch_2026_gbpusd_4h() -> pd.DataFrame:
  print("Downloading 2025-2026 hourly GBP/USD data from yfinance for 2026 blind test...")
  # Fetch from Oct 2025 so 200 EMA is fully warmed up by Jan 1, 2026
  raw = yf.download("GBPUSD=X", start="2025-10-01", end="2026-12-28", interval="1h", progress=False)
  if isinstance(raw.columns, pd.MultiIndex):
    raw.columns = raw.columns.get_level_values(0)

  if raw.index.tz is None:
    raw.index = raw.index.tz_localize("UTC").tz_convert("Europe/London")
  else:
    raw.index = raw.index.tz_convert("Europe/London")

  ohlc_4h = (
      raw.resample("4h")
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
def run_2026_blind_test(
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

  # Find exact index where 2026 begins (so warm-up bars from 2025 aren't traded)
  start_2026_idx = data.index.get_indexer([pd.Timestamp("2026-01-01", tz="Europe/London")], method="bfill")[0]
  start_idx = max(201, start_2026_idx)

  capital = initial_capital
  equity_curve = list((capital,))
  equity_dates = list((data.index[start_idx],))

  position = 0
  active_regime = ""
  active_lots = 0.0
  accumulated_swap = 0.0
  total_swap_paid = 0.0

  entry_price = 0.0
  stop_loss = 0.0
  take_profit = 0.0
  risk_per_pip_gbp = 0.0
  records = []

  for i in range(start_idx, len(data)):
    row = data.iloc[i]
    prev = data.iloc[i - 1]
    prev_ts = data.index[i - 1]
    ts = data.index[i]

    if position != 0:
      nights = count_rollover_days(prev_ts, ts)
      if nights > 0:
        swap_fee = nights * swap_per_microlot_gbp * (active_lots / 0.01)
        accumulated_swap += swap_fee
        total_swap_paid += swap_fee

    if position == 1:
      if row["Low"] <= stop_loss:
        gross = ((stop_loss - entry_price) / pip_size) * risk_per_pip_gbp
        net = gross - accumulated_swap
        capital += net
        records.append({"time": ts, "regime": active_regime, "swap": -accumulated_swap, "net_pnl": net})
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif row["High"] >= take_profit:
        gross = ((take_profit - entry_price) / pip_size) * risk_per_pip_gbp
        net = gross - accumulated_swap
        capital += net
        records.append({"time": ts, "regime": active_regime, "swap": -accumulated_swap, "net_pnl": net})
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    elif position == -1:
      if row["High"] + spread_cost >= stop_loss:
        gross = ((entry_price - stop_loss) / pip_size) * risk_per_pip_gbp
        net = gross - accumulated_swap
        capital += net
        records.append({"time": ts, "regime": active_regime, "swap": -accumulated_swap, "net_pnl": net})
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0
      elif row["Low"] + spread_cost <= take_profit:
        gross = ((entry_price - take_profit) / pip_size) * risk_per_pip_gbp
        net = gross - accumulated_swap
        capital += net
        records.append({"time": ts, "regime": active_regime, "swap": -accumulated_swap, "net_pnl": net})
        equity_curve.append(capital)
        equity_dates.append(ts)
        position = 0

    if position == 0 and pd.notna(prev["ATR"]) and pd.notna(prev["ADX"]):
      prev2 = data.iloc[i - 2]
      signal = 0
      regime_label = ""
      rr_target = 1.5

      if prev["ADX"] > adx_threshold:
        if prev["Close"] < prev["EMA200"] and prev["Mom20"] < 0 and prev2["Mom20"] >= 0:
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

        lots = np.floor(((capital * risk_pct) / (sl_pips * pip_val_per_lot)) * 100) / 100.0
        max_lots = np.floor(((capital * max_leverage) / 100000.0) * 100) / 100.0
        lots = min(lots, max_lots)

        if lots >= 0.01:
          active_lots = lots
          accumulated_swap = 0.0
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
  wins = trades_df[trades_df["net_pnl"] > 0]["net_pnl"] if len(trades_df) else pd.Series(dtype=float)
  losses = trades_df[trades_df["net_pnl"] < 0]["net_pnl"] if len(trades_df) else pd.Series(dtype=float)

  pf = (wins.sum() / abs(losses.sum())) if abs(losses.sum()) > 0 else 0.0
  win_rate = (len(wins) / len(trades_df) * 100) if len(trades_df) > 0 else 0.0
  peak = np.maximum.accumulate(eq_arr)
  max_dd = ((eq_arr - peak) / peak * 100).min()

  print("\n========================================================")
  print(" 2026 BLIND OUT-OF-SAMPLE TEST (GBP/USD 4H | UK £1,000)")
  print("========================================================")
  print(f"Total Trades (2026): {len(trades_df)}")
  print(f"Win Rate:            {win_rate:.2f}%")
  print(f"Net Profit Factor:   {pf:.2f}")
  print(f"Max Drawdown:        {max_dd:.2f}%")
  print(f"Total Swaps Paid:    -£{total_swap_paid:,.2f}")
  print(f"Final Capital:       £{capital:,.2f}")

  if not trades_df.empty:
    print("\n--- 2026 Breakdown by Decision Rule ---")
    for reg, grp in trades_df.groupby("regime"):
      w = grp[grp["net_pnl"] > 0]["net_pnl"]
      l = grp[grp["net_pnl"] < 0]["net_pnl"]
      r_pf = (w.sum() / abs(l.sum())) if abs(l.sum()) > 0 else 0.0
      print(f"{reg:<16} | Trades: {len(grp):<3} | Win%: {len(w)/len(grp)*100:<5.1f}% | PF: {r_pf:<5.2f} | Net: £{grp['net_pnl'].sum():+,.2f}")

  plt.figure(figsize=(10, 5))
  plt.plot(equity_dates, eq_arr, color="#2ca02c", linewidth=2, label=f"2026 Blind Equity (£{capital:,.2f})")
  plt.axhline(1000, color="gray", linestyle="--", linewidth=1, label="Start (£1,000)")
  plt.title(f"2026 Blind Out-of-Sample Test: GBP/USD 4H Purified Strategy | PF: {pf:.2f}")
  plt.ylabel("Account Equity (£ GBP)")
  plt.grid(True, alpha=0.3)
  plt.legend()
  plt.tight_layout()
  plt.show()

if __name__ == "__main__":
  gbpusd_2026 = fetch_2026_gbpusd_4h()
  run_2026_blind_test(gbpusd_2026)
