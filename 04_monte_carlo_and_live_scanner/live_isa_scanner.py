import numpy as np
import pandas as pd
import yfinance as yf

def check_live_signals():
  assets = {
      "S&P 500 (UK ISA ETF: VUSA.L)": "^GSPC",
      "Gold    (UK ISA ETC: SGLN.L)": "GC=F",
  }

  print("\n=====================================================================")
  print(" LIVE DAILY BREAKOUT SCANNER (200 SMA + 50-Day High + 3.0x ATR Trail)")
  print("=====================================================================")

  for label, ticker in assets.items():
    df = yf.download(ticker, period="1y", interval="1d", progress=False)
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

    latest = df.iloc[-1]
    last_date = df.index[-1].strftime("%Y-%m-%d")
    close_p = latest["Close"]
    sma200 = latest["SMA200"]
    high50 = latest["High50"]
    atr = latest["ATR"]

    above_200 = close_p > sma200
    breakout_now = above_200 and (close_p > high50)
    initial_stop = close_p - (atr * 2.5)
    trail_stop = close_p - (atr * 3.0)

    status = "BUY SIGNAL ACTIVE (Enter on Next Open)" if breakout_now else (
        "WATCHING (Above 200 SMA — Waiting for 50d Breakout)" if above_200 else "FLAT / CASH (Below 200 SMA Bear Filter)"
    )

    print(f"\n{label}  [Last Bar: {last_date}]")
    print(f"  Current Close:      {close_p:,.2f}")
    print(f"  200-Day SMA:        {sma200:,.2f} ({'BULLISH' if above_200 else 'BEARISH'})")
    print(f"  50-Day Breakout:    {high50:,.2f} (Distance: {((high50 - close_p)/close_p)*100:+.2f}%)")
    print(f"  14-Day ATR:         {atr:,.2f}")
    print(f"  Initial Stop (2.5x):{initial_stop:,.2f} | Trailing Stop (3.0x): {trail_stop:,.2f}")
    print(f"  >>> STATUS:         {status}")

if __name__ == "__main__":
  check_live_signals()
