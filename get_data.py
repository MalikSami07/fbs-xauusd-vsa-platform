import MetaTrader5 as mt5
import pandas as pd

mt5.initialize()
symbol = "XAUUSD"
mt5.symbol_select(symbol, True)

frames = {
    "M5":  mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1":  mt5.TIMEFRAME_H1,
    "D1":  mt5.TIMEFRAME_D1,
}

for name, tf in frames.items():
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, 50000)
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.iloc[:-1]                      # remove the forming candle
    df.to_csv(f"xauusd_{name}.csv", index=False)
    print(name, "saved:", len(df), "rows")

mt5.shutdown()