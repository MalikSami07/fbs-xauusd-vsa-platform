import pandas as pd, json, os

os.makedirs("site", exist_ok=True)
for tf in ["M5", "M15", "M30", "H1", "D1"]:
    df = pd.read_csv(f"xauusd_{tf}.csv", parse_dates=["time"]).tail(5000)
    out = [{
        "time": int(r.time.timestamp()),   # broker time, same as MT5
        "open": r.open, "high": r.high, "low": r.low, "close": r.close,
        "volume": int(r.tick_volume),
    } for r in df.itertuples()]
    json.dump(out, open(f"site/data_{tf}.json", "w"))
    print(tf, "exported:", len(out))