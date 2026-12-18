import json
import os
import MetaTrader5 as mt5
from server import SYMBOL, TFS, MODELS, init_app, build_signal_markers

init_app()
os.makedirs("site", exist_ok=True)

for tf, mt5_tf in TFS.items():
    rates = mt5.copy_rates_from_pos(SYMBOL, mt5_tf, 1, 3000)
    if rates is None:
        print(f"{tf}: failed to fetch candles ({mt5.last_error()})")
        continue
    candles = [{
        "time": int(r["time"]),
        "open": float(r["open"]),
        "high": float(r["high"]),
        "low": float(r["low"]),
        "close": float(r["close"]),
        "volume": int(r["tick_volume"]),
    } for r in rates]
    with open(f"site/data_{tf}.json", "w") as f:
        json.dump(candles, f)

    if tf in MODELS:
        sig = build_signal_markers(tf, 3000)
        with open(f"site/model_{tf}.json", "w") as f:
            json.dump(sig["markers"], f)
        print(f"{tf}: exported {len(candles)} candles + {len(sig['markers'])} AI markers")
    else:
        print(f"{tf}: exported {len(candles)} candles (no labels yet)")
