import pandas as pd, numpy as np

EXAMPLES = [  # broker time, M15
 "2026-11-25 17:15", "2026-11-17 17:30",
 "2026-11-16 03:00", "2026-11-16 07:45", "2026-11-16 16:30", "2026-11-16 20:00",
 "2026-11-06 15:30", "2026-11-03 15:30", "2026-10-29 22:00", "2026-10-26 15:45",
 "2026-10-23 08:30", "2026-10-23 17:15", "2026-10-26 03:00",
 "2026-10-21 22:00", "2026-10-21 22:15", "2026-10-21 04:00",
 "2026-10-16 16:15", "2026-10-14 15:30",
]

df = pd.read_csv("xauusd_M15.csv", parse_dates=["time"])
df["spr"] = df.high - df.low
df["vol_ratio"] = df.tick_volume / df.tick_volume.rolling(20).mean()
df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
df["vol_rank50"] = df.tick_volume.rolling(50).apply(lambda x: (x[-1] >= x).mean(), raw=True)  # 1.0 = highest of last 50 bars
df["pos"] = (df.close - df.low) / df.spr.replace(0, np.nan)    # where the bar closes (0 = low, 1 = high)
df["dir"] = np.where(df.close > df.open, "UP", "DOWN")
df["fwd_up"] = df.high.rolling(8).max().shift(-8) - df.close   # best move up in next 2 hours
df["fwd_dn"] = df.close - df.low.rolling(8).min().shift(-8)    # best move down in next 2 hours

cols = ["vol_ratio", "spr_ratio", "vol_rank50", "pos", "fwd_up", "fwd_dn"]
ex = df[df.time.isin(pd.to_datetime(EXAMPLES))]

print(ex[["time", "dir"] + cols].round(2).to_string(index=False))
print("\nFound", len(ex), "of", len(EXAMPLES), "examples in the data")
print("\nMEDIAN: your climax bars vs all bars")
print(pd.DataFrame({"your_climax": ex[cols].median(), "all_bars": df[cols].median()}).round(2))
rule = (ex.vol_ratio >= 2) & (ex.spr_ratio >= 1.5)
print("\nMy old rule catches", int(rule.sum()), "of", len(ex), "of your examples")