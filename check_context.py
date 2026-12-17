import pandas as pd, numpy as np

EXAMPLES = [
 "2026-11-25 17:15", "2026-11-17 17:30",
 "2026-11-16 03:00", "2026-11-16 07:45", "2026-11-16 16:30", "2026-11-16 20:00",
 "2026-11-06 15:30", "2026-11-03 15:30", "2026-10-29 22:00", "2026-10-26 15:45",
 "2026-10-23 08:30", "2026-10-23 17:15", "2026-10-26 03:00",
 "2026-10-21 22:00", "2026-10-21 22:15", "2026-10-21 04:00",
 "2026-10-16 16:15", "2026-10-14 15:30",
]

df = pd.read_csv("xauusd_M15.csv", parse_dates=["time"])
df["spr"] = df.high - df.low
df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
df["vol_rank50"] = df.tick_volume.rolling(50).apply(lambda x: (x[-1] >= x).mean(), raw=True)
tr = pd.concat([df.spr, (df.high - df.close.shift()).abs(), (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
df["atr"] = tr.rolling(14).mean()
down = df.close < df.open

# context 1: bar makes a new extreme of the last 8 hours (32 bars)
new_low  = df.low  <= df.low.shift(1).rolling(32).min()
new_high = df.high >= df.high.shift(1).rolling(32).max()
df["extreme"] = np.where(down, new_low, new_high)

# context 2: how far price travelled in the bar's direction in the last 2 hours, in ATR units
df["run8"] = np.where(down, df.close.shift(8) - df.close, df.close - df.close.shift(8)) / df.atr

cand = (df.spr_ratio >= 1.5) & (df.vol_rank50 >= 0.9)
isex = df.time.isin(pd.to_datetime(EXAMPLES))
days = df.time.dt.date.nunique()

print("Candidates:", int(cand.sum()), "| your examples among them:", int((cand & isex).sum()))
print("\nextreme=True   your examples:", int((df.extreme & isex).sum()), "/ 18",
      "| other candidates:", round((df.extreme & cand & ~isex).sum() / (cand & ~isex).sum() * 100), "%")
print("run8 median    your examples:", round(df.run8[isex].median(), 2),
      "| other candidates:", round(df.run8[cand & ~isex].median(), 2))

print("\nrule: candidate + extreme + run8 >= X")
for x in [0, 1, 2, 3]:
    r = cand & df.extreme & (df.run8 >= x)
    print(f"run8>={x}: caught {int((r & isex).sum())}/18 | flagged {int(r.sum())} | per day {r.sum()/days:.1f}")