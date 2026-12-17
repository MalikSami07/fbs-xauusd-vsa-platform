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
days = df.time.dt.date.nunique()
ex_times = pd.to_datetime(EXAMPLES)

print("spr_min  rank_min  caught   flagged_total  per_day")
for spr_min in [1.5, 1.8, 2.0]:
    for rank_min in [0.80, 0.90, 0.95]:
        rule = (df.spr_ratio >= spr_min) & (df.vol_rank50 >= rank_min)
        caught = int((rule & df.time.isin(ex_times)).sum())
        print(f"{spr_min:<8} {rank_min:<9} {caught:>2}/18   {int(rule.sum()):>10}      {rule.sum()/days:.1f}")