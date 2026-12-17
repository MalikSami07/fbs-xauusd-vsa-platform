import pandas as pd, numpy as np

LB  = {"M5": 96, "M15": 32, "M30": 16, "H1": 8}   # 8 hours of bars
RUN = {"M5": 24, "M15": 8,  "M30": 4,  "H1": 2}   # 2 hours of bars

lab = pd.read_csv("my_labels_all.csv", parse_dates=["time"])

for tf, g in lab.groupby("tf"):
    df = pd.read_csv(f"xauusd_{tf}.csv", parse_dates=["time"])
    df["spr"] = df.high - df.low
    df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
    df["vol_ratio"] = df.tick_volume / df.tick_volume.rolling(20).mean()
    df["vol_rank50"] = df.tick_volume.rolling(50).apply(lambda x: (x[-1] >= x).mean(), raw=True)
    tr = pd.concat([df.spr, (df.high - df.close.shift()).abs(),
                    (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    down = df.close < df.open
    new_low  = df.low  <= df.low.shift(1).rolling(LB[tf]).min()
    new_high = df.high >= df.high.shift(1).rolling(LB[tf]).max()
    df["extreme"] = np.where(down, new_low, new_high)
    rn = RUN[tf]
    df["run"] = np.where(down, df.close.shift(rn) - df.close,
                         df.close - df.close.shift(rn)) / df.atr

    isex = df.time.isin(g.time)
    days = df.time.dt.date.nunique()
    print(f"\n===== {tf}: {int(isex.sum())} of {len(g)} labels found, {days} days of data =====")

    cols = ["spr_ratio", "vol_ratio", "vol_rank50", "run"]
    print(pd.DataFrame({"your_labels": df.loc[isex, cols].median(),
                        "all_bars": df[cols].median()}).round(2))
    print("new extreme: labels", round(df.extreme[isex].mean() * 100), "% | all bars",
          round(df.extreme.mean() * 100), "%")
    hrs = df.time[isex].dt.hour.value_counts().sort_index()
    print("label hours (broker time):", dict(hrs))

    print("\nspr_min rank_min extreme  caught  flagged/day")
    for s in [1.5, 2.0, 2.5]:
        for r in [0.90, 0.95, 0.98]:
            for ex in [False, True]:
                rule = (df.spr_ratio >= s) & (df.vol_rank50 >= r)
                if ex:
                    rule &= df.extreme
                print(f"{s:<7} {r:<8} {str(ex):<8} {int((rule & isex).sum()):>3}/{int(isex.sum()):<3} {rule.sum()/days:>8.1f}")