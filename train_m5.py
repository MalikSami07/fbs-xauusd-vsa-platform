import pandas as pd, numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

TF = "M5"
START, SPLIT, END = "2026-11-19", "2026-12-04", "2026-12-14 23:59"

lab = pd.read_csv("my_labels_all.csv", parse_dates=["time"])
lab = lab[lab.tf == TF]
df = pd.read_csv(f"xauusd_{TF}.csv", parse_dates=["time"])

df["spr"] = df.high - df.low
sp = df.spr.replace(0, np.nan)
df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
df["vol_ratio"] = df.tick_volume / df.tick_volume.rolling(20).mean()
df["vol_rank50"] = df.tick_volume.rolling(50).apply(lambda x: (x[-1] >= x).mean(), raw=True)
tr = pd.concat([df.spr, (df.high - df.close.shift()).abs(),
                (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
df["atr"] = tr.rolling(14).mean()
down = df.close < df.open
df["down"] = down.astype(int)
df["body"] = (df.close - df.open).abs() / sp
df["upper_wick"] = (df.high - df[["open", "close"]].max(axis=1)) / sp
df["lower_wick"] = (df[["open", "close"]].min(axis=1) - df.low) / sp
new_low = df.low <= df.low.shift(1).rolling(96).min()
new_high = df.high >= df.high.shift(1).rolling(96).max()
df["extreme"] = np.where(down, new_low, new_high).astype(int)
df["run"] = np.where(down, df.close.shift(24) - df.close,
                     df.close - df.close.shift(24)) / df.atr
df["hour"] = df.time.dt.hour
df["date"] = df.time.dt.date
d1 = df.groupby("date").agg(dh=("high", "max"), dl=("low", "min")).shift(1)
df["d_pdh"] = (df.date.map(d1.dh) - df.close).abs() / df.atr
df["d_pdl"] = (df.close - df.date.map(d1.dl)).abs() / df.atr

df["y"] = df.time.isin(lab.time).astype(int)
df["y_near"] = ((df.y + df.y.shift(1).fillna(0) + df.y.shift(-1).fillna(0)) > 0).astype(int)

FEATS = ["spr_ratio", "vol_ratio", "vol_rank50", "run", "extreme", "hour", "down",
         "body", "upper_wick", "lower_wick", "d_pdh", "d_pdl"]
d = df[(df.time >= START) & (df.time <= END)].dropna(subset=FEATS).copy()
train, test = d[d.time < SPLIT].copy(), d[d.time >= SPLIT].copy()

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                               class_weight="balanced_subsample", random_state=0, n_jobs=-1)
model.fit(train[FEATS], train.y)
test["p"] = model.predict_proba(test[FEATS])[:, 1]

print(f"train bars {len(train)} ({int(train.y.sum())} labels) | test bars {len(test)} ({int(test.y.sum())} labels)")
print("average precision:", round(average_precision_score(test.y, test.p), 3),
      "| random would get:", round(test.y.mean(), 3))

test["rank_day"] = test.groupby("date").p.rank(ascending=False, method="first")
tdays = test.date.nunique()
print(f"\nMODEL: flag the top K bars each day ({tdays} test days)")
print("K  flags  hit_exact  hit_within_1bar  random_would_hit")
for k in [1, 2, 3, 5]:
    top = test[test.rank_day <= k]
    print(f"{k}  {len(top):>4}  {int(top.y.sum()):>8}  {int(top.y_near.sum()):>14}  {len(top) * test.y.mean():>12.1f}")

rule = (test.spr_ratio >= 1.5) & (test.vol_rank50 >= 0.9) & (test.extreme == 1)
r = test[rule]
print(f"\nOLD HAND RULE: flags {len(r)} ({len(r)/tdays:.1f}/day), hit_exact {int(r.y.sum())}, hit_within_1bar {int(r.y_near.sum())}")

print("\nWhat the model uses most:")
print(pd.Series(model.feature_importances_, FEATS).sort_values(ascending=False).round(3).to_string())