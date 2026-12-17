import pandas as pd, numpy as np, json
from sklearn.ensemble import RandomForestClassifier

TF = "M5"
START, SPLIT = "2026-11-19", "2026-12-04"
SHOW_FROM = SPLIT          # change to START to also see the training days
TOP_K = 3                  # flags per day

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

FEATS = ["spr_ratio", "vol_ratio", "vol_rank50", "run", "extreme", "hour", "down",
         "body", "upper_wick", "lower_wick", "d_pdh", "d_pdl"]
ok = df.dropna(subset=FEATS)
train = ok[(ok.time >= START) & (ok.time < SPLIT)]

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                               class_weight="balanced_subsample", random_state=0, n_jobs=-1)
model.fit(train[FEATS], train.y)

show = ok[ok.time >= SHOW_FROM].copy()
show["p"] = model.predict_proba(show[FEATS])[:, 1]
show["rk"] = show.groupby("date").p.rank(ascending=False, method="first")
top = show[show.rk <= TOP_K]

markers = [{"time": int(r.time.timestamp()), "position": "aboveBar", "color": "#ffd600",
            "shape": "arrowDown", "text": f"AI {r.p*100:.0f}%"} for r in top.itertuples()]
json.dump(markers, open(f"site/model_{TF}.json", "w"))
print("model flags saved:", len(markers), "| your labels in that period:",
      int(lab.time.ge(SHOW_FROM).sum()))