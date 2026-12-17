import pandas as pd, numpy as np, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

TF = "M5"
START, SPLIT, END = "2026-11-19", "2026-12-04", "2026-12-14 23:59"
TOP_K = 3

lab = pd.read_csv("my_labels_all.csv", parse_dates=["time"])
lab = lab[lab.tf == TF]
df = pd.read_csv(f"xauusd_{TF}.csv", parse_dates=["time"])
df["date"] = df.time.dt.date

df["spr"] = df.high - df.low
sp = df.spr.replace(0, np.nan)
df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
df["vol_ratio"] = df.tick_volume / df.tick_volume.rolling(20).mean()
df["vol_rank50"] = df.tick_volume.rolling(50).apply(lambda x: (x[-1] >= x).mean(), raw=True)
df["vol_jump"] = df.tick_volume / df.tick_volume.shift(1).rolling(5).mean()
tr = pd.concat([df.spr, (df.high - df.close.shift()).abs(),
                (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
df["atr"] = tr.rolling(14).mean()

# BACKGROUND: what price did BEFORE this bar (last 24 bars = 2 hours)
bg = (df.close.shift(1) - df.close.shift(25)) / df.atr
df["bg_strength"] = bg.abs()
up = bg >= 0
df["is_up"] = up.astype(int)
up_share = (df.close.diff() > 0).rolling(12).mean().shift(1)
df["steady"] = np.where(up, up_share, 1 - up_share)
hh = df.high >= df.high.shift(1).rolling(48).max()
ll = df.low <= df.low.shift(1).rolling(48).min()
df["new_ext"] = np.where(up, hh, ll).astype(int)

# WEAKNESS on the trend side
upper = (df.high - df[["open", "close"]].max(axis=1)) / sp
lower = (df[["open", "close"]].min(axis=1) - df.low) / sp
df["wick_trend"] = np.where(up, upper, lower)
df["weak_close"] = np.where(up, (df.high - df.close) / sp, (df.close - df.low) / sp)
df["bar_in_trend"] = np.sign(df.close - df.open) * np.where(up, 1, -1)
df["body"] = (df.close - df.open).abs() / sp

df["y"] = df.time.isin(lab.time).astype(int)
df["y_near"] = ((df.y + df.y.shift(1).fillna(0) + df.y.shift(-1).fillna(0)) > 0).astype(int)

FEATS = ["bg_strength", "steady", "new_ext", "wick_trend", "weak_close", "bar_in_trend",
         "spr_ratio", "vol_ratio", "vol_rank50", "vol_jump", "body"]
ok = df.dropna(subset=FEATS)
d = ok[(ok.time >= START) & (ok.time <= END)]
train, test = d[d.time < SPLIT], d[d.time >= SPLIT].copy()

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                               class_weight="balanced_subsample", random_state=0, n_jobs=-1)
model.fit(train[FEATS], train.y)
test["p"] = model.predict_proba(test[FEATS])[:, 1]
test["rk"] = test.groupby("date").p.rank(ascending=False, method="first")

print(f"train {len(train)} bars ({int(train.y.sum())} labels) | test {len(test)} bars ({int(test.y.sum())} labels)")
print("average precision:", round(average_precision_score(test.y, test.p), 3),
      "| random:", round(test.y.mean(), 3), "| old model was 0.172")
print("\nK  flags  hit_exact  hit_within_1bar   (old model K=3: 21 flags, 5 hits)")
for k in [1, 2, 3, 5]:
    t = test[test.rk <= k]
    print(f"{k}  {len(t):>4}  {int(t.y.sum()):>8}  {int(t.y_near.sum()):>12}")

rule = (test.bg_strength >= 1.5) & (test.new_ext == 1) & (test.vol_rank50 >= 0.9) & (test.wick_trend >= 0.3)
r = test[rule]
print(f"\nYOUR RULE IN CODE: flags {len(r)}, hit_exact {int(r.y.sum())}, hit_within_1bar {int(r.y_near.sum())}")

print("\nWhat the model uses most:")
print(pd.Series(model.feature_importances_, FEATS).sort_values(ascending=False).round(3).to_string())

# chart markers: BC = buying climax (top), SC = selling climax (bottom)
show = ok[ok.time >= SPLIT].copy()
show["p"] = model.predict_proba(show[FEATS])[:, 1]
show["rk"] = show.groupby("date").p.rank(ascending=False, method="first")
top = show[show.rk <= TOP_K]
markers = [{"time": int(r.time.timestamp()),
            "position": "aboveBar" if r.is_up else "belowBar",
            "color": "#ffd600",
            "shape": "arrowDown" if r.is_up else "arrowUp",
            "text": ("BC " if r.is_up else "SC ") + f"{r.p*100:.0f}%"} for r in top.itertuples()]
json.dump(markers, open(f"site/model_{TF}.json", "w"))
print("\nchart flags saved:", len(markers))