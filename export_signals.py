import pandas as pd, numpy as np, json

def build(tf):
    df = pd.read_csv(f"xauusd_{tf}.csv", parse_dates=["time"]).tail(5000).reset_index(drop=True)
    df["vol"] = df.tick_volume
    df["spr"] = df.high - df.low
    df["vol_ratio"] = df.vol / df.vol.rolling(20).mean()
    df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
    df["pos"] = (df.close - df.low) / df.spr.replace(0, np.nan)   # close position inside the bar
    tr = pd.concat([df.high - df.low,
                    (df.high - df.close.shift()).abs(),
                    (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["hh20"] = df.high.shift().rolling(20).max()
    lowvol = df.vol < np.minimum(df.vol.shift(1), df.vol.shift(2))

    # previous day high / low
    df["date"] = df.time.dt.date
    daily = df.groupby("date").agg(dh=("high", "max"), dl=("low", "min")).shift(1)
    df["pdh"] = df.date.map(daily.dh)
    df["pdl"] = df.date.map(daily.dl)

    # VSA rules
    up, dn = df.close > df.open, df.close < df.open
    df["climactic"] = (df.vol_ratio >= 2) & (df.spr_ratio >= 1.5)
    df["no_demand"] = up & (df.spr_ratio < 1) & lowvol
    df["no_supply"] = dn & (df.spr_ratio < 1) & lowvol
    df["upthrust"] = (df.high > df.hh20) & (df.pos <= 0.3) & (df.vol_ratio >= 1.5)

    # is the bar at a level? (within half ATR)
    tol = 0.5 * df.atr
    near = pd.Series(False, index=df.index)
    for lvl in ["pdh", "pdl"]:
        for c in ["high", "low", "close"]:
            near |= (df[c] - df[lvl]).abs() <= tol
    df["at_level"] = near

    # markers for the chart
    style = {
        "climactic": ("#ffd600", "circle", "aboveBar", "CLIMAX"),
        "no_demand": ("#ff5252", "arrowDown", "aboveBar", "ND"),
        "no_supply": ("#69f0ae", "arrowUp", "belowBar", "NS"),
        "upthrust":  ("#ff9100", "arrowDown", "aboveBar", "UT"),
    }
    markers = []
    for r in df.itertuples():
        for name, (color, shape, pos, text) in style.items():
            if getattr(r, name):
                markers.append({"time": int(r.time.timestamp()), "position": pos,
                                "color": color, "shape": shape,
                                "text": text + (" @L" if r.at_level else "")})

    def line(col):
        d = df.dropna(subset=[col])
        return [{"time": int(t.timestamp()), "value": float(v)} for t, v in zip(d.time, d[col])]

    json.dump({"markers": markers, "pdh": line("pdh"), "pdl": line("pdl")},
              open(f"site/signals_{tf}.json", "w"))
    df.to_csv(f"signals_{tf}.csv", index=False)   # we will train the model on this later
    print(tf, "signals:", len(markers), "| at level:", int(df.at_level[
        df.climactic | df.no_demand | df.no_supply | df.upthrust].sum()))

for tf in ["M5", "M15", "H1"]:
    build(tf)