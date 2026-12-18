"""Reproducible chronological Train / Validation / Untouched-Test evaluation."""
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from server import (
    FEATS, SYMBOL, TFS, _calibrate_threshold, _fit_ensemble,
    _load_tf_frame, _predict_ensemble, compute_features,
)


def evaluate_timeframe(tf, grp):
    df = _load_tf_frame(tf)
    if df.empty:
        return None
    df = compute_features(df)
    df["y"] = df.time.isin(grp.time).astype(int)
    df["y_near"] = ((df.y + df.y.shift(1).fillna(0) + df.y.shift(-1).fillna(0)) > 0).astype(int)
    ok = df.dropna(subset=FEATS)
    t_min = grp.time.min() - pd.Timedelta(days=1)
    t_max = grp.time.max() + pd.Timedelta(minutes=1)
    sub = ok[(ok.time >= t_min) & (ok.time <= t_max)].copy()

    dates = sorted(sub.time.dt.date.unique())
    if len(dates) < 3:
        return {"tf": tf, "note": f"Only {len(dates)} labeled days; need >=3 for 3-way split."}

    # 3-way chronological split: Train+Val (first 75% of dates) -> Untouched Test (last 25% of dates)
    test_cut = dates[max(2, int(len(dates) * 0.75))]
    train_val = sub[sub.time.dt.date < test_cut].copy()
    test = sub[sub.time.dt.date >= test_cut].copy()
    if len(np.unique(train_val.y)) < 2 or test.empty or test.y.sum() == 0:
        return {"tf": tf, "note": "Insufficient positive labels in train/test split."}

    thresh = _calibrate_threshold(train_val)
    ens = _fit_ensemble(train_val[FEATS], train_val.y)
    test["p"] = _predict_ensemble(ens, test[FEATS])
    hits = test[test.p >= thresh]

    ap = float(average_precision_score(test.y, test.p))
    rnd = float(test.y.mean())
    return {
        "tf": tf,
        "total_bars": len(sub),
        "train_pos": int(train_val.y.sum()),
        "test_bars": len(test),
        "test_pos": int(test.y.sum()),
        "thresh": round(thresh, 3),
        "ap": round(ap, 3),
        "random": round(rnd, 4),
        "lift": round(ap / max(rnd, 1e-9), 1),
        "flags": len(hits),
        "hit_exact": int(hits.y.sum()),
        "hit_1bar": int(hits.y_near.sum()),
    }


if __name__ == "__main__":
    if not mt5.initialize():
        raise SystemExit("MT5 connection failed: " + str(mt5.last_error()))
    mt5.symbol_select(SYMBOL, True)
    lab = pd.read_csv("my_labels_all.csv", parse_dates=["time"])
    for tf in ["M1", "M3", "M5", "M15"]:
        grp = lab[lab.tf == tf]
        if grp.empty:
            continue
        res = evaluate_timeframe(tf, grp)
        print(res)
    mt5.shutdown()
