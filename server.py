import json, threading
from datetime import datetime, timedelta
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

SYMBOL = "XAUUSD"
TFS = {
    "M1": mt5.TIMEFRAME_M1, "M3": mt5.TIMEFRAME_M3, "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1, "D1": mt5.TIMEFRAME_D1,
}
FEATS = [
    "bg_strength", "steady", "new_ext", "wick_trend", "weak_close",
    "bar_in_trend", "spr_ratio", "vol_ratio", "vol_rank50", "vol_jump", "body",
    "spr_atr", "vol_rank100", "bg_12", "bg_60", "new_ext100",
    "effort", "effort_vs_res", "hour",
]
STATIC_MODEL_END = pd.Timestamp("2026-12-15")
lock = threading.Lock()
MODELS = {}


def compute_features(df):
    """Compute VSA background, trend-side weakness, and volume/spread features."""
    df = df.copy()
    df["spr"] = df.high - df.low
    sp = df.spr.replace(0, np.nan)
    df["spr_ratio"] = df.spr / df.spr.rolling(20).mean()
    df["vol_ratio"] = df.tick_volume / df.tick_volume.rolling(20).mean()
    df["vol_rank50"] = df.tick_volume.rolling(50).apply(lambda x: (x[-1] >= x).mean(), raw=True)
    df["vol_rank100"] = df.tick_volume.rolling(100).apply(lambda x: (x[-1] >= x).mean(), raw=True)
    df["vol_jump"] = df.tick_volume / df.tick_volume.shift(1).rolling(5).mean()
    tr = pd.concat([df.spr, (df.high - df.close.shift()).abs(),
                    (df.low - df.close.shift()).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["spr_atr"] = df.spr / df.atr

    bg = (df.close.shift(1) - df.close.shift(25)) / df.atr
    df["bg_strength"] = bg.abs()
    up = bg >= 0
    df["is_up"] = up.astype(int)
    df["bg_12"] = ((df.close.shift(1) - df.close.shift(13)) / df.atr).abs()
    df["bg_60"] = ((df.close.shift(1) - df.close.shift(61)) / df.atr).abs()
    up_share = (df.close.diff() > 0).rolling(12).mean().shift(1)
    df["steady"] = np.where(up, up_share, 1 - up_share)
    hh = df.high >= df.high.shift(1).rolling(48).max()
    ll = df.low <= df.low.shift(1).rolling(48).min()
    df["new_ext"] = np.where(up, hh, ll).astype(int)
    hh100 = df.high >= df.high.shift(1).rolling(100).max()
    ll100 = df.low <= df.low.shift(1).rolling(100).min()
    df["new_ext100"] = np.where(up, hh100, ll100).astype(int)

    upper = (df.high - df[["open", "close"]].max(axis=1)) / sp
    lower = (df[["open", "close"]].min(axis=1) - df.low) / sp
    df["wick_trend"] = np.where(up, upper, lower)
    df["weak_close"] = np.where(up, (df.high - df.close) / sp, (df.close - df.low) / sp)
    df["bar_in_trend"] = np.sign(df.close - df.open) * np.where(up, 1, -1)
    df["body"] = (df.close - df.open).abs() / sp
    df["effort"] = df.vol_ratio * df.spr_ratio
    df["effort_vs_res"] = df.vol_ratio / (df.body + 0.15)
    df["hour"] = df.time.dt.hour
    return df


def _load_tf_frame(tf):
    """Load historical candles for `tf` by merging CSV (if present) with latest MT5 bars."""
    frames = []
    try:
        frames.append(pd.read_csv(f"xauusd_{tf}.csv", parse_dates=["time"]))
    except FileNotFoundError:
        pass
    rates = mt5.copy_rates_from_pos(SYMBOL, TFS[tf], 1, 10000)
    if rates is not None:
        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return (pd.concat(frames, ignore_index=True)
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True))


def _fit_ensemble(X, y):
    et = ExtraTreesClassifier(n_estimators=400, min_samples_leaf=2,
                              class_weight="balanced_subsample", random_state=0, n_jobs=-1)
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                                class_weight="balanced_subsample", random_state=0, n_jobs=-1)
    et.fit(X, y)
    rf.fit(X, y)
    return et, rf


def _predict_ensemble(models, X):
    et, rf = models
    return 0.6 * et.predict_proba(X)[:, 1] + 0.4 * rf.predict_proba(X)[:, 1]


def _calibrate_threshold(sub):
    """Calibrate per-TF threshold targeting ~1.5x the user's labeled climaxes/day (4..10/day)."""
    labeled_days = sub[sub.y == 1].time.dt.date.nunique()
    avg_per_day = sub.y.sum() / max(1, labeled_days)
    target_k = int(np.clip(round(avg_per_day * 1.5), 4, 10))

    dates = sorted(sub.time.dt.date.unique())
    if len(dates) < 3:
        return 0.25
    split_date = dates[max(1, int(len(dates) * 0.6))]
    train_sub = sub[sub.time.dt.date < split_date]
    val = sub[sub.time.dt.date >= split_date].copy()
    if len(np.unique(train_sub.y)) < 2 or val.empty:
        return 0.25
    val_models = _fit_ensemble(train_sub[FEATS], train_sub.y)
    val["p"] = _predict_ensemble(val_models, val[FEATS])
    val["date"] = val.time.dt.date
    daily_kth = val.groupby("date").p.apply(lambda s: s.nlargest(target_k).iloc[-1] if len(s) >= target_k else s.min())
    return float(np.clip(daily_kth.median(), 0.15, 0.75))


def train_climax_models():
    """Train a separate ExtraTrees+RandomForest ensemble and threshold for each labeled timeframe."""
    lab = pd.read_csv("my_labels_all.csv", parse_dates=["time"])
    models = {}
    for tf, grp in lab.groupby("tf"):
        if tf not in TFS:
            continue
        df = _load_tf_frame(tf)
        if df.empty:
            continue
        df = compute_features(df)
        df["y"] = df.time.isin(grp.time).astype(int)
        ok = df.dropna(subset=FEATS)
        t_min = grp.time.min() - pd.Timedelta(days=1)
        t_max = grp.time.max() + pd.Timedelta(minutes=1)
        sub = ok[(ok.time >= t_min) & (ok.time <= t_max)].copy()
        if sub.y.sum() == 0 or len(np.unique(sub.y)) < 2:
            continue
        ens = _fit_ensemble(sub[FEATS], sub.y)
        thresh = _calibrate_threshold(sub)
        models[tf] = (ens, thresh)
        print(f"Trained {tf} ensemble: {int(sub.y.sum())} labels across {len(sub)} bars (threshold={thresh:.3f})")
    return models


def init_app():
    """Initialize MT5 connection and train per-timeframe climax models."""
    if not mt5.initialize():
        raise SystemExit("MT5 connection failed: " + str(mt5.last_error()))
    mt5.symbol_select(SYMBOL, True)
    print("Connected to:", mt5.account_info().server)
    MODELS.clear()
    MODELS.update(train_climax_models())


def build_signal_markers(tf, count=3000):
    """Score all closed MT5 candles on the chart for `tf` and return BC/SC markers."""
    if tf not in MODELS:
        return {"threshold": 0.0, "today_count": 0, "markers": [], "untrained": True}
    ens, thresh = MODELS[tf]
    n = min(max(int(count), 200), 10000)
    with lock:
        rates = mt5.copy_rates_from_pos(SYMBOL, TFS[tf], 1, n)
    if rates is None:
        raise RuntimeError(str(mt5.last_error()))
    df = pd.DataFrame(rates)
    df["raw_time"] = df["time"].astype(int)
    df["time"] = pd.to_datetime(df["raw_time"], unit="s")
    df["dt"] = df["time"]
    df = compute_features(df)
    ok = df.dropna(subset=FEATS).copy()
    if ok.empty:
        return {"threshold": round(thresh, 3), "today_count": 0, "markers": []}

    ok["p"] = _predict_ensemble(ens, ok[FEATS])
    hits = ok[ok.p >= thresh]
    latest_date = ok.dt.dt.date.max()
    today_count = int((hits.dt.dt.date == latest_date).sum())

    markers = [{
        "time": int(r.raw_time),
        "position": "aboveBar" if r.is_up else "belowBar",
        "color": "#ffd600",
        "shape": "arrowDown" if r.is_up else "arrowUp",
        "text": ("BC " if r.is_up else "SC ") + f"{r.p * 100:.0f}%",
    } for r in hits.itertuples()]
    return {"threshold": round(thresh, 3), "today_count": today_count, "markers": markers}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory="site", **k)

    def log_message(self, *args):
        pass

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path not in ("/api/candles", "/api/signals"):
            return super().do_GET()
        q = parse_qs(u.query)
        tf = q.get("tf", ["M5"])[0]
        if tf not in TFS:
            return self._send_json(400, {"error": f"Unknown timeframe: {tf}"})
        try:
            if u.path == "/api/signals":
                cnt = int(q.get("count", ["3000"])[0])
                return self._send_json(200, build_signal_markers(tf, cnt))
            with lock:
                if "from" in q:   # candles by time (broker time)
                    t0 = datetime.strptime(q["from"][0], "%Y-%m-%d %H:%M")
                    t1 = (datetime.strptime(q["to"][0], "%Y-%m-%d %H:%M") if "to" in q
                          else datetime.now() + timedelta(days=2))
                    rates = mt5.copy_rates_range(SYMBOL, TFS[tf], t0, t1)
                else:
                    n = min(int(q.get("count", ["3000"])[0]), 20000)
                    rates = mt5.copy_rates_from_pos(SYMBOL, TFS[tf], 0, n)
            if rates is None:
                raise RuntimeError(str(mt5.last_error()))
            out = [{"time": int(r["time"]), "open": float(r["open"]), "high": float(r["high"]),
                    "low": float(r["low"]), "close": float(r["close"]),
                    "volume": int(r["tick_volume"])} for r in rates]
            self._send_json(200, out)
        except Exception as e:
            self._send_json(500, {"error": str(e)})


if __name__ == "__main__":
    init_app()
    print("Open http://localhost:8000")
    ThreadingHTTPServer(("", 8000), Handler).serve_forever()