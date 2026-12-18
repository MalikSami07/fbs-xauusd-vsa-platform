# MAX VSA — XAUUSD VSA Climax AI (FBS MT5 Live + Web Platform)

An end-to-end **AI Architecture** final project for **Volume Spread Analysis (VSA)** on **XAUUSD (Gold)** using live OHLC and tick-volume data from **FBS MetaTrader 5 (`FBSTradestone-Demo`)**. The system detects **Buying Climax (`BC`)** and **Selling Climax (`SC`)** bars across multiple timeframes (`M1`, `M3`, `M5`, `M15`) and presents them on an interactive TradingView Lightweight Charts web interface.

- **Student:** SAMIULLAH (`70177457`) — BS Embedded Systems, Section C (Instructor: Sir Awais)
- **Live Website:** https://fbs-xauusd-vsa-platform-site.vercel.app/
- **GitHub Repository:** https://github.com/MalikSami07/fbs-xauusd-vsa-platform
- **Demo Video (Google Drive):** https://drive.google.com/file/d/1wsKv7LmuZrz1CwF_Dd_dYCFw9v2XrG2v/view?usp=sharing

---

## 1. Problem Statement & Objectives

- **Problem:** Retail gold traders struggle to identify institutional climax bars (high-volume exhaustion tops/bottoms) in real time across multiple timeframes (`M1`–`M15`), and third-party web charts differ in tick volume and server timestamps from the trader's FBS MT5 terminal.
- **Objective:** Build a broker-exact live charting platform paired with per-timeframe machine learning ensembles trained on domain-labeled VSA climax bars, while remaining accessible 24/7 via static snapshots when the local MT5 feed is offline.

---

## 2. System Architecture (5-Stage Pipeline)

```mermaid
flowchart LR
    A["1. Data Acquisition<br/>FBS MT5 Terminal (Windows)<br/>XAUUSD OHLC + Tick Volume"] --> B["2. Feature Engineering<br/>19 Scale-Invariant VSA Features<br/>(ATR, Wicks, Vol Rank, Effort)"]
    B --> C["3. Per-TF ML Ensemble<br/>0.6 ExtraTrees + 0.4 RandomForest<br/>Separate Model per Timeframe"]
    C --> D["4. Inference & Signals<br/>Closed-Bar Probability Scoring<br/>BC (Top) / SC (Bottom) Markers"]
    D --> E["5. Hybrid Delivery<br/>Live Python API (server.py + Tunnel)<br/>Static JSON Fallback on Vercel"]
```

> **Deployment Note:** Vercel hosts the static frontend (`site/`), which streams live predictions from the Windows `server.py` backend when online and explicitly switches to a **`SAVED SNAPSHOT`** badge (displaying the last bar timestamp) when the local MT5 API is offline.

---

## 3. Dataset & Engineered VSA Features (19 Features)

- **Data Source:** FBS MetaTrader 5 (`FBSTradestone-Demo`), symbol `XAUUSD`, broker server time, closed bars only (`start_pos=1` to prevent forming-bar repainting).
- **Labels:** `my_labels_all.csv` — **142** domain-expert climax labels (`M5`: 52, `M3`: 33, `M15`: 31, `M1`: 26).
- **Features (`compute_features` in `server.py`):**
  - **Background Trend Context:** `bg_strength` (25-bar move / ATR), `bg_12`, `bg_60`, `steady` (directional bar share), `new_ext` (48-bar extreme), `new_ext100` (100-bar extreme).
  - **Trend-Side Weakness:** `wick_trend` (upper wick in uptrend / lower wick in downtrend), `weak_close` (close away from extreme), `bar_in_trend`, `body` (body-to-spread ratio).
  - **Volume & Effort:** `vol_ratio`, `vol_rank50`, `vol_rank100`, `vol_jump`, `spr_ratio`, `spr_atr`, `effort` (`vol_ratio * spr_ratio`), `effort_vs_res` (`vol_ratio / (body + 0.15)`), `hour`.

---

## 4. Training & Untouched Test Evaluation

Each timeframe is trained **independently** (`0.6 * ExtraTreesClassifier + 0.4 * RandomForestClassifier`, `400` trees each, `min_samples_leaf=2`, `class_weight="balanced_subsample"`).

To prevent data leakage, `evaluate.py` uses a **chronological 75% Train+Val / 25% Untouched Test split** (the probability threshold is calibrated inside the first 75% before scoring the untouched final 25%):

| Timeframe | Total Bars | Train Labels | Untouched Test Bars (Labels) | Threshold | PR-AUC (AP) | Random Baseline | Lift | Flags Fired | Exact / ±1-Bar Hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M15** | 2,843 | 24 | 721 (7) | 0.150 | **0.137** | 0.0097 | **14.1×** | 19 | **3 / 4** |
| **M5** | 5,363 | 34 | 1,359 (18) | 0.202 | **0.140** | 0.0132 | **10.5×** | 25 | **6 / 7** |
| **M3** | 3,008 | 14 | 838 (19) | 0.195 | **0.242** | 0.0227 | **10.7×** | 12 | **4 / 4** |
| **M1** | 4,277 | 7 | 1,302 (19) | 0.250 | **0.088** | 0.0146 | **6.0×** | 2 | **0 / 0** *(small-sample caveat)* |

---

## 5. Limitations & Failure Cases

1. **Small-Sample Uncertainty on `M1`:** Only 7 positive `M1` labels fell in the training window across 2 days, limiting out-of-sample recall (`0/19` at `0.250` threshold) compared to `M3`–`M15`.
2. **Windows MT5 Dependency for Live Mode:** `MetaTrader5` requires a running Windows FBS MT5 terminal; when offline, `site/chart.html` falls back to static snapshots exported by `export_site.py`.
3. **Static Macro Calendar & Non-DST Sessions:** The homepage weekly red-folder news table is a static reference schedule, and market session windows use standard UTC hours without automatic DST shifts.
4. **UI-Level Admin Toggle:** `?admin=1` in `chart.html` is a convenience UI toggle for `Export my labels`, not server-side authentication.

---

## 6. How to Run & Test

```bash
pip install -r requirements.txt

# Run unit tests (4/4 passing)
python -m unittest discover -s tests -v

# Run reproducible chronological evaluation (requires FBS MT5 running)
python evaluate.py

# Refresh static JSON snapshots in site/
python export_site.py

# Start live local + tunneled API server
python server.py
```

---

## 7. References

- **MetaTrader 5 Python API:** MetaQuotes Software Corp. (`MetaTrader5`)
- **Scikit-Learn (`ExtraTreesClassifier`, `RandomForestClassifier`):** Pedregosa et al., JMLR 2011
- **TradingView Lightweight Charts v4.2.0:** TradingView, Inc. (Apache-2.0)
- **Tailwind CSS & Lucide Icons:** Tailwind Labs & Lucide Contributors
