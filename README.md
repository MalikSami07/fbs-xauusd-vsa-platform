# XAUUSD VSA Climax AI (FBS MT5 Live + Web Chart)

An end-to-end machine learning project for **Volume Spread Analysis (VSA)** on **XAUUSD (Gold)** using live tick-volume and OHLC data from **FBS MetaTrader 5 (`FBSTradestone-Demo`)**. The system detects **Buying Climax (`BC`)** and **Selling Climax (`SC`)** bars across multiple timeframes (`M1`, `M3`, `M5`, `M15`) and displays them on an interactive TradingView Lightweight Charts web interface.

---

## Architecture

1. **Data & Live Feed (`server.py`, `get_data.py`)**
   - Connects directly to the Windows `MetaTrader5` terminal (`XAUUSD`, broker server time) so candles and tick volume match MT5 identically.
   - Exposes `/api/candles` (live 1-second candle updates) and `/api/signals` (closed-bar AI predictions) with CORS enabled.
2. **Per-Timeframe ML Ensembles (`server.py`, `my_labels_all.csv`)**
   - Trains a separate **ExtraTrees + RandomForest ensemble** (`0.6 * ExtraTreesClassifier + 0.4 * RandomForestClassifier`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`) for each labeled timeframe (`M1`, `M3`, `M5`, `M15`), because each timeframe has distinct candle spread and tick-volume dynamics.
   - Calibrates a per-timeframe probability threshold from a chronological validation split.
3. **Interactive Web Chart (`site/index.html`)**
   - Built with **TradingView Lightweight Charts v4.2.0**.
   - Supports timeframe switching (`M1`, `M3`, `M5`, `M15`, `M30`, `H1`, `D1`), click-to-label (`MY` markers), CSV export (`my_labels_all.csv`), live tunnel mode (`?api=<tunnel_url>`), and automatic static snapshot fallback (`site/data_*.json`, `site/model_*.json`).

---

## Engineered VSA Features (19 Features)

Rather than judging a single candle in isolation, the model captures **immediate price background**, **trend-side weakness**, and **volume/effort**:

- **Background Context**: `bg_strength` (25-bar move / ATR), `bg_12`, `bg_60`, `steady` (directional bar share), `new_ext` (48-bar high/low breakout), `new_ext100` (100-bar breakout).
- **Trend-Side Weakness**: `wick_trend` (upper wick in uptrend / lower wick in downtrend), `weak_close` (close away from extreme), `bar_in_trend`, `body` (body-to-spread ratio).
- **Volume & Effort**: `vol_ratio`, `vol_rank50`, `vol_rank100`, `vol_jump`, `spr_ratio`, `spr_atr`, `effort` (`vol_ratio * spr_ratio`), `effort_vs_res` (`vol_ratio / (body + 0.15)`), `hour`.

---

## Out-of-Sample Evaluation (`M1` – `M15`)

Evaluated using a chronological **65% train / 35% test** split per timeframe (142 total labeled climaxes in `my_labels_all.csv`):

| Timeframe | Total Bars (Labels) | Train → Test Labels | Avg Precision (Random Baseline) | Lift | Top 5/day Hits (±1 bar) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **M15** | 2,843 (31) | 21 → 10 (1,089 bars) | **0.179** (0.0092) | **19.5x** | **7 / 10** (60–70% recall) |
| **M5** | 5,363 (52) | 23 → 29 (1,907 bars) | **0.241** (0.0152) | **15.9x** | **7 / 29** |
| **M3** | 3,008 (33) | 9 → 24 (1,296 bars) | **0.228** (0.0185) | **12.3x** | **3 / 24** |
| **M1** | 4,277 (26) | 1 → 25 (2,672 bars) | **0.056** (0.0094) | **6.0x** | **1 / 25** |

---

## Quick Start

### 1. Run Locally (with FBS MT5 open on Windows)
```bash
pip install -r requirements.txt
python server.py
```
Open **http://localhost:8000** in your browser.

### 2. Update Static Snapshots for 24/7 Hosting
```bash
python export_site.py
```
This exports fresh 3,000-bar `site/data_*.json` (`M1`–`D1`) and `site/model_*.json` (`M1`–`M15`) files.

### 3. Deploy to Vercel + Live Tunnel (100% Free)
1. Push this repository to GitHub and import it on **Vercel** (`vercel.json` automatically serves `site/`).
2. To stream live MT5 data to your Vercel site while your PC is on, run a **Cloudflare Tunnel** (`cloudflared`) pointing to `http://localhost:8000` and open:
   ```
   https://<your-project>.vercel.app/?api=https://<your-tunnel-url>
   ```
   When your PC is off, the site automatically falls back to the saved FBS snapshots.
