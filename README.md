# 🤖 Crypto AI Trading System

> **Swing Trading AI** untuk 5 cryptocurrency (BTC, BNB, SOL, XRP, ETH) pada timeframe 4h menggunakan pendekatan Machine Learning berbasis indikator teknikal.

---

## 🎯 Tujuan Sistem

| Fase | Tujuan | Status |
|------|--------|--------|
| **Entry Detection** | Baca chart → deteksi tren → tentukan momentum buy | ✅ Selesai |
| **Backtesting**     | Simulasi paper trading, hitung Alpha & Profit | ✅ Selesai |
| **Exit Management** | Analisis realtime → kapan sell terbaik (RL) | ✅ Selesai |

---

## 🏗️ Arsitektur Model

```
Layer 1: MARKET REGIME FILTER   (EMA 50 Harian & ADX)
              ↓ (lolos filter)
Layer 2: ENTRY SIGNAL MODEL     (XGBoost Classifier 4H → BUY / HOLD)
              ↓ (signal BUY)
Layer 3: EXIT MANAGEMENT        (RL Micro Sniper 1H dengan Penalty Trailing Stop)
```

---

## 📁 Struktur Proyek

```
ACT/
├── get_data.py          ← Pipeline download data dari Binance
├── indicators.py        ← Library 25 indikator teknikal
├── eda.py               ← Exploratory Data Analysis
├── labeling.py          ← Triple Barrier Labeling
├── features.py          ← Feature engineering & preprocessing
├── train_entry.py       ← Training XGBoost entry classifier
├── backtest.py          ← Mesin simulasi trading (Paper Trading)
│
├── data/
│   ├── raw/             ← CSV OHLCV per koin
│   ├── labeled/         ← CSV dengan label triple barrier
│   ├── features/        ← (Output) Parquet untuk fitur siap pakai
│   └── parquet/         ← Parquet gabungan
│
├── models/              ← Model XGBoost yang sudah dilatih
│
├── reports/
│   ├── eda/             ← Charts EDA
│   ├── training/        ← Laporan dan chart hasil training
│   └── backtest/        ← Laporan simulasi dan equity curve
│
└── docs/                ← Dokumentasi teknis
    ├── GET_DATA.md
    ├── INDICATORS.md
    ├── EDA.md
    ├── LABELING.md
    ├── FEATURES.md
    ├── TRAIN_ENTRY.md
    └── BACKTEST.md
```

---

## 📚 Dokumentasi Per Modul

| File | Dokumentasi | Deskripsi Singkat |
|------|-------------|-------------------|
| `get_data.py` | [GET_DATA.md](docs/GET_DATA.md) | Download OHLCV dari Binance |
| `indicators.py` | [INDICATORS.md](docs/INDICATORS.md) | 25 indikator teknikal |
| `eda.py` | [EDA.md](docs/EDA.md) | Analisis & visualisasi data |
| `labeling.py` | [LABELING.md](docs/LABELING.md) | Triple Barrier labeling |
| `features.py` | [FEATURES.md](docs/FEATURES.md) | Preprocessing & stationarity |
| `train_entry.py`| [TRAIN_ENTRY.md](docs/TRAIN_ENTRY.md) | Training XGBoost & Optuna |
| `backtest.py` | [BACKTEST.md](docs/BACKTEST.md) | Mesin simulasi trading |
| `train_exit.py` | [TRAIN_EXIT.md](docs/TRAIN_EXIT.md) | (Usang) Training model prediksi Exit (Regressor) |
| `rl_exit.py`  | [RL_EXIT.md](docs/RL_EXIT.md) | Training Agen RL PPO 1H (Micro Sniper) |

---

## 🚀 Quick Start

### 1. Setup Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install pandas numpy matplotlib scipy requests pyarrow xgboost scikit-learn
```

### 2. Download Data
```powershell
python get_data.py --days 365
```

### 3. Jalankan EDA
```powershell
python eda.py --tf 4h
```

### 4. Buat Label
```powershell
python labeling.py
```

### 5. Feature Engineering
```powershell
python features.py
```

### 6. Training Model
```powershell
python train_entry.py --combined
```

### 7. Backtesting
```powershell
python backtest.py --combined
```

---

## 📊 Status Dataset

| Koin | Timeframe | Candles | Periode |
|------|-----------|---------|---------|
| BTC, BNB, SOL, XRP, ETH | 4h | ~2,190 each | Jun 2025 – Jun 2026 |
| BTC, BNB, SOL, XRP, ETH | 1h | ~8,760 each | Jun 2025 – Jun 2026 |
| BTC, BNB, SOL, XRP, ETH | 1d | ~365 each | Jun 2025 – Jun 2026 |

### Hasil Labeling (4h, Triple Barrier: TP=2×ATR, SL=1.5×ATR, MaxHold=16)

| Koin | Total | BUY% | HOLD% |
|------|-------|------|-------|
| BTC | 2,174 | 35.1% | 64.9% |
| BNB | 2,174 | 39.8% | 60.2% |
| SOL | 2,174 | 36.8% | 63.2% |
| XRP | 2,174 | 34.2% | 65.8% |
| ETH | 2,174 | 37.1% | 62.9% |

---

## 📅 Roadmap

```
✅ Phase 0 — Foundation
   ├── get_data.py    (data pipeline)
   ├── indicators.py  (25 technical indicators)
   ├── eda.py         (exploratory analysis)
   └── labeling.py    (triple barrier labels)

✅ Phase 1 — Entry Model & Backtest
   ├── features.py    (feature selection & preprocessing)
   ├── train_entry.py (XGBoost classifier)
   └── backtest.py    (offline paper trading engine)

✅ Phase 2 — Exit Model
   ├── ✅ train_exit.py  (XGBoost regressor)
   └── ✅ rl_exit.py     (PPO reinforcement learning)

🔲 Phase 3 — Deployment
   └── realtime.py    (live trading loop via ccxt/websocket)
```

---

## 🛠️ Tech Stack

| Kategori | Library |
|----------|---------|
| Data | `pandas`, `numpy`, `pyarrow` |
| API | `requests` |
| Visualization | `matplotlib`, `scipy` |
| ML | `xgboost`, `scikit-learn` |
| RL (Phase 2) | `stable-baselines3`, `gymnasium` |
| Live Trading (Phase 3) | `ccxt`, `websocket-client` |

---

## ⚠️ Catatan Penting

> **Data Leakage:** Selalu gunakan `TimeSeriesSplit` atau Walk-Forward Validation. **Jangan** random split pada data time series.

> **Spot Only:** Sistem ini hanya untuk spot trading (BUY-SELL). Tidak ada short position.

> **Paper Trading First:** Selalu validasi dengan paper trading sebelum live trading dengan modal nyata.
