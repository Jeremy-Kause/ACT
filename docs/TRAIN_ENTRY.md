# 📚 TRAIN_ENTRY.md — Dokumentasi Training Entry Model

> **Modul**: `train_entry.py`
> **Layer**: Layer 2 — Entry Signal Model
> **Model**: XGBoost Classifier (Binary: BUY=1 / HOLD=0)

---

## 🎯 Tujuan

Melatih model klasifikasi yang menjawab satu pertanyaan:

> **"Berdasarkan 18 indikator teknikal saat ini, apakah kondisi pasar layak untuk eksekusi BUY?"**

Model ini beroperasi di **Layer 2** dari arsitektur corong keputusan, menerima data yang sudah lolos **Layer 1** (Market Regime Filter).

---

## 🏗️ Arsitektur Training

```
features.py (Parquet files)
     ↓
┌─────────────────────────────────┐
│  train_entry.py                 │
│                                 │
│  1. Load X_train, y_train, ...  │
│  2. Hitung scale_pos_weight     │
│  3. [Optional] Optuna Tuning    │
│  4. Train XGBoost + Early Stop  │
│  5. Evaluate (Val + Test)       │
│  6. Threshold Analysis          │
│  7. Overfitting Check           │
│  8. [Optional] SHAP Analysis    │
│  9. [Optional] Walk-Forward     │
│ 10. Save Model + Report         │
└─────────────────────────────────┘
     ↓
models/{COIN}_entry_model.pkl
models/{COIN}_entry_model.json
models/{COIN}_training_report.json
reports/training/{COIN}/*.png
```

---

## 📊 Input Data

File parquet dari `features.py`:

| File | Deskripsi |
|------|-----------|
| `data/features/{COIN}_X_train.parquet` | Fitur training (18 kolom) |
| `data/features/{COIN}_y_train.parquet` | Label training (0/1) |
| `data/features/{COIN}_X_val.parquet` | Fitur validasi |
| `data/features/{COIN}_y_val.parquet` | Label validasi |
| `data/features/{COIN}_X_test.parquet` | Fitur test |
| `data/features/{COIN}_y_test.parquet` | Label test |

### 18 Fitur yang Digunakan

| # | Fitur | Kategori | Deskripsi |
|---|-------|----------|-----------|
| 1 | `adx` | Trend | Kekuatan trend (0-100) |
| 2 | `plus_di` | Trend | Kekuatan bullish |
| 3 | `minus_di` | Trend | Kekuatan bearish |
| 4 | `ema_distance_20` | Trend | Jarak dari EMA20 (ATR-normalized) |
| 5 | `rsi_14` | Momentum | RSI 14 (0-100) |
| 6 | `macd_hist` | Momentum | MACD Histogram |
| 7 | `stoch_k` | Momentum | Stochastic %K |
| 8 | `stoch_d` | Momentum | Stochastic %D |
| 9 | `roc_10` | Momentum | Rate of Change 10 |
| 10 | `bb_width` | Volatilitas | Bollinger Band Width |
| 11 | `atr_ratio` | Volatilitas | ATR(7)/ATR(14) |
| 12 | `percent_b` | Volatilitas | Posisi dalam BB (0-1) |
| 13 | `volume_ratio` | Volume | Volume relatif |
| 14 | `choppiness` | Regime | Choppiness Index |
| 15 | `is_trending` | Regime | ADX > 25 (boolean) |
| 16 | `zscore_20` | Statistical | Z-Score 20 periode |
| 17 | `candle_body_ratio` | Micro | Conviction candle |
| 18 | `bullish_divergence` | Pattern | RSI Bullish Divergence |

---

## ⚙️ Default Parameters

```python
DEFAULT_PARAMS = {
    "n_estimators":     300,    # Jumlah trees
    "max_depth":        4,      # Kedalaman tree (dangkal = anti-overfit)
    "learning_rate":    0.05,   # Step size (lambat = lebih stabil)
    "subsample":        0.8,    # 80% data per tree
    "colsample_bytree": 0.8,   # 80% fitur per tree
    "min_child_weight": 5,      # Min samples per leaf
    "gamma":            0.1,    # Min loss reduction per split
    "reg_alpha":        0.1,    # L1 regularization
    "reg_lambda":       1.0,    # L2 regularization
}
```

### Mengapa Konservatif?

Dataset kecil (~1,500 rows per koin) → sangat rentan overfitting. Parameter sengaja dibuat:
- `max_depth=4` (bukan 6-8 default) → tree dangkal
- `min_child_weight=5` → butuh min 5 sampel per leaf
- `subsample=0.8, colsample_bytree=0.8` → stochastic regularization
- `learning_rate=0.05` → learning lambat, generalisasi lebih baik

---

## 🚀 Cara Pakai

### Basic Training
```powershell
# Train semua koin dengan default parameters
python train_entry.py

# Train satu koin saja
python train_entry.py --coin BTC
```

### Dengan Optuna Tuning
```powershell
# Optuna 50 trials (default)
python train_entry.py --tune

# Optuna 100 trials (lebih thorough)
python train_entry.py --tune --trials 100
```

### Mode Lanjutan
```powershell
# Walk-Forward Validation (robustness check)
python train_entry.py --walk-forward

# Combined model (semua koin jadi 1 model)
python train_entry.py --combined

# Cepat (tanpa SHAP)
python train_entry.py --no-shap
```

---

## 📈 Metrik Evaluasi

### Mengapa F1, Bukan Accuracy?

Dengan distribusi ~35% BUY vs ~65% HOLD:
- Model yang selalu prediksi HOLD → accuracy 65% (tinggi, tapi tidak berguna!)
- F1 Score mengharuskan **Precision DAN Recall** tinggi

| Metrik | Penjelasan | Target |
|--------|------------|--------|
| **Precision** | Dari sinyal BUY, berapa % benar? | > 50% |
| **Recall** | Dari semua peluang BUY, berapa % terdeteksi? | > 40% |
| **F1** | Harmonic mean Precision & Recall | > 0.50 |
| **ROC-AUC** | Overall discriminative power | > 0.60 |

### Threshold Analysis

Model mengoutput probabilitas (0-1), bukan langsung BUY/HOLD.
Threshold menentukan "seberapa yakin model harus sebelum sinyal BUY":

- **Threshold 0.5** (default) → balanced precision/recall
- **Threshold 0.6-0.7** → conservative (sedikit sinyal, tapi presisi tinggi)
- **Threshold 0.3-0.4** → aggressive (banyak sinyal, tapi banyak noise)

---

## 🔬 SHAP Analysis

SHAP (SHapley Additive exPlanations) menjelaskan **mengapa** model membuat prediksi tertentu:

- **Global**: Fitur mana yang paling penting secara keseluruhan?
- **Local**: Untuk satu prediksi spesifik, faktor apa yang mendorong ke BUY vs HOLD?

Output:
- `reports/training/{COIN}/{COIN}_shap_summary.png` — beeswarm plot
- Tabel ranking di `models/{COIN}_training_report.json`

Requires: `pip install shap` (opsional, fallback ke XGBoost feature importance)

---

## 🔄 Walk-Forward Validation

Simulasi cara model dipakai di dunia nyata:

```
Fold 1: [=====TRAIN=====][==TEST==]
Fold 2: [========TRAIN========][==TEST==]
Fold 3: [===========TRAIN===========][==TEST==]
```

Setiap fold selalu train pada data **lampau** dan test pada data **depan**.
Metrics **stabil antar fold** = model **robust** terhadap perubahan market regime.

Flag: F1 StdDev > 0.10 → model kurang stabil, perlu investigasi.

---

## 📁 Output Files

```
models/
├── BTC_entry_model.pkl          ← Model (pickle, cepat di Python)
├── BTC_entry_model.json         ← Model (XGBoost native, portable)
├── BTC_training_report.json     ← Semua metrics & params
├── BNB_entry_model.pkl
├── ...

reports/training/
├── BTC/
│   ├── BTC_training_report.png  ← Chart: CM + Importance + Metrics
│   └── BTC_shap_summary.png    ← SHAP beeswarm plot
├── BNB/
│   ├── ...
```

---

## 🔌 API untuk Modul Lain

```python
from train_entry import load_entry_model, load_training_report

# Load model
model = load_entry_model("BTC")

# Prediksi
y_proba = model.predict_proba(X_new)[:, 1]
signal = "BUY" if y_proba[0] >= 0.5 else "HOLD"
confidence = y_proba[0]

# Load report
report = load_training_report("BTC")
print(report["test_metrics"]["f1"])
```

---

## ⚠️ Catatan Penting

> **Data Leakage**: Scaler dan model HANYA di-fit pada training data. Validation dan test data hanya di-transform, tidak pernah di-fit ulang.

> **Class Imbalance**: Ditangani via `scale_pos_weight` (bukan SMOTE/oversampling yang bisa menyebabkan data leakage pada time series).

> **Overfitting Check**: Script otomatis memeriksa gap Train-Val F1. Gap > 0.15 = peringatan overfitting.

> **Optuna Dependency**: Optuna bersifat opsional. Tanpa Optuna, model tetap berjalan dengan default parameters yang sudah dioptimasi manual.

> **SHAP Dependency**: SHAP juga opsional. Tanpa SHAP, fallback ke XGBoost built-in feature importance.
