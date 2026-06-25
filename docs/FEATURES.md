# 🧬 FEATURES.md — Feature Engineering & Preprocessing

> **Modul**: `features.py`
> **Fungsi**: Memilih, membersihkan, dan menormalisasi indikator menjadi fitur ML.

---

## 🎯 Tujuan
Memilih fitur-fitur teknikal yang relevan, membersihkan data, melakukan pemisahan (*split*) secara kronologis, dan menormalisasi (*scaling*) data agar siap dilatih oleh model Machine Learning tanpa *data leakage*.

---

## 🛠️ Proses Pipeline

Script `features.py` mengeksekusi 6 langkah utama secara berurutan:

1. **Load & Build Features**: Membaca data yang sudah dilabeli (`labeling.py`) dan menghitung semua 25 indikator teknikal dari `indicators.py`.
2. **Seleksi & Validasi Fitur**: Memilih 18 fitur unggulan yang terbukti stasioner dan relevan, membuang fitur harga absolut (seperti *open*, *close*) yang dapat menyebabkan *overfitting*.
3. **Cleaning**: Membuang baris yang mengandung nilai `NaN` atau `Inf`. Nilai `NaN` biasanya ada di awal data karena indikator (seperti EMA/SMA) membutuhkan *warmup period*.
4. **Chronological Split**: Membagi data menjadi **Train (70%)**, **Validation (15%)**, dan **Test (15%)**. Pemisahan ini dilakukan murni berdasarkan waktu **tanpa random split**, untuk mencegah kebocoran data (*data leakage*) dari masa depan ke masa lalu.
5. **Scaling**: Menerapkan `RobustScaler` **hanya pada data Train** (untuk menghindari *leakage*), kemudian mengaplikasikan transformasi tersebut pada data *Validation* dan *Test*. `RobustScaler` dipilih karena tahan terhadap sifat *outlier* yang lazim di aset *crypto*.
6. **Laporan & Simpan**: Menyimpan hasil *split* ke dalam file berformat `.parquet` untuk pembacaan memori yang super cepat oleh model XGBoost.

---

## 📊 Daftar 18 Fitur yang Dipilih

Berikut adalah fitur-fitur final yang akan diumpankan ke model ML:

| Kategori | Fitur | Alasan / Keterangan |
|----------|-------|---------------------|
| **Trend** | `adx` | Kekuatan trend absolut (0-100) |
| **Trend** | `plus_di` | Kekuatan tekanan *bullish* |
| **Trend** | `minus_di` | Kekuatan tekanan *bearish* |
| **Trend** | `ema_distance_20` | Jarak relatif harga dari EMA20 yang dinormalisasi dengan ATR |
| **Momentum** | `rsi_14` | Indikator *overbought/oversold* (0-100) |
| **Momentum** | `macd_hist` | Percepatan/perlambatan momentum MACD |
| **Momentum** | `stoch_k` & `stoch_d` | Momentum osilator stokastik yang responsif |
| **Momentum** | `roc_10` | *Rate of Change* harga 10 periode |
| **Volatilitas** | `bb_width` | Squeeze detector (lebar *Bollinger Bands* untuk mendeteksi *breakout*) |
| **Volatilitas** | `atr_ratio` | Akselerasi volatilitas (ATR 7 dibagi ATR 14) |
| **Volatilitas** | `percent_b` | Posisi relatif harga di dalam *Bollinger Bands* (0 sampai 1) |
| **Volume** | `volume_ratio` | Volume saat ini dibandingkan dengan rata-rata volumenya |
| **Regime** | `choppiness` | Indeks untuk mendeteksi apakah market sedang konsolidasi atau *trending* |
| **Regime** | `is_trending` | Boolean (*True/False*): Apakah nilai ADX > 25? |
| **Statistik** | `zscore_20` | Sinyal *mean reversion* yang dipastikan stasioner |
| **Micro** | `candle_body_ratio` | Proporsi *body* dari *candle* terhadap panjang totalnya (*conviction*) |
| **Pattern** | `bullish_divergence` | Deteksi divergensi antara penurunan harga dengan RSI |

> ⚠️ **Mengapa harga absolut (`close`, `high`, `open`) dibuang?**
> Harga mentah tidak bersifat stasioner. Memasukkan harga absolut berisiko mengecoh model (misalnya: AI menghafal bahwa *buy* hanya untung jika harga BTC > $60,000, sehingga di masa depan jika harga jatuh ke $30,000 AI tak berani mengambil posisi beli).

---

## 💾 Struktur Output

Semua hasil *preprocessing* disimpan di folder `data/features/`:

```text
data/features/
├── BTC_X_train.parquet      ← 18 Fitur Training
├── BTC_y_train.parquet      ← Label Training (0/1)
├── BTC_X_val.parquet        ← 18 Fitur Validasi
├── BTC_y_val.parquet        ← Label Validasi
├── BTC_X_test.parquet       ← 18 Fitur Testing
├── BTC_y_test.parquet       ← Label Testing
├── BTC_meta_train.parquet   ← Metadata (open_time & label) untuk keperluan audit
└── BTC_scaler.pkl           ← Object RobustScaler untuk inference / live trading
```

---

## ⚙️ Cara Penggunaan (CLI)

```powershell
# Jalankan pipeline penuh untuk semua koin
python features.py

# Analisis dan lihat statistik di konsol saja (preview tanpa simpan file)
python features.py --preview

# Jalankan untuk koin tertentu saja
python features.py --coin BTC

# Matikan scaling (jika eksperimen algoritma pohon yang tidak butuh normalisasi)
python features.py --no-scale
```

---

## 🔌 API untuk Modul Lain

Jika modul lain (seperti `train_entry.py`) memerlukan data fitur:

```python
from features import load_features, load_scaler

# 1. Load data training (X dan y otomatis terpisah)
X_train, y_train = load_features("BTC", split="train")

# 2. Load data validasi atau test
X_test, y_test = load_features("BTC", split="test")

# 3. Load Scaler (Berguna nanti saat Live Trading)
scaler = load_scaler("BTC")
X_live_scaled = scaler.transform(X_live_raw)
```
