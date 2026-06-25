# 🔍 EDA.py — Exploratory Data Analysis

## Tujuan
Menjalankan analisis lengkap terhadap data OHLCV crypto untuk memahami karakteristik data sebelum masuk ke feature engineering dan training model. Menghasilkan laporan statistik dan visualisasi dalam folder `reports/eda/`.

---

## Konfigurasi

| Parameter | Value |
|-----------|-------|
| `RAW_DIR` | `data/raw/` |
| `REPORT_DIR` | `reports/eda/` |
| `COINS` | BTC, BNB, SOL, XRP, ETH |
| `INTERVALS` | 1h, 4h, 1d |

---

## Struktur Output

```
reports/eda/
├── eda_report.txt                  ← Laporan ringkasan teks
├── 1h/
│   ├── BTC_1h_price_overview.png
│   ├── BTC_1h_distributions.png
│   ├── ... (per koin)
│   ├── correlation_1h.png
│   └── comparison_1h.png
├── 4h/
│   └── ... (sama dengan 1h)
└── 1d/
    └── ...
```

---

## Fungsi-Fungsi Utama

### `load_data(coin, interval)` → DataFrame
Load CSV dan tambahkan kolom turunan dasar.

**Kolom turunan yang ditambahkan:**

| Kolom | Rumus | Kegunaan |
|-------|-------|---------|
| `returns` | `close.pct_change()` | Return per candle |
| `log_returns` | `log(close/close_prev)` | Log return (lebih normal) |
| `range_pct` | `(high-low)/open × 100` | Volatilitas candle dalam % |
| `body_pct` | `(close-open)/open × 100` | Arah & kekuatan candle |
| `hour` | `open_time.dt.hour` | Jam UTC (untuk pola intraday) |
| `dayofweek` | `open_time.dt.dayofweek` | Hari dalam seminggu |
| `month` | `open_time.dt.month` | Bulan (seasonality) |

---

### `data_quality_report(coin, interval, df)` → dict
Cek 6 aspek kualitas data:

| Aspek | Kondisi | Pengaruh |
|-------|---------|---------|
| **Duplikat** | `open_time` duplikat | Data ambigu |
| **Missing values** | NaN di OHLCV | Akan merusak indikator |
| **Gaps** | Selisih waktu > 1.5× interval | Candle yang hilang |
| **Zero volume** | `volume == 0` | Likuiditas tidak valid |
| **OHLC konsistensi** | `high < low`, dll | Data korup |
| **Extreme moves** | `|return| > 10%` per candle | Anomali/flash crash |

**Status:** `CLEAN` jika tidak ada duplikat, null, dan OHLC invalid.

---

### `descriptive_stats(coin, interval, df)` → DataFrame
Statistik deskriptif untuk kolom: `open`, `high`, `low`, `close`, `volume`, `returns`, `range_pct`.

Percentile: 1%, 5%, 25%, 50%, 75%, 95%, 99% + skewness + kurtosis.

---

### Visualisasi

#### `plot_price_overview(coin, interval, df, out_dir)`
**3-panel chart:**
1. **Price** — Line chart close + area high-low + SMA50 + SMA200
2. **Volume** — Bar chart (hijau=bullish, merah=bearish) + Volume SMA 20
3. **Returns** — Bar chart return per candle

#### `plot_distribution(coin, interval, df, out_dir)`
**6-panel distribution analysis:**
1. Returns Distribution (histogram)
2. Log Returns vs Normal Distribution (overlay)
3. Volume Distribution (log10 scale)
4. Candle Range % Distribution
5. Avg Return by Hour (1h/4h) atau by Day (1d)
6. Annualized Volatility Rolling (window 20 & 50)

#### `plot_correlation_matrix(interval, out_dir)`
Heatmap korelasi returns antar 5 koin (RdYlGn colormap, -1 to 1).

#### `plot_multi_coin_comparison(interval, out_dir)`
**2-panel perbandingan semua koin:**
1. Normalized price (base=100 dari awal dataset)
2. Cumulative returns (%)

---

### `stationarity_check(coin, interval, df)` → dict
Uji ML readiness data menggunakan pendekatan statistik:

| Uji | Metode | Output |
|-----|--------|--------|
| **Stationarity hint** | Bandingkan mean return first-half vs second-half | `returns_stationary_hint` (bool) |
| **Normalitas** | Jarque-Bera test | `jarque_bera_stat`, `jarque_bera_pval`, `is_normal` |
| **Price stationarity** | Selalu non-stationary (expected) | `price_nonstationary = True` |

> Crypto returns hampir selalu **non-normal** (fat tails, kurtosis tinggi) — ini normal dan expected.

---

### `generate_text_report(...)` → str
Buat laporan teks komprehensif berisi:
1. **Data Quality Summary** — tabel ringkasan semua koin & timeframe
2. **Price & Returns Summary** — statistik per koin (4h focus):
   - Price range, current price, total return
   - Avg return, volatility, skewness, kurtosis
   - Max drawdown, annualized Sharpe ratio
3. **Stationarity & ML Readiness** — hasil per koin per timeframe
4. **Rekomendasi untuk ML/Training**

---

### Helper Functions

| Fungsi | Output |
|--------|--------|
| `_max_drawdown(prices)` | Maximum drawdown dari peak (negatif) |
| `_annualized_sharpe(returns, interval)` | Sharpe ratio yang diannualize |

**Periods per year untuk Sharpe:**
```
1h  → 8,760 periods/year
4h  → 2,190 periods/year
1d  →   365 periods/year
```

---

## Cara Penggunaan

```powershell
# Analisis semua koin, semua timeframe
python eda.py

# Hanya timeframe 4h
python eda.py --tf 4h

# Hanya BTC
python eda.py --coin BTC

# Kombinasi
python eda.py --coin ETH --tf 1h
```

---

## Temuan Kunci dari Hasil EDA

Berdasarkan hasil EDA pada dataset proyek ini (1 tahun, 2025-2026):

| Temuan | Implikasi untuk ML |
|--------|-------------------|
| Returns **tidak normal** (fat tails, kurtosis tinggi) | Gunakan robust scaling, bukan MinMax |
| Raw price **non-stationary** | Gunakan relative features (EMA distance, Z-score) |
| Returns **hampir stationary** | Returns & derived features aman sebagai input ML |
| Volume **sangat skewed** | Gunakan `log(volume)` atau `volume_ratio` |
| Korelasi tinggi antar koin | PCA bisa kurangi dimensi; atau train model per-koin |

---

## Alur Eksekusi `run_eda()`

```
untuk setiap interval (1h, 4h, 1d):
    └── untuk setiap koin (BTC, BNB, SOL, XRP, ETH):
            ├── load_data()
            ├── data_quality_report()
            ├── descriptive_stats() → simpan CSV
            ├── stationarity_check()
            ├── plot_price_overview() → PNG
            └── plot_distribution()  → PNG
        └── plot_correlation_matrix()   → PNG (per interval)
        └── plot_multi_coin_comparison() → PNG (per interval)
    └── generate_text_report() → TXT
```

---

## Dependencies

```
pandas, numpy, matplotlib, scipy
```

## Relasi ke Modul Lain

```
eda.py ← get_data.py    (load CSV dari data/raw/)
       ← indicators.py  (SMA50/SMA200 dihitung internal untuk visualisasi)
       → (output informatif, tidak ada data yang dipakai modul lain)
```
