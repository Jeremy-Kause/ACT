# 🏷️ LABELING.py — Triple Barrier Labeling

## Tujuan
Membuat label training untuk model entry signal menggunakan **Triple Barrier Method** — standar industri untuk financial machine learning (Lopez de Prado, *"Advances in Financial ML"*).

**Fokus:** 4h timeframe, spot trading, BUY-only (2 kelas: BUY / HOLD).

---

## Metode: Triple Barrier

Dari setiap candle potensial entry `i`, dibuat 3 barrier:

```
Harga
  │         ╔══ Upper Barrier (Take Profit) = close[i] + 2.0 × ATR₁₄
  │        /║
  │       / ║
  │──────●──║──────────────────────────────── Time Barrier = i + 16 candle
  │       \ ║
  │        \║
  │         ╚══ Lower Barrier (Stop Loss) = close[i] - 1.5 × ATR₁₄
  t        t+16
```

**Barrier mana yang kena PERTAMA menentukan label:**

| Barrier Pertama | Label | Makna |
|----------------|-------|-------|
| **Upper** (TP hit) | `1` — BUY | Harga naik profit confirmed |
| **Lower** (SL hit) | `0` — HOLD | Harga turun, stop loss kena |
| **Time** (timeout) | `0` — HOLD | Tidak ada pergerakan signifikan |

---

## Parameter Default

| Parameter | Nilai | Keterangan |
|-----------|-------|-----------|
| `TP_MULT` | `2.0` | Take Profit = entry + 2.0 × ATR₁₄ |
| `SL_MULT` | `1.0` | Stop Loss = entry − 1.0 × ATR₁₄ |
| `MAX_HOLD` | `20 candle` | = 80 jam = ~3.3 hari kalender |
| `ATR_PERIOD` | `14` | ATR Wilder's smoothing periode 14 |

**Risk:Reward ratio implisit = 1 : 2** (SL 1.0 ATR vs TP 2.0 ATR)

> **Rationale Parameter Baru:** Berdasarkan pengujian 6 konfigurasi, SL 1.0 dan MAX_HOLD 20 menghasilkan expected value (EV) yang positif (+0.37 ATR), rasio BUY% yang seimbang (31%), dan timeout minimal (5%).

---

## Hasil Labeling (Actual Output)

*(Catatan: Angka di bawah ini adalah sampel lama. Setelah re-run dengan parameter baru SL=1.0 & MH=20, rata-rata BUY% akan menjadi ~31%, Lower% ~63%, dan Time% ~5%.)*

| Koin | Total | BUY (1) | HOLD (0) | BUY% | Upper% | Lower% | Time% |
|------|-------|---------|---------|------|--------|--------|-------|
| BTC | 2,174 | 762 | 1,412 | 35.1% | 35.1% | 50.4% | 14.6% |
| BNB | 2,174 | 865 | 1,309 | 39.8% | 39.8% | 47.4% | 12.8% |
| SOL | 2,174 | 800 | 1,374 | 36.8% | 36.8% | 52.2% | 11.0% |
| XRP | 2,174 | 743 | 1,431 | 34.2% | 34.2% | 51.8% | 14.0% |
| ETH | 2,174 | 806 | 1,368 | 37.1% | 37.1% | 49.9% | 13.0% |

> **Interpretasi:** BUY% 34–40% → distribusi label bagus, tidak terlalu imbalanced.
> Mayoritas HOLD karena SL kena (50%), bukan timeout — market ini volatile.

---

## Struktur Output

### Folder
```
data/labeled/
├── BTC_4h_labeled.csv
├── BNB_4h_labeled.csv
├── SOL_4h_labeled.csv
├── XRP_4h_labeled.csv
├── ETH_4h_labeled.csv
└── labeling_report.txt
```

### Kolom CSV Output

| Kolom | Tipe | Keterangan |
|-------|------|-----------|
| *(kolom OHLCV asli)* | — | Semua kolom dari raw CSV |
| `atr_14` | float | Nilai ATR₁₄ saat entry |
| `tp_price` | float | Harga target Take Profit |
| `sl_price` | float | Harga target Stop Loss |
| `barrier_touched` | str | `'upper'` / `'lower'` / `'time'` |
| `candles_to_exit` | int | Berapa candle sampai exit terjadi |
| `label` | int | `1` (BUY) atau `0` (HOLD) |

---

## Fungsi-Fungsi Utama

### `_compute_atr(df, period=14)` → Series
ATR dengan Wilder's EWM smoothing (alpha = 1/period). Digunakan sebagai basis dynamic barrier.

### `apply_triple_barrier(df, tp_mult, sl_mult, max_hold, atr_period)` → DataFrame
Fungsi inti labeling. Untuk tiap candle `i`:
1. Hitung ATR[i] → tentukan TP & SL
2. Scan candle `i+1` sampai `i+max_hold`
3. Cek `high >= TP` (upper hit) atau `low <= SL` (lower hit)
4. **Edge case:** Jika kedua barrier kena dalam satu candle (gap/spike) → gunakan **open-distance heuristic**: bandingkan jarak open candle ke TP vs SL, barrier yang lebih dekat ke open dianggap kena duluan. Tie-break ke lower (konservatif).
5. **Simultaneous hit logging:** Jumlah dan resolusi simultaneous hit di-print sebagai summary setelah labeling selesai.

**Drop rows:** Baris dengan ATR NaN (awal data, periode warmup) dan baris tanpa cukup candle ke depan (akhir data, `n - max_hold` terakhir).

### `print_label_stats(df_labeled, coin)`
Cetak statistik lengkap ke console:
- Label distribution & imbalance ratio
- Barrier breakdown (upper/lower/time %)
- Exit timing (avg candles to exit per kelas)
- Barrier levels rata-rata (ATR, TP, SL)

### `generate_summary_report(all_stats, out_dir)`
Buat tabel ringkasan semua koin dan simpan ke `labeling_report.txt`.

### `_check_timestamp_continuity(df, expected_interval="4h")`
Validasi continuity timestamp. Cetak warning jika ada gap candle (exchange downtime), tapi tidak menghentikan eksekusi.

### `run_labeling(coins, preview, tp_mult, sl_mult, max_hold)`
Pipeline utama. Jalankan labeling untuk semua/satu koin. Termasuk timestamp continuity check sebelum labeling.

---

## Utility untuk Modul Lain

### `load_labeled_data(coin, interval="4h")` → DataFrame
```python
from labeling import load_labeled_data

df = load_labeled_data("BTC")
X = df[feature_columns]
y = df["label"]
```

### `get_class_weights(coin, interval="4h")` → dict
Hitung `scale_pos_weight` untuk XGBoost (handle class imbalance).

```python
from labeling import get_class_weights

weights = get_class_weights("BTC")
# → {"scale_pos_weight": 1.85, "n_buy": 762, "n_hold": 1412, ...}

model = XGBClassifier(scale_pos_weight=weights["scale_pos_weight"])
```

**Formula:** `scale_pos_weight = n_hold / n_buy`

---

## Cara Penggunaan

```powershell
# Semua koin (simpan ke data/labeled/)
python labeling.py

# Hanya BTC
python labeling.py --coin BTC

# Preview statistik saja (tidak simpan)
python labeling.py --preview

# Custom parameter
python labeling.py --tp 2.5 --sl 1.0 --max-hold 20

# Kombinasi
python labeling.py --coin ETH --preview --tp 2.0 --sl 1.5
```

---

## Catatan Penting untuk Training

> [!WARNING]
> **Jangan gunakan random split!** Data time series harus di-split secara kronologis. Gunakan `TimeSeriesSplit` atau Walk-Forward Validation untuk menghindari data leakage.

> [!NOTE]
> **Class Imbalance:** Gunakan `scale_pos_weight = n_hold / n_buy` di XGBoost. Untuk dataset ini, nilainya sekitar 1.5–1.9 — masih tergolong ringan.

> [!TIP]
> **Warmup period:** ATR butuh 14+ candle untuk stabil. Baris pertama ±14 candle otomatis di-drop karena ATR NaN.

---

## Alur Eksekusi `run_labeling()`

```
untuk setiap koin:
    ├── load CSV dari data/raw/{COIN}_4h.csv
    ├── _check_timestamp_continuity()  ← validasi gap candle
    ├── apply_triple_barrier()
    │       ├── _compute_atr()
    │       ├── scan tiap candle i → barrier detection
    │       └── log simultaneous hit summary
    ├── print_label_stats()
    └── simpan ke data/labeled/{COIN}_4h_labeled.csv
└── generate_summary_report() → labeling_report.txt
```

---

## Dependencies

```
pandas, numpy
```

## Relasi ke Modul Lain

```
labeling.py ← get_data.py     (load CSV dari data/raw/)
            → features.py     (load_labeled_data() untuk ambil label)
            → train_entry.py  (get_class_weights() untuk XGBoost)
```
