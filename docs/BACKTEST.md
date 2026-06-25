# 📈 BACKTEST.md — Dokumentasi Backtesting Engine

> **Modul**: `backtest.py`
> **Fungsi**: Simulasi trading offline (Paper Trading)
> **Tujuan**: Memvalidasi profitabilitas aktual dari model sebelum live trading.

---

## 🎯 Mengapa Backtest Penting?

Metrik Machine Learning murni seperti **F1-Score, Precision, dan ROC-AUC** seringkali **TIDAK berbanding lurus** dengan keuntungan (Profit/Loss). 

Sebuah model dengan Akurasi 40% BISA menguntungkan jika profit dari trade yang menang (TP) jauh lebih besar daripada kerugian dari trade yang kalah (SL). Oleh karena itu, kita membutuhkan simulasi trading sesungguhnya yang memperhitungkan:
1. **Trading Fees** (Biaya transaksi)
2. **Slippage** (Pergeseran harga saat eksekusi)
3. **Take Profit (TP) & Stop Loss (SL)** (Manajemen risiko)
4. **Waktu Penahanan Maksimal (Timeout)** (Menghindari *capital lock*)

---

## ⚙️ Arsitektur Backtester

`backtest.py` berjalan pada level **Layer 2 (Entry) dan Layer 3 (Exit Management)**:

1. **Load Data**: Membaca dataset testing (`X_test`), data asli (`raw data`), dan pre-trained model.
2. **Prediction**: Menghasilkan probabilitas (0.0 - 1.0) untuk setiap *candle* di *test set*.
3. **Simulation Engine (Per-Candle Loop)**:
   - Jika **tidak punya posisi** dan `Probability >= Threshold`: Lakukan **BUY** di harga Penutupan (Close) + Slippage.
   - Tetapkan target **TP** dan **SL** berdasarkan pengali **ATR** (*Average True Range*).
   - Jika **punya posisi**: Cek harga Tertinggi (High) dan Terendah (Low) dari *candle* saat ini.
     - Kena SL? -> **JUAL** (Rugi)
     - Kena TP? -> **JUAL** (Untung)
     - Limit waktu (Timeout) tercapai? -> **JUAL** di harga Penutupan saat ini.
4. **Mark-to-Market**: Menghitung valuasi aset (*Equity*) pada setiap titik waktu untuk grafik.
5. **Kalkulasi Metrik & Pelaporan**: Menghitung Return keseluruhan, persentase keberhasilan (*Win Rate*), *Drawdown*, dan membuat ringkasan komparatif.

---

## 📊 Metrik Utama

Berikut adalah metrik yang dihasilkan untuk mengukur performa strategi:

| Metrik | Deskripsi | Target Ideal |
|--------|-----------|--------------|
| **Total Return** | Keuntungan bersih setelah dikurangi semua *fee* dan *slippage*. | > B&H Return |
| **Buy & Hold (B&H)** | Keuntungan jika kita membeli di hari pertama dan menahan hingga hari terakhir. | - |
| **Alpha** | Selisih antara Total Return strategi dikurangi B&H Return. | Positif (+) |
| **Win Rate** | Persentase trade yang ditutup dengan untung. | > 40-50% |
| **Profit Factor** | Total Profit / Total Rugi. Menunjukkan seberapa efisien strategi. | > 1.2 |
| **Max Drawdown** | Penurunan terdalam dari puncak *Equity*. Mengukur risiko kebangkrutan. | < 20% |
| **Sharpe Ratio** | Mengukur *Return* yang disesuaikan dengan risiko (*Risk-Adjusted Return*). | > 1.0 |

---

## 🛠️ Cara Menggunakan (CLI)

`backtest.py` dirancang sangat fleksibel dengan berbagai *argument*.

### 1. Standar Backtest (Semua Koin)
Mengeksekusi backtest pada seluruh 5 koin dengan model bawaan per-koin dan batasan `threshold` 0.5.
```powershell
python backtest.py
```

### 2. Backtest Spesifik 1 Koin
Fokus simulasi pada satu koin.
```powershell
python backtest.py --coin BTC
```

### 3. Mengubah Sensitivitas (*Threshold*)
*Threshold* tinggi = Sinyal lebih sedikit, tingkat konfidensi lebih tinggi.
*Threshold* rendah = Sinyal banyak, lebih agresif.
```powershell
python backtest.py --threshold 0.45
```

### 4. Menggunakan Model Universal (COMBINED)
Alih-alih menggunakan model spesifik tiap koin, gunakan model tunggal yang dilatih pada semua koin.
```powershell
python backtest.py --combined
```

### 5. Pencarian Threshold Optimal (*Sweep Mode*)
Otomatis menjalankan backtest pada rentang *threshold* (0.30 - 0.60) dan mencari mana yang memberikan profit maksimal.
```powershell
python backtest.py --sweep
python backtest.py --sweep --coin BNB
```

### 6. Modifikasi Asumsi Pasar (Modal, Biaya)
Sesuaikan *Fee* (Binance Spot standar 0.1%), *Slippage*, dan Modal Awal.
```powershell
python backtest.py --capital 5000 --fee 0.05 --slippage 0
```

---

## 📁 Struktur Output

Setiap kali `backtest.py` dijalankan, hasil akan disimpan ke dalam direktori `reports/backtest/`:

```text
reports/backtest/
├── {COIN}_backtest_report.json    # Laporan metrik teknis dalam format terstruktur
└── {COIN}/
    └── {COIN}_backtest.png        # Grafik visual (Equity Curve, Drawdown, PnL Histogram)
```

**Grafik Visual meliputi:**
- **Panel Atas**: Kurva Ekuitas (Warna Biru) vs Buy & Hold (Garis Putus Oranye). Penanda Garis Hijau (Win) dan Merah (Loss).
- **Panel Tengah**: Kurva *Drawdown* untuk melihat periode "menyakitkan" atau masa rugi terus-menerus.
- **Panel Bawah**: Distribusi PnL untuk setiap Trade.

---

## 💡 Troubleshooting & Optimasi

Jika Backtest menghasilkan kerugian (**Return Negatif**):

1. **Jalankan Sweep Mode**: Seringkali `threshold = 0.5` bukan titik optimal. Menurunkan/menaikkan *threshold* bisa mengubah total performa.
2. **Kondisi Pasar (Regime Shift)**: Perhatikan apakah periode test sedang dalam situasi *Bear Market* ekstrem, di mana strategi spesifik *Long-Only* memang sangat sulit untuk untung. Periksa nilai Alpha. Jika B&H adalah -40% dan Strategi -10%, Strategi (Alpha +30%) tetap bekerja dengan sangat baik melindungi modal!
3. **Coba Combined Model**: Model *Combined* sering kali lebih kebal (robust) terhadap keanehan pergerakan satu koin tunggal.
4. **Modifikasi TP/SL**: Secara standar diatur ke TP=2.0x ATR dan SL=1.5x ATR. Jika ingin mengubahnya, edit variabel `TP_MULT` dan `SL_MULT` di skrip `backtest.py`.
