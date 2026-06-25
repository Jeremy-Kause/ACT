# 🕰️ MTF.md — Multi-Timeframe Analysis Architecture Plan

## 🎯 Mengapa Multi-Timeframe (MTF)?
Pasar kripto bergerak dalam siklus layaknya gelombang laut: ombak kecil (1h) berada di atas ombak sedang (4h), yang didorong oleh arus samudra (1d). Menganalisis hanya pada satu *timeframe* (4h) membuat AI buta terhadap gambaran besar (arus samudra) dan lambat merespons detail kecil (ombak kecil).

Dengan MTF, kita menerapkan **"Top-Down Analysis"** kelas institusional:
1. **Melihat Hutan (`1d`)** untuk memastikan kita searah dengan tren makro.
2. **Melihat Pohon (`4h`)** untuk menemukan peluang/setup (*Machine Learning*).
3. **Melihat Daun (`1h`)** untuk eksekusi pelatuk yang presisi (Kapan persisnya masuk/keluar).

---

## 🏗️ Arsitektur 3 Dimensi Waktu

### 🟢 Dimensi 1: `1d` (Harian) — Layer 1: The Gatekeeper
*   **Fungsi**: Market Regime Filter (Satpam Cuaca Pasar).
*   **Tugas**: Mencegah sistem melakukan *trading* melawan arus.
*   **Contoh Indikator**: 
    *   `1d_ADX` > 20 (Pastikan bukan *sideways* mati).
    *   `1d_Close` > `1d_EMA200` (Pastikan cuaca jangka panjang sedang *Bullish*).
*   **Logika Aplikasi**: Jika cuaca `1d` sedang buruk, probabilitas *entry* di `4h` otomatis di-nol-kan. (Hard Filter).

### 🔵 Dimensi 2: `4h` (Swing) — Layer 2: The Setup
*   **Fungsi**: Mesin Pencari Setup Utama (XGBoost).
*   **Tugas**: Mencari kombinasi fitur teknikal terbaik untuk *swing trade*.
*   **Logika Aplikasi**: Ini adalah sistem saat ini (`features.py` & `train_entry.py`). Model mendeteksi *oversold*, divergensi, dan probabilitas pemantulan yang ideal untuk durasi menahan posisi 1-3 hari.

### 🔴 Dimensi 3: `1h` (Intraday) — Layer 3: The Sniper (Exit Management)
*   **Fungsi**: Manajer Risiko & Eksekusi.
*   **Tugas**: Melindungi profit dan meminimalisir kerugian dengan *micromanagement*.
*   **Logika Aplikasi**: 
    *   **Exit**: Saat XGBoost `4h` memutuskan BUY, pengawasan diserahkan ke agen *RL* `1h`. Jika pada perjalanannya *candle* `1h` menunjukkan momentum habis, agen `1h` akan menekan tombol *Take Profit* jauh lebih awal dari *candle* 4 jam.

---

## 🧩 Tantangan Data Engineering & Solusinya (Data Leakage)

**Tantangan Utama**: *Machine Learning* membutuhkan bentuk tabel (baris & kolom) yang simetris, sedangkan dimensi waktunya berbeda:
- 1 hari = 6 baris *candle* `4h`
- 1 *candle* `4h` = 4 baris *candle* `1h`

**Solusi: Shift & Forward Fill (Propagasi ke Depan)**
Kita akan menggunakan teknik penggabungan data berbasis waktu. 
- ⚠️ **Mencegah Data Leakage:** Data `1d` harus digeser (+1 periode) sebelum digabung ke `4h`. AI `4h` pada hari Selasa jam 08:00 **HANYA BOLEH** melihat harga penutupan `1d` dari hari Senin jam 23:59. Jika ia melihat harga Selasa malam, itu adalah kebocoran masa depan!

---

## 📋 MASTER PLAN: IMPLEMENTASI MTF (STEP-BY-STEP)

Untuk menjaga stabilitas proyek, eksekusi akan dibagi menjadi 2 Tahap Independen:

### 🟢 TAHAP 1: The Macro Gatekeeper (Integrasi 1D ke 4H)
**Tujuan:** Memberikan AI Entry (4H) kacamata "Gambaran Besar" (Trend Harian) untuk menolak sinyal palsu saat tren turun.

**Langkah Implementasi Kode:**
1. **`get_data.py`**: Modifikasi fungsi pengunduhan agar men-download data `1d` bersamaan dengan `4h`.
2. **`indicators.py`**: Buat fungsionalitas perhitungan tren makro (misalnya EMA 200 Harian).
3. **`features.py` (CRITICAL)**: Muat data `1d`, terapkan `shift(1)`, dan lakukan `merge` dengan fitur `4h` berdasarkan tanggal.
4. **`train_entry.py`**: Latih ulang (Retrain) model XGBoost agar memahami kolom-kolom indikator `1d` yang baru disuntikkan.
5. **`backtest.py`**: Terapkan logika penyaringan (Hard Filter) sebelum mengeksekusi posisi *buy*.

### 🔴 TAHAP 2: The Micro Sniper (Integrasi 1H untuk RL Exit)
**Tujuan:** Mendorong kecepatan respons agen AI *Reinforcement Learning* kita dari 4 jam menjadi setiap 1 jam untuk menangani volatilitas tajam.

**Langkah Implementasi Kode (Risiko Perombakan Tinggi):**
1. **`get_data.py`**: Unduh histori *timeframe* `1h`.
2. **Pipeline Fitur Baru (`features.py` / khusus)**: Buat pemrosesan `X_train` murni versi `1h` khusus untuk mata Agen Exit.
3. **`rl_exit.py`**: Retrain *Gym Environment* menggunakan basis data `1h`.
4. **`backtest.py` (Perombakan Loop)**: 
   - Ubah siklus jantung mesin dari detak `4h` menjadi detak `1h`.
   - Bot akan memanggil Evaluasi Entry (Model 4H) hanya pada jam 00:00, 04:00, 08:00, dst.
   - Setelah membeli, bot akan memanggil Evaluasi Exit (Model 1H) pada setiap jam (01:00, 02:00, 03:00, dst) untuk mengamankan posisi secepat kilat.

---

## ⚖️ Evaluasi Dampak

| Tahap | Kelebihan (+) | Kekurangan (-) |
|-------|--------------|--------------|
| **Tahap 1 (1D)** | Mencegah *Bull Trap* di Bear Market (Win rate naik drastis). Risiko rusak kode rendah. | Frekuensi sinyal trading mungkin akan lebih sedikit. |
| **Tahap 2 (1H)** | Menurunkan *Drawdown* secara signifikan karena respons Exit 4x lebih cepat. | Meningkatkan kompleksitas mesin simulasi secara drastis (Risiko rusak tinggi). |
