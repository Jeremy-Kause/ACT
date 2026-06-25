# 🤖 RL Exit (Reinforcement Learning - PPO)

> **Modul Utama:** `rl_exit.py`  
> **Tujuan:** Melatih kecerdasan buatan berbasis *Reinforcement Learning* (menggunakan algoritma PPO dari *Stable-Baselines3*) untuk mengelola penutupan posisi (Exit) secara dinamis.

---

## 📌 1. Deskripsi Singkat
Berbeda dengan `train_exit.py` yang menggunakan Supervised Learning (memprediksi return eksak layaknya peramal), **`rl_exit.py`** mengajarkan model dengan metode *Trial and Error* di dalam lingkungan simulasi (Gym).

Agen RL (AI) akan ditempatkan di masa lalu dan dipaksa untuk membeli koin berdasarkan sinyal dari XGBoost `4H`. Namun yang membuatnya istimewa: agen ini mengawasi *candle* pada *timeframe* **1 Jam (1H)** (*Micro Sniper*). Setiap 1 jam, ia harus memutuskan: *"Apakah saya harus HOLD, atau SELL?"*. Melalui jutaan eksperimen, ia akan mengembangkan insting untuk memotong kerugian lebih awal dan mengunci profit sebelum badai datang.

## 🎮 2. Desain Trading Gym (CryptoExitEnv)
Sistem ini menggunakan standarisasi `Gymnasium` dengan spesifikasi berikut:

* **Observation Space (Mata):** Agen melihat 16 fitur teknikal statis dari *entry* `4H`, persentase profit berjalan (*unrealized PnL*), durasi menahan koin (*time held*), dan rekor profit tertinggi (*max unrealized PnL*) yang pernah dicapainya pada posisi tersebut.
* **Action Space (Tangan):** `0` = HOLD, `1` = SELL.
* **Sistem Wasit (Reward & Penalty):**
  * **Reward Utama:** Saat Agen menekan SELL, ia mendapatkan poin sama dengan persentase Return.
  * **Penalty Keterlambatan (*Time Decay*):** `-0.005` untuk setiap *candle* 1 jam yang ditahan.
  * **Penalty Trailing Stop (Kritis):** Jika ia pernah memegang posisi profit besar (>1.0%) tapi menolak SELL hingga akhirnya terseret menjadi rugi (Loss), ia akan disetrum dengan penalti masif **`-5.0`**. Ini memaksanya membentuk naluri *Trailing Stop* secara natural.
  * **Penalty Hard Stop Loss:** Ekstra `-0.5` jika menyentuh batas rugi mutlak (-1.5 ATR).

## 🚀 3. Cara Penggunaan

### Training 1 Koin (Contoh: BTC)
Jalankan pelatihan sebanyak jumlah langkah (*timesteps*) yang Anda inginkan. Untuk hasil optimal di dunia nyata, direkomendasikan minimal `100000` hingga `500000` langkah.
```powershell
python rl_exit.py --coin BTC --timesteps 100000
```

### Training Universal Model (--combined)
Melatih Agen raksasa di berbagai macam koin sekaligus:
```powershell
python rl_exit.py --combined --timesteps 500000
```

---

## 📈 4. Evaluasi Alpha (RL vs Baseline)
Setelah proses *training* selesai, sistem secara otomatis akan menjalankan simulasi 500 pertempuran ulang (*trades*) dan membandingkan **Rata-rata Profit Agen AI (PPO)** melawan **Aturan Statis Klasik (+2.0 ATR & -1.5 ATR)**.

Kelebihan selisih profit yang dihasilkan oleh AI di atas aturan klasik disebut dengan **Alpha**. Jika Alpha bernilai positif, berarti AI telah menemukan strategi *Exit* dinamis yang terbukti secara matematis lebih cerdas dan adaptif daripada aturan statis manusia.

## 💾 5. Penyimpanan Model & Log
* **Model:** Disimpan di `models/rl/<COIN>_ppo_exit.zip`
* **Log Pembelajaran:** Disimpan di `reports/rl_tensorboard/`. Anda dapat memonitor grafik pembelajarannya secara visual menggunakan TensorBoard:
  ```powershell
  tensorboard --logdir reports/rl_tensorboard/
  ```
