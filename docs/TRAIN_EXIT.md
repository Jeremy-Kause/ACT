# 📉 Train Exit (XGBoost Regressor)

> **Modul Utama:** `train_exit.py`  
> **Tujuan:** Melatih model Machine Learning (XGBoost Regressor) untuk memprediksi *Expected Return* (persentase profit/loss) sebagai sistem Take Profit dan Stop Loss dinamis.

---

## 📌 1. Deskripsi Singkat
Berbeda dengan model *Entry* (`train_entry.py`) yang merupakan model Klasifikasi biner untuk menjawab pertanyaan *"Apakah saya harus BUY sekarang?"*, model *Exit* bertindak sebagai manajer risiko pasca-entry. 

Model ini dilatih menggunakan **XGBoost Regressor** untuk memprediksi persis berapa persentase keuntungan yang bisa didapatkan jika sistem masuk ke sebuah perdagangan di posisi saat itu, berdasarkan simulasi batas *Triple Barrier Method*.

## 🧠 2. Konsep Exit Dinamis (Layer 3)
Saat diimplementasikan pada bot *trading live*, model ini akan dievaluasi ulang pada setiap penutupan *candle* selama bot menahan posisi (HOLD). 
* Jika prediksi regresi menunjukkan **angka yang tinggi** (positif kuat), bot akan membiarkan posisi terbuka agar profit maksimal (menahan tren).
* Jika prediksi tiba-tiba turun menjadi **angka negatif** (misal < -0.5%), bot akan memotong posisi (Exit) lebih awal sebelum harga menyentuh batas aman Stop Loss statis di bawah.

## ⚙️ 3. Pipeline Pemrosesan Data
1. **Load Features:** Memuat metrik stasioner dari `features.parquet`.
2. **Compute Target Regresi:** Memuat `labeled.csv` (hasil dari `labeling.py`). Mengidentifikasi harga akhir (*exit price*) untuk setiap *candle* bila menyentuh *Upper Barrier*, *Lower Barrier*, atau limit waktu.
3. **Merge Data:** Menyatukan fitur dengan target aktual (`target_return_pct`).
4. **Model Tuning:** Secara opsional mensimulasikan ruang pencarian *hyperparameter* (Optuna) untuk meminimalkan *Root Mean Squared Error* (RMSE).
5. **Training:** Melatih XGBRegressor dengan sistem *Early Stopping* untuk mencegah *overfitting* pada *validation set*.
6. **Evaluasi & Analisis:** Menghitung MAE, RMSE, R2, serta menghitung bobot tiap fitur (Feature Importance bawaan XGBoost).
7. **Save Model & Laporan:** Menyimpan model (`.pkl`), log detail hiperparameter (`.json`), dan grafik diagram metrik kepentingan fitur (`.png`) di dalam folder `models/` dan `reports/training_exit/`.

## 🛠️ 4. Hyperparameter Tuning (Optuna)
Modul ini terintegrasi penuh dengan **Optuna** untuk pencarian parameter secara otomatis. Ruang pencariannya (`OPTUNA_SEARCH_SPACE`) dikonfigurasi cukup agresif (seperti `reg_lambda` tinggi dan *tree depth* yang dibatasi) untuk mengatasi tingginya tingkat *noise* dalam pasar finansial.

## 🚀 5. Cara Penggunaan

### Training Dasar (Semua Koin)
Melatih model regresi secara bergantian per koin menggunakan hiperparameter default:
```powershell
python train_exit.py
```

### Training Model Gabungan (--combined)
Menyatukan kelima dataset koin (BTC, BNB, SOL, XRP, ETH) dan melatih 1 model universal yang mempelajari karakteristik kelimanya secara bersamaan:
```powershell
python train_exit.py --combined
```

### Training dengan Optuna Tuning
Memerintahkan Optuna untuk mencari hiperparameter terbaik (minimasi RMSE) sebelum melakukan pelatihan. Berlaku untuk per koin maupun `--combined`:
```powershell
python train_exit.py --combined --tune --trials 50
```

### Training Khusus Satu Koin
Jika hanya ingin memperbarui model untuk *crypto* tertentu:
```powershell
python train_exit.py --coin BTC --tune --trials 50
```

---

## 📊 6. Metrik Evaluasi & Laporan Otomatis
Setelah pelatih selesai, skrip otomatis memproduksi dan menyimpan file di `reports/training_exit/`:

* **JSON Report (`_exit_report.json`):** Berisi rekam jejak parameter Optuna, tingkat performa di *Test Set*, dan tabel *feature importance*.
* **Feature Importance Chart (`_exit_importance.png`):** Grafik bar visual untuk melihat indikator teknikal mana yang mendikte kuat atau lemahnya pergerakan tren *Take Profit* vs *Stop Loss*.
* **MAE (Mean Absolute Error):** Rata-rata seberapa meleset persentase prediksi model dari return aktual di dunia nyata.
* **RMSE (Root Mean Squared Error):** Metrik penalti bagi *error* yang besar (sangat krusial untuk regresi finansial).
* **R2 Score:** *Coefficient of determination*. Pada pasar spot *crypto* bising tanpa perataan (smoothing), nilai sedikit di bawah 0 wajar karena menandakan volatilitas ekstrem. Model tetap mempelajari arah dan momentum (*trend direction*).
