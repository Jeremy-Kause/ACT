# Deep Learning Sequence Modeling Architecture (Phase 1)

## 1. Overview
Dokumen ini menguraikan transisi dari pendekatan Machine Learning tradisional (XGBoost) menuju Model Deep Learning berbasis Sekuensial (LSTM / Time-Series Transformer) untuk menghasilkan sinyal *trading* (Entry). 
Model ini akan memproses data OHLCV mentah (Open, High, Low, Close, Volume) secara sekuensial (berurutan berdasarkan waktu) untuk secara otomatis mengekstraksi fitur temporal dan pola momentum. Model ini akan menggantikan indikator teknikal manual yang sebelumnya kita gunakan pada XGBoost.

## 2. Arsitektur & Tech Stack
- **Framework Utama:** PyTorch (Standar industri untuk Deep Learning di *Quantitative Finance*).
- **Tipe Model:** LSTM (Long Short-Term Memory). Kita akan memulai dengan arsitektur LSTM multi-layer sebagai *baseline* yang solid karena keandalannya menangani data *time-series*, sebelum bereksperimen dengan arsitektur Transformer yang lebih kompleks.
- **Tugas (Task):** Klasifikasi Biner (BUY = 1, HOLD = 0).
- **Target Variabel (Label):** Tetap menggunakan algoritma pelabelan *Triple-Barrier* yang sama seperti pada model ML (memprediksi kenaikan harga yang menyentuh Take Profit sebelum Stop Loss dalam N candle ke depan).

## 3. Data Pipeline & Preprocessing
- **Fitur Input:** `[open, high, low, close, volume]`
- **Scaling (Normalisasi):** Model Deep Learning sangat sensitif terhadap skala. Harga Bitcoin ($60,000) tidak bisa dicampur mentah-mentah dengan harga DOGE ($0.10). Kita akan mengonversi harga mentah menjadi *log-returns* atau persentase perubahan harga (*percentage change*) dari candle pertama dalam suatu *window*.
- **Sliding Window:** Model tidak melihat satu *candle* pada satu waktu, melainkan melihat "jendela waktu" (*lookback window*) sepanjang $W$ candle. Misalnya $W = 60$ (setara dengan 10 hari pada *timeframe* 4 jam). AI akan menggunakan 60 urutan *candle* tersebut untuk menghasilkan 1 prediksi probabilitas.
- **Output:** Probabilitas sinyal BUY (0.0 hingga 1.0).

## 4. Komponen Sistem Baru
Kita akan membangun struktur modul terpisah agar tidak merusak sistem ML XGBoost yang sudah berjalan baik:
1. **`dl_data.py`**: Bertanggung jawab merancang `PyTorch Dataset` dan `DataLoader`. Menangani pembuatan *sliding window*, normalisasi data skala per koin, dan konversi DataFrame menjadi Tensor PyTorch.
2. **`dl_model.py`**: Menyimpan definisi kelas arsitektur *Neural Network* (Lapis LSTM, lapisan *Dense/Linear*, serta *Dropout* untuk mencegah *overfitting*).
3. **`dl_train.py`**: Mengandung *training loop* utama menggunakan *Optimizer AdamW*, fungsi *Loss* BCE (*Binary Cross Entropy*), sistem *Early Stopping*, dan pelacakan metrik validasi.
4. **`dl_backtest.py`** (atau modifikasi `backtest.py` lama): Mesin *inference* yang akan memuat bobot (weights) model `.pth`, menembakkan data *real-time* ke dalamnya untuk menghasilkan prediksi, dan menyimulasikan profitabilitas *trading*.

## 5. Fase Pengembangan (Development Roadmap)
- **Tahap 1:** Persiapan Data Pipeline (Membuat `PyTorch Dataset` dengan *sliding window* dan normalisasi *log-returns*).
- **Tahap 2:** Konstruksi Arsitektur Model (Membangun kelas LSTM di PyTorch).
- **Tahap 3:** Training & Validation (Melatih model di atas gabungan dataset 7 koin sebelum Maret 2026, lalu menyimpan model terbaik).
- **Tahap 4:** Backtesting & Evaluasi (Menguji model pada *bear market* Maret-Juli 2026 dan membandingkan *return* absolutnya dengan model XGBoost lama).

---
*Catatan Arsitek:* Jika model ini terbukti sukses berjalan secara lokal/Colab, pada Fase 2 kita akan membangun integrasi untuk Opsi B (Vision/CNN) sebagai model pendamping.
