# ACT (Algorithmic Crypto Trading)

![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Vision_ResNet18-red.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine_Learning-orange.svg)

**ACT (Algorithmic Crypto Trading)** adalah sistem *trading bot* cerdas yang sepenuhnya digerakkan oleh **Kecerdasan Buatan (AI)**. Proyek ini menggabungkan kekuatan visual (Deep Learning) untuk membaca bentuk candlestick dan kekuatan logika matematis (Machine Learning) yang dipadukan dengan konsep **Smart Money Concepts (SMC)** untuk memprediksi arah pasar Crypto.

Tujuan utama dari sistem ini adalah menciptakan **"Universal Model"** yang tidak mudah ditipu oleh *noise* pasar dan mampu secara otonom menghasilkan sinyal *BUY* berprobabilitas tinggi yang didukung oleh manajemen risiko yang ketat.

---

## Struktur Proyek & Dokumentasi

Sistem ini dibagi menjadi empat pilar arsitektur utama. Setiap modul memiliki tanggung jawab terpisah dan terdokumentasi dengan sangat rapi. 

Silakan klik tautan di bawah untuk membaca dokumentasi teknis mendalam dari masing-masing modul:

1. **[CORE_ARCHITECTURE.md](docs/CORE_ARCHITECTURE.md)**
   Bagian paling dasar yang menangani penarikan harga asli dari _Exchange_, pemrosesan fitur (indikator teknikal), kalkulasi *Smart Money Concepts* (SMC), dan pelabelan data untuk pelatihan AI.
2. **[DL_VISION_ARCHITECTURE.md](docs/DL_VISION_ARCHITECTURE.md)**
   Infrastruktur *Deep Learning* yang bertugas mengubah data angka menjadi gambar **MTF (Multi-Timeframe)** lalu mengekstrak "Pemahaman Visual" dari gambar tersebut menggunakan model canggih *ResNet18*.
3. **[ML_HYBRID_PIPELINE.md](docs/ML_HYBRID_PIPELINE.md)**
   Otak utama sistem. Bagian ini menjelaskan bagaimana *XGBoost Classifier* dilatih menggunakan kombinasi fitur teknikal dan fitur visual untuk menghasilkan satu *Universal Model* pembuat keputusan.
4. **[EXECUTION_AND_EVALUATION.md](docs/EXECUTION_AND_EVALUATION.md)**
   Sistem pelaksana *Realtime* (Simulator) dan kerangka evaluasi *Compound Dollar* yang menunjukkan bagaimana robot ini mengeksekusi strategi dengan aturan tetap *Stop Loss (SL)* dan *Take Profit (TP)*.

---

## Hasil Pengujian (*Backtesting*) & Performa Model

Model **SMC-Enhanced Universal Model (COMBINED)** telah diuji pada *Unseen Data* (Data Masa Depan: Maret - Juli 2026) di 7 mata uang kripto terbesar.

Berikut adalah parameter manajemen risiko kaku yang diterapkan:

| Parameter Manajemen Risiko | Nilai | Keterangan |
| :--- | :--- | :--- |
| **Threshold Sinyal** | 0.55 | Sangat Yakin |
| **Stop Loss (SL)** | -2.0% | Batas Kerugian Maksimal |
| **Take Profit (TP)** | +3.0% | Target Keuntungan |
| **Strategi Modal** | Compounding | Akumulasi Saldo |

### Komparasi Keuntungan (Gross Profit)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'primaryColor': '#6f42c1', 'primaryTextColor': '#ffffff', 'edgeLabelBackground':'#ffffff', 'tertiaryColor': '#ffffff'}}}%%
gantt
    title Performa Gross Profit Universal Model (Maret - Juli 2026)
    dateFormat  X
    axisFormat %s
    
    section Crypto Asset
    SOL (+44%) :done, sol, 0, 44
    DOGE (+43%) :done, doge, 0, 43
    BNB (+30%) :done, bnb, 0, 30
    ETH (+27%) :done, eth, 0, 27
    BTC (+21%) :done, btc, 0, 21
    XRP (+20%) :done, xrp, 0, 20
    ADA (+9%) :active, ada, 0, 9
```

### Metrik Performa Keseluruhan

| Metrik | Hasil Keseluruhan | Keterangan |
| :--- | :--- | :--- |
| **Total Perdagangan** | 423 Eksekusi | Pada rentang waktu pengujian. |
| **Win Rate** | 49.2% | Sinyal terfilter dengan SL 2% / TP 3%. |
| **Total Gross Profit** | **+194.00%** | Sangat fantastis untuk kurun waktu 4 bulan. |
| **Koin Terbaik** | SOL & DOGE | Model sangat menyukai aset dengan volatilitas tren terarah. |
| **Koin Terburuk** | ADA | Koin berjalan lambat dan menimbulkan banyak *false signals*. |

> **Kesimpulan:** Berkat rasio *Risk:Reward* yang asimetris (SL kecil, TP lebih besar) dipadukan dengan tingkat kemenangan (Win Rate) di atas ~45%, robot secara konsisten mematikan perdagangan yang buruk lebih awal dan menunggangi gelombang perdagangan yang benar.

---

## Alur Kerja Sistem (*Pipeline Workflow*)

```mermaid
graph TD
    A[Mata Uang Kripto API / ccxt] --> B(src/core/get_data.py);
    B --> C(src/core/features.py / smc_liquidity.py);
    C --> D[Data Angka Murni & Fitur SMC];
    C --> E[Konversi Candlestick menjadi Gambar MTF];
    
    E --> F((ResNet18 Feature Extractor));
    F --> G(dl_vision_score);
    
    D --> H{XGBoost Universal Model};
    G --> H;
    
    H -- Sinyal Probabilitas > 0.55 --> I[Eksekusi BUY];
    I --> J{Tunggu Kenaikan 3% atau Turun 2%};
    J -- Kenaikan 3% --> K[Take Profit ];
    J -- Turun 2% --> L[Stop Loss ];
```

---

## Setup & Instalasi Awal

Ikuti panduan berikut untuk menjalankan kecerdasan buatan ini di mesin komputermu sendiri!

### 1. Persyaratan Sistem

| Kebutuhan Sistem | Spesifikasi Minimum / Saran |
| :--- | :--- |
| **Sistem Operasi** | Windows 10/11, Linux, atau macOS |
| **Bahasa Pemrograman** | Python 3.10 atau yang lebih baru |
| **Akselerasi (Opsional)** | GPU NVIDIA (Disarankan RTX 4050+) dengan `CUDA` |

### 2. Kloning dan Konfigurasi Lingkungan (*Environment*)

Buka terminal dan jalankan perintah di bawah secara berurutan:

```bash
# 1. Kloning repositori proyek
git clone https://github.com/Jeremy-Kause/ACT.git
cd ACT

# 2. Buat Python Virtual Environment (Sangat Disarankan)
python -m venv venv

# 3. Aktifkan Virtual Environment
# Untuk Windows:
.\venv\Scripts\activate
# Untuk Linux / Mac:
source venv/bin/activate

# 4. Instal seluruh library yang diperlukan
pip install -r requirements.txt
```

### 3. Menguji *Pipeline* (Alur Eksekusi)

Kamu dapat memeriksa apakah sistem *Realtime Simulation* bekerja dengan sempurna di sistemmu dengan mengeksekusi *script* di bawah:

```bash
python src/scripts/realtime.py
```

Perintah di atas akan secara otomatis memanggil model XGBoost (`.pkl`) dan sistem visi (ResNet) untuk melakukan prediksi terhadap data terkini di memori.

---

<p align="center">
  Dibuat dengan untuk mencetak profit di pasar tak berujung.
</p>
