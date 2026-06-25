# Evaluasi Strategi Crypto AI

Dokumen ini berisi pencatatan hasil pengujian berbagai arsitektur filter dan aturan *trading* yang telah diujikan pada mesin simulasi. Dokumen ini bertujuan untuk membandingkan mana strategi yang paling logis dan efisien.

## 1. Perbandingan Filter Makro (Gatekeeper)
Pengujian dilakukan pada dataset uji coba (Januari 2026 - Juni 2026), di mana pasar kripto mengalami tren turun yang brutal (*Bear Market*), dengan rata-rata kerugian *Buy & Hold* mencapai -40%.

| Parameter | EMA 200 Harian (Ketat) | EMA 50 Harian (Moderat) | Kesimpulan Evaluasi |
| :--- | :--- | :--- | :--- |
| **Sifat Filter** | Sangat lambat, mengunci total transaksi. | Lebih lincah, membolehkan *bounce trading*. | EMA 200 terlalu aman hingga tidak produktif. EMA 50 lebih realistis untuk *swing trading*. |
| **Frekuensi Transaksi** | Sangat jarang (Total ~10 trades) | Cukup aktif (Rata-rata 20-30 trades/koin) | AI butuh frekuensi agar tidak membuang modal (waktu). EMA 50 memenangkan aspek ini. |
| **Perlindungan Modal** | Sangat Kuat (Rugi hanya -2.5%) | Lemah (Rugi -10% s.d -28%) | EMA 50 mengungkap fakta bahwa AI tidak bisa keluar pasar dengan cepat saat harga berbalik turun. |
| **Keputusan** | ❌ **DITOLAK** | ✅ **DITERIMA** | Kita menggunakan EMA 50 Harian. Walaupun proteksi melemah, ia membolehkan sistem bekerja secara aktif. Kelemahannya akan ditutupi oleh AI *Exit* yang cerdas. |

---

## 2. Poin Evaluasi Kritis Saat Ini
Dari perbandingan di atas, kita menemukan satu **kelemahan mematikan** dalam sistem:
* **Entry sudah cukup pintar, tapi Exit terlalu kaku.** 
* Saat kita menggunakan EMA 50, AI berhasil mendeteksi "pantulan harga" di tengah tren turun dan menekan tombol BUY. 
* Sayangnya, karena aturan *Exit* menggunakan jarak statis `(Take Profit 2x ATR dan Stop Loss 1.5x ATR)` pada *timeframe* 4 Jam yang lambat, harga yang memantul naik seringkali langsung anjlok kembali sebelum menyentuh *Take Profit*. 
* Akibatnya, AI justru terseret turun dan dipaksa memotong kerugian (*Stop Loss*).

---

## 3. Hasil Evaluasi & Keputusan Akhir (Tahap Exit)

Kita telah menguji opsi untuk menggeser beban logika *Exit* statis manusia ke AI dinamis 1H (*Micro Sniper*). Berikut adalah hasil pelatihan dengan 50,000 *timesteps* untuk BTC:

| Parameter | Static Exit (Aturan 4 Jam) | RL Agent (Micro Sniper 1 Jam) | Kesimpulan Evaluasi |
| :--- | :--- | :--- | :--- |
| **Rata-rata Profit (Mean PnL)** | +0.43% per *trade* | **+0.90% per *trade*** | RL Agent menghasilkan profit 2x lipat lebih besar. |
| **Winrate** | **65.0%** | 57.8% | RL Agent sedikit lebih sering rugi secara jumlah (karena berani agresif *cut loss* mikro) namun menutupi kerugian itu dengan *profit* yang maksimal di *trade* lainnya. |
| **Kecepatan Reaksi** | Lambat (Menunggu Lilin 4H Tutup) | **Lincah (Setiap 1 Jam)** | Mengubah *environment* ke skala 1 Jam adalah ide yang brilian untuk merealisasikan *profit* jangka pendek. |
| **Naluri Trailing Stop** | Tidak Ada | **Terbentuk Natural** | Penalti berat (-5.0) atas keserakahan (*unrealized PnL* besar berujung *loss*) terbukti sukses melatih AI untuk memotong posisi pada waktu yang tepat. |
| **Keputusan** | ❌ **DITOLAK** | ✅ **DITERIMA** | *Micro Sniper 1H* dengan PPO terbukti jauh melampaui aturan statis tradisional. |

---

## 4. Konklusi Arsitektur Akhir (Siap Deployment)
Berdasarkan seluruh evaluasi di atas, arsitektur *Trading Engine* kita telah dikunci:
1. **[x] Lapis 1 (Gatekeeper):** Filter Makro menggunakan EMA 50 Harian.
2. **[x] Lapis 2 (Entry Model):** XGBoost pada grafik 4 Jam (Swing).
3. **[x] Lapis 3 (Exit Model):** RL Agent PPO pada grafik 1 Jam (Micro Sniper) dengan Penalti Trailing Stop.

Evaluasi fase riset selesai. Sistem ini sudah siap untuk diangkat ke tahap integrasi *real-time* dengan bursa (*Exchange*).
