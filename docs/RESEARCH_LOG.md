# Research Log: ACT Project
*Last updated: 27 Juni 2026*

Dokumen ini adalah audit trail historis dari riset dan pengembangan model entry untuk project ACT. Semua angka dan keputusan di bawah ini didasarkan pada eksperimen aktual yang dijalankan dalam *codebase*.

## 1. Ringkasan Eksekutif
Project ACT bertujuan membangun *crypto trading bot* berbasis Machine Learning (XGBoost) untuk memprediksi sinyal entry *swing trading*. Saat ini, model entry telah selesai dilatih, dioptimasi, dan diuji melalui *walk-forward validation* dengan hasil *Expected Value* (EV) yang konsisten positif. Temuan paling krusial adalah bahwa *edge* (keunggulan) model tidak datang dari kondisi *trend-following* konvensional, melainkan dari pola *volatility compression breakout* di kondisi *Bearish* (baik *trending* maupun *choppy*).

## 2. Data Pipeline & Indicators
- **Sumber Data**: Binance (menggunakan `get_data.py`).
- **Timeframe**: 4H (4 Jam).
- **Rentang Historis**: [PERLU VERIFIKASI] (Keseluruhan dataset test set yang digunakan dalam evaluasi walk-forward terakhir melibatkan total 10.775 candle gabungan dari 5 koin).
- **Struktur Data**: OHLCV mentah dan fitur disimpan dalam format Parquet (`data/features/` dll.).
- **Indikator (`indicators.py`)**: Total 18 fitur yang diekstrak:
  - **Trend**: Z-Score 20, EMA (jarak harga ke EMA 20, 50, 200) [PERLU VERIFIKASI detail parameter EMA di code final]. MACD Histogram.
  - **Momentum**: RSI (14), Stochastic (%K, %D), ROC (10).
  - **Volatilitas**: Bollinger Bands Width, Percent B, ATR Ratio (7/14).
  - **Volume**: Volume Ratio (Volume / SMA 20).
  - **Regime**: Choppiness Index, `is_macro_bullish` (berdasarkan EMA 50 > 200 di 1D).
  - **Pattern**: (Divergence telah dihapus di versi final).

## 3. Labeling & Feature Engineering
- **Metode Labeling**: Triple Barrier Method (menghindari *look-ahead bias*).
- **Parameter Barrier**:
  - Take Profit (TP): Entry + `2.0 × ATR`
  - Stop Loss (SL): Entry - `1.5 × ATR`
  - Max Hold (Timeout): `16` candle (≈ 2.7 hari)
- **Chronological Split**: Data dibagi secara kronologis (waktu berurutan) menjadi *Train*, *Validation*, dan *Test* untuk mencegah kebocoran data (*data leakage*). Rasio persentase pasti: [PERLU VERIFIKASI].
- **Fitur yang Di-drop** (Hapus dari `features.py`):
  1. `is_trending`: SHAP=0.0007 (redundan dengan ADX + Choppiness).
  2. `candle_body_ratio`: SHAP=0.0004 (tidak relevan untuk *4H swing*).
  3. `bullish_divergence`: SHAP=0.0000 (tidak berkontribusi sama sekali pada keputusan XGBoost).

## 4. Entry Model — Riwayat Eksperimen
Eksperimen difokuskan pada model XGBoost (dataset *combined* untuk 5 koin: BTC, BNB, SOL, XRP, ETH).

- **Baseline Rule-Based**: Evaluasi awal menunjukkan *rule-based* baseline (Bullish + RSI<45 + ADX>20) menghasilkan **AUC 0.4836** (lebih buruk dari *random coin flip* 0.5156).
- **XGBoost Versi Awal**: Di threshold default (0.50), XGBoost jauh mengungguli baseline dengan **AUC 0.6062**. 
  - Precision: 43.17%, Recall: 58.45%, F1-Score: 49.66%.
- **Analisis Threshold**: Karena sifatnya "High Recall, Low Precision" di 0.50, kami menaikkan threshold ke **0.60**, yang menghasilkan:
  - Precision: 56.36%, Recall: 16.37% (dari 165 sinyal pada test set 1620 candle).
- **Investigasi Hard Filter Choppiness**: 
  - Awalnya diasumsikan model menang karena tren. Namun, analisis menunjukkan 72% dari 165 sinyal di threshold 0.60 berasal dari kondisi *Choppy*, dengan *win rate* 58.8%.
  - *Base rate* kondisi *Bearish Choppy* tanpa filter model adalah 37.8%. XGBoost mengangkat *win rate* ini menjadi 69.4% (Lift +31.7pp).
  - Analisis mekanisme mengungkap bahwa ini **bukan** fenomena *mean-reversion oversold* (0% sinyal menang terjadi di RSI < 40). Melainkan fenomena **Volatility Compression Breakout** (RSI Netral 50-60, Minus DI sangat rendah, ADX lemah, BB Width sangat sempit).
  - **Keputusan**: *Hard filter* `choppiness` dan `macro_bullish` **dinonaktifkan**, karena model terbukti paling kuat justru di kondisi *Bearish Choppy*.
- **Walk-Forward Validation**: 
  - Metodologi: 5-fold *expanding window* (retrain dari *scratch* setiap *fold*, *early stopping* di 20% terakhir *training set*, predik pada masa depan yang tidak pernah dilihat). 
  - Hasil EV: Fold 1 (0 sinyal, *cold-start*), Fold 2 (+0.34), Fold 3 (+0.51), Fold 4 (+0.44), Fold 5 (+0.34). Rata-rata EV: +0.33 ± 0.20.

## 5. Analisis Regime
Breakdown performa diuji melintasi 4 *fold* aktif pada tahapan Walk-Forward:

| Regime Kombinasi | Konsistensi (EV > 0) | Rata-rata Win Rate | Rata-rata EV | StdDev EV |
|---|---|---|---|---|
| **Bearish Trending** | 4 / 4 Fold | 62.2% | +0.68 | 0.14 |
| **Bearish Choppy** | 4 / 4 Fold | 55.8% | +0.45 | 0.26 |
| **Bullish Choppy** | 3 / 4 Fold | 52.1% | +0.32 | 0.67 |
| **Bullish Trending** | 2 / 4 Fold | 47.3% | +0.16 | 0.46 |

- **Feature Importance**: Berdasarkan SHAP value dan analisis per *fold*, `minus_di` dan `bb_width` secara konsisten menjadi penentu keputusan (menduduki top 2 secara konsisten melintasi waktu).
- **Position Sizing**: Belum diimplementasikan dalam kode aktual.

## 6. Konfigurasi Production Saat Ini
Konfigurasi aktual yang berjalan saat ini (cek `backtest.py` dan `openspec/specs/backtest/spec.md`):

| Parameter | Value Aktual Saat Ini | Catatan / Status |
|---|---|---|
| `THRESHOLD` | `0.60` | Prioritas *precision* tinggi. |
| `REQUIRE_MACRO_BULLISH` | `False` (Disabled) | Model justru paling profitable di Bearish. Bisa dinyalakan via CLI `--require-macro-filter`. |
| `MAX_CHOPPINESS` | `100.0` (Disabled) | *Edge* terbaik model ada di *Choppy*. Bisa dinyalakan via CLI `--max-chop`. |
| `Position Sizing` | Statis (Sama semua regime) | Skema *regime-aware sizing* (Bearish=100%, Bullish=50%) masih sebatas usulan, **belum** di-code ke `backtest.py`. |

## 7. Pertanyaan Terbuka & Langkah Selanjutnya
1. **Regime-Aware Position Sizing**: Menerapkan logika alokasi persentase ke kode (`backtest.py`) karena bukti stabilitas yang sangat berbeda antar *regime*.
2. **Uji Walk-Forward Per Koin**: Eksperimen dilakukan pada model *combined*. Perlu verifikasi apakah keunggulan *Bearish Choppy* sama robustnya pada altcoin tinggi volatilitas seperti SOL.
3. **Optimasi Triple Barrier**: Saat ini parameter bersifat statis (TP 2.0 / SL 1.5). Mengingat *edge* terbesar adalah *volatility compression*, ada potensi rasio TP/SL dinamis berbasis ATR dapat meningkatkan *win rate*.
4. **Validasi Sample Size**: Jumlah sinyal di *Bullish Trending* pada *test set* relatif sedikit. Diperlukan monitoring berkala di *live-paper trading* untuk memvalidasi performa sesungguhnya di fase ini.
