# 📊 INDICATORS.py — Technical Indicators Library

## Tujuan
Library berisi **25 fungsi indikator teknikal** dalam 8 kategori. Semua fungsi menerima DataFrame OHLCV dan mengembalikan Series/DataFrame siap pakai sebagai **fitur ML**.

**Input:** `DataFrame(['open', 'high', 'low', 'close', 'volume'])`
**Output:** `pd.Series` atau `pd.DataFrame`

---

## Kategori & Fungsi

### 🔵 Kategori 1 — Trend

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_ema(df, period=20)` | Series | EMA 20/50/200. Crossover = Golden/Death Cross |
| `calculate_sma(df, period=50)` | Series | Rata-rata sederhana, less noisy dari EMA |
| `calculate_adx(df, period=14)` | DataFrame | `plus_di`, `minus_di`, `adx` — kekuatan trend |

```
ADX < 20 → Sideways | ADX > 25 → Trending kuat
```

---

### 🟡 Kategori 2 — Momentum

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_rsi(df, period=14)` | Series | >70 overbought, <30 oversold |
| `calculate_macd(df, 12, 26, 9)` | DataFrame | `macd`, `macd_signal`, `macd_hist` |
| `calculate_stochastic(df)` | DataFrame | `stoch_k`, `stoch_d` — >80 OB, <20 OS |
| `calculate_roc(df, period=10)` | Series | % perubahan harga murni |

---

### 🟠 Kategori 3 — Volatilitas

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_bollinger_bands(df)` | DataFrame | `bb_upper`, `bb_middle`, `bb_lower` |
| `calculate_atr(df, period=14)` | Series | Volatilitas absolut — dasar dynamic SL/TP |
| `calculate_bb_width(df)` | Series | Kecil = squeeze → potensi breakout |

---

### 🟢 Kategori 4 — Volume

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_obv(df)` | Series | Volume kumulatif berdasarkan arah harga |
| `calculate_volume_sma(df, 20)` | Series | Baseline volume "normal" 20 periode |
| `calculate_vwap(df)` | Series | Harga rata-rata berbobot volume |

---

### 🔴 Kategori 5 — Pattern & Struktur

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `detect_swing_points(df, window=5)` | DataFrame | `swing_high`, `swing_low` |
| `calculate_fibonacci_retracement(df)` | dict | Level 0.236, 0.382, 0.5, 0.618, 0.786 |
| `calculate_pivot_points(df)` | DataFrame | `pivot`, `r1`, `s1`, `r2`, `s2` |

---

### 🟣 Kategori 6 — Market Regime / Filter

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_choppiness_index(df)` | Series | >61.8 sideways, <38.2 trending |
| `detect_rsi_divergence(df)` | DataFrame | `bearish_divergence`, `bullish_divergence` |
| `adx_regime_filter(df, threshold=25)` | Series(bool) | True = market sedang trending |

---

### ⚪ Kategori 7 — Statistical

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_zscore(df, period=20)` | Series | Z>+2 OB, Z<-2 OS. Sudah stationary |
| `calculate_keltner_channel(df)` | DataFrame | `kc_upper`, `kc_middle`, `kc_lower` |
| `calculate_percent_b(df)` | Series | 0=lower band, 1=upper band (normalized) |

---

### 🔶 Kategori 8 — Microstructure & ML Features

| Fungsi | Output | Interpretasi |
|--------|--------|-------------|
| `calculate_candle_body_ratio(df)` | Series | ~1.0=Marubozu kuat, ~0.0=Doji/indecision |
| `calculate_ema_distance(df)` | Series | (Close-EMA)/ATR — sudah normalized |
| `calculate_atr_ratio(df, fast=7, slow=14)` | Series | >1 acceleration, <1 deceleration |
| `calculate_volume_ratio(df, period=20)` | Series | Volume/Volume_SMA — >1 di atas rata-rata |

> Semua fitur kategori 8 sudah **stationary & normalized** — langsung siap sebagai input ML.

---

## Fungsi Gabungan

### `calculate_all_indicators(df)` → DataFrame (~40 kolom)

Menjalankan semua 25 indikator sekaligus. Pre-computed values di-reuse untuk efisiensi.

```python
from indicators import calculate_all_indicators
from get_data import load_coin_data

df = load_coin_data("BTC", "4h")
df_feat = calculate_all_indicators(df)
```

---

## Fitur ML: Stationary vs Non-Stationary

| Status | Fitur |
|--------|-------|
| ✅ **Sudah stationary** | `zscore_20`, `percent_b`, `ema_distance_20`, `atr_ratio`, `volume_ratio`, `candle_body_ratio`, `rsi_14`, `stoch_k`, `stoch_d`, `macd_hist` |
| ⚠️ **Non-stationary** (butuh transformasi) | `ema_20/50/200`, `sma_50/200`, `obv`, `vwap` — gunakan sebagai ratio/distance |
| 🔘 **Binary** | `is_trending`, `bearish_divergence`, `bullish_divergence` |

---

## Dependencies

```
pandas, numpy
```

## Relasi ke Modul Lain

```
indicators.py ← get_data.py     (DataFrame OHLCV input)
              → eda.py          (visualisasi indikator)
              → labeling.py     (ATR dipakai untuk barrier)
              → features.py     (sumber utama fitur ML)
```
