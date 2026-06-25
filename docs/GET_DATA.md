# 📥 GET_DATA.py — Data Fetcher Pipeline

## Tujuan
Mengambil data OHLCV (Open, High, Low, Close, Volume) dari **Binance Public API** untuk 5 koin crypto dalam 3 timeframe berbeda. Dirancang khusus menggunakan endpoint `data-api.binance.vision` yang **tidak diblokir ISP Indonesia** (tanpa VPN).

---

## Konfigurasi Utama

| Parameter | Value | Keterangan |
|-----------|-------|-----------|
| `BASE_URL` | `data-api.binance.vision` | Endpoint publik Binance |
| `SYMBOLS` | BTC, BNB, SOL, XRP, ETH (USDT pair) | 5 koin target |
| `INTERVALS` | `4h`, `1h`, `1d` | 3 timeframe |
| `MAX_CANDLES_PER_REQUEST` | 1000 | Batas API Binance per request |
| `MAX_RETRIES` | 5 | Retry otomatis saat gagal |
| `RETRY_BASE_DELAY` | 2 detik (exponential backoff) | 2, 4, 8, 16, 32 detik |
| `REQUEST_DELAY` | 0.25 detik | Jeda antar request normal |

---

## Struktur Output

```
data/
├── raw/                        ← File CSV per koin per timeframe
│   ├── BTC_4h.csv
│   ├── BTC_1h.csv
│   ├── BTC_1d.csv
│   └── ... (15 file total)
└── parquet/                    ← File Parquet gabungan per timeframe
    ├── all_4h.parquet
    ├── all_1h.parquet
    └── all_1d.parquet
```

### Kolom CSV Output

| Kolom | Tipe | Keterangan |
|-------|------|-----------|
| `open_time` | datetime (UTC) | Waktu buka candle |
| `open` | float | Harga buka |
| `high` | float | Harga tertinggi |
| `low` | float | Harga terendah |
| `close` | float | Harga tutup |
| `volume` | float | Volume koin |
| `close_time` | datetime (UTC) | Waktu tutup candle |
| `quote_volume` | float | Volume dalam USDT |
| `trades` | int | Jumlah transaksi |
| `taker_buy_base` | float | Volume taker buy (koin) |
| `taker_buy_quote` | float | Volume taker buy (USDT) |

---

## Fungsi-Fungsi Utama

### `fetch_klines(symbol, interval, start_time, end_time)`
Mengambil raw candlestick dari Binance API dengan auto-retry.

```python
# Input  : symbol="BTCUSDT", interval="4h", start/end dalam milliseconds
# Output : list of lists (raw API response)
# Error  : RuntimeError jika gagal setelah MAX_RETRIES
```

**Alur retry:**
```
Request → 200 OK → return data
        → 429 (Rate Limit) → tunggu Retry-After header
        → 418 (IP Ban)     → tunggu lama
        → Timeout          → exponential backoff
        → 5xx Server Error → exponential backoff
        → 4xx Client Error → langsung raise (tidak retry)
```

---

### `fetch_all_klines(symbol, interval, start_ms, end_ms)`
Fetch paginated — mengatasi batas 1000 candle per request.

```python
# Contoh: 3 tahun data 4h = ~6.570 candle → butuh 7 request
# Progress ditampilkan per request
# Output: DataFrame OHLCV yang sudah bersih dan di-sort
```

**Alur pagination:**
```
start → fetch 1000 candle → update start ke candle terakhir+1 interval
      → fetch 1000 candle berikutnya → ... → sampai end
```

---

### `validate_data(df, symbol, interval)`
Validasi kualitas data setelah download.

| Cek | Kondisi |
|-----|---------|
| Duplikasi | `open_time` duplikat |
| Gaps | Selisih antar candle > 1.5× interval |
| Harga negatif | `open/high/low/close <= 0` |
| OHLC konsistensi | `high < low`, `high < open`, dll. |
| Zero volume | `volume == 0` |

---

### `download_all(days=1095, skip_existing=False)`
Pipeline utama — download semua symbol × interval.

```python
# Default: 3 tahun (1095 hari) data historis
# skip_existing=True: tidak re-download file yang sudah ada
```

---

### `load_coin_data(coin, interval)` *(Utility)*
Load data satu koin untuk dipakai modul lain.

```python
from get_data import load_coin_data

df = load_coin_data("BTC", "4h")
# → DataFrame dengan kolom OHLCV standar
```

### `load_all_coins(interval)` *(Utility)*
Load semua koin sekaligus.

```python
from get_data import load_all_coins

data = load_all_coins("4h")
btc_df = data["BTC"]
eth_df = data["ETH"]
```

---

## Cara Penggunaan

```powershell
# Download semua data (3 tahun, default)
python get_data.py

# Download 1 tahun terakhir
python get_data.py --days 365

# Skip file yang sudah ada (hanya download yang belum ada)
python get_data.py --skip-existing

# Kombinasi
python get_data.py --days 730 --skip-existing
```

---

## Alur Eksekusi

```
download_all()
    ↓
    untuk setiap SYMBOL × INTERVAL:
        ├── [jika skip_existing & file ada] → validasi saja
        └── fetch_all_klines()
                ↓
                pagination loop (tiap 1000 candle)
                ↓
                konversi ke DataFrame
                ↓
                simpan → data/raw/{COIN}_{INTERVAL}.csv
                ↓
                validate_data() → log warning jika ada issues
    ↓
    _save_combined_parquet()
    → data/parquet/all_{INTERVAL}.parquet
```

---

## Catatan Teknis

> **Kenapa `data-api.binance.vision`?**
> Endpoint `api.binance.com` sering diblokir ISP di Indonesia. Endpoint `data-api.binance.vision` adalah mirror resmi Binance untuk historical data yang tidak memerlukan API key dan tidak diblokir.

> **Interval Milliseconds**
> Binance API menggunakan unix timestamp dalam milidetik. `INTERVAL_MS` dict dipakai untuk konversi dan kalkulasi pagination.

> **Parquet vs CSV**
> CSV disimpan per-file untuk debugging mudah. Parquet gabungan dipakai saat training karena lebih cepat dibaca dan efisien di memori.

---

## Dependencies

```
pandas
requests
pyarrow    ← untuk simpan Parquet
```

---

## Relasi ke Modul Lain

```
get_data.py  →  indicators.py   (menyediakan DataFrame OHLCV)
             →  eda.py          (load_data() serupa get_data)
             →  labeling.py     (load CSV dari data/raw/)
             →  features.py     (akan dipakai di modul berikutnya)
```
