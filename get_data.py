"""
================================================================================
CRYPTO AI - DATA FETCHER (Binance Public API)
================================================================================
Mengambil data OHLCV dari Binance melalui endpoint data-api.binance.vision
yang TIDAK di-block ISP Indonesia (tanpa perlu VPN/proxy).

Coins   : BTC, BNB, SOL, XRP, ETH  (pair USDT)
Timeframe: 4h, 1h, 1d              (untuk swing trading)

Fitur:
- Auto-pagination untuk data lebih dari 1000 candle
- Rate limit handling dengan retry + exponential backoff
- Progress tracking per-symbol per-timeframe
- Simpan ke CSV (per file) dan Parquet (gabungan)
- Resume download: skip file yang sudah ada (optional)
- Validasi data: cek gaps, duplicates, dan anomali

Usage:
    python get_data.py                    # Download semua (default 3 tahun)
    python get_data.py --days 365         # Download 1 tahun terakhir
    python get_data.py --skip-existing    # Skip file yang sudah ada
================================================================================
"""

import os
import time
import argparse
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

# ============================================================================
# KONFIGURASI
# ============================================================================

# Endpoint publik Binance — TIDAK di-block di Indonesia
# Khusus untuk market data (tidak perlu API key)
BASE_URL = "https://data-api.binance.vision"
KLINES_ENDPOINT = f"{BASE_URL}/api/v3/klines"

# Daftar koin dan timeframe
SYMBOLS = ["BTCUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ETHUSDT", "ADAUSDT", "DOGEUSDT"]
INTERVALS = ["4h", "1h", "1d"]

# Batas per request (max Binance = 1000)
MAX_CANDLES_PER_REQUEST = 1000

# Retry & rate limit
MAX_RETRIES = 5
RETRY_BASE_DELAY = 2  # detik (exponential backoff: 2, 4, 8, 16, 32)
REQUEST_DELAY = 0.25   # jeda antar request normal (detik)

# Direktori output
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"

# Mapping interval ke milidetik
INTERVAL_MS = {
    "1m":  60_000,
    "3m":  180_000,
    "5m":  300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h":  3_600_000,
    "2h":  7_200_000,
    "4h":  14_400_000,
    "6h":  21_600_000,
    "8h":  28_800_000,
    "12h": 43_200_000,
    "1d":  86_400_000,
    "3d":  259_200_000,
    "1w":  604_800_000,
}

# Kolom output DataFrame
OHLCV_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore"
]

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-5s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ============================================================================
# FUNGSI UTAMA
# ============================================================================

def fetch_klines(symbol: str, interval: str,
                 start_time: int, end_time: int) -> list:
    """
    Ambil klines (candlestick) dari Binance API.
    Mengembalikan list of lists (raw API response).

    Parameter start_time dan end_time dalam milidetik (epoch ms).
    Auto-retry dengan exponential backoff jika gagal.
    """
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": start_time,
        "endTime": end_time,
        "limit": MAX_CANDLES_PER_REQUEST,
    }

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(KLINES_ENDPOINT, params=params, timeout=30)

            # Rate limit handling
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 60))
                log.warning(f"Rate limited! Waiting {retry_after}s...")
                time.sleep(retry_after)
                continue

            # IP ban (sangat jarang)
            if resp.status_code == 418:
                ban_until = int(resp.headers.get("Retry-After", 300))
                log.error(f"IP banned! Waiting {ban_until}s...")
                time.sleep(ban_until)
                continue

            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.Timeout:
            delay = RETRY_BASE_DELAY ** attempt
            log.warning(f"Timeout (attempt {attempt}/{MAX_RETRIES}), retry in {delay}s...")
            time.sleep(delay)

        except requests.exceptions.ConnectionError:
            delay = RETRY_BASE_DELAY ** attempt
            log.warning(f"Connection error (attempt {attempt}/{MAX_RETRIES}), retry in {delay}s...")
            time.sleep(delay)

        except requests.exceptions.HTTPError as e:
            log.error(f"HTTP error {resp.status_code}: {resp.text}")
            if resp.status_code >= 500:
                delay = RETRY_BASE_DELAY ** attempt
                log.warning(f"Server error, retry in {delay}s...")
                time.sleep(delay)
            else:
                raise  # Client error (4xx selain 429/418) → langsung gagal

    raise RuntimeError(
        f"Failed to fetch {symbol} {interval} after {MAX_RETRIES} retries"
    )


def fetch_all_klines(symbol: str, interval: str,
                     start_ms: int, end_ms: int) -> pd.DataFrame:
    """
    Fetch klines secara paginated (karena API max 1000 candle per request).
    Mengembalikan DataFrame OHLCV yang sudah bersih.
    """
    interval_ms = INTERVAL_MS[interval]
    all_data = []
    current_start = start_ms

    # Hitung estimasi total request
    total_candles_est = (end_ms - start_ms) / interval_ms
    total_requests_est = max(1, int(total_candles_est / MAX_CANDLES_PER_REQUEST) + 1)
    request_count = 0

    while current_start < end_ms:
        data = fetch_klines(symbol, interval, current_start, end_ms)

        if not data:
            break

        all_data.extend(data)
        request_count += 1

        # Update start ke candle terakhir + 1 interval (hindari duplikasi)
        last_open_time = data[-1][0]
        current_start = last_open_time + interval_ms

        # Progress
        progress = min(100, (request_count / total_requests_est) * 100)
        log.info(
            f"  {symbol} {interval} │ "
            f"Request {request_count}/{total_requests_est} │ "
            f"{len(all_data):,} candles │ "
            f"{progress:.0f}%"
        )

        # Jeda antar request (respect rate limit)
        time.sleep(REQUEST_DELAY)

        # Stop jika data yang dikembalikan kurang dari limit (sudah habis)
        if len(data) < MAX_CANDLES_PER_REQUEST:
            break

    if not all_data:
        log.warning(f"No data returned for {symbol} {interval}")
        return pd.DataFrame()

    # Konversi ke DataFrame
    df = pd.DataFrame(all_data, columns=OHLCV_COLUMNS)

    # Cast tipe data
    numeric_cols = ["open", "high", "low", "close", "volume",
                    "quote_volume", "taker_buy_base", "taker_buy_quote"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["trades"] = df["trades"].astype(int)

    # Konversi timestamp ke datetime
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)

    # Drop kolom tidak berguna
    df.drop(columns=["ignore"], inplace=True)

    # Hapus duplikasi (bisa terjadi di boundary pagination)
    df.drop_duplicates(subset=["open_time"], keep="first", inplace=True)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


# ============================================================================
# VALIDASI DATA
# ============================================================================

def validate_data(df: pd.DataFrame, symbol: str, interval: str) -> dict:
    """
    Validasi kualitas data yang sudah didownload.
    Mengembalikan dict berisi ringkasan validasi.
    """
    report = {
        "symbol": symbol,
        "interval": interval,
        "total_rows": len(df),
        "issues": [],
    }

    if df.empty:
        report["issues"].append("DataFrame kosong!")
        return report

    # 1. Cek duplikasi
    dupes = df["open_time"].duplicated().sum()
    if dupes > 0:
        report["issues"].append(f"{dupes} baris duplikat ditemukan")

    # 2. Cek gaps (missing candles)
    interval_td = pd.Timedelta(milliseconds=INTERVAL_MS[interval])
    time_diffs = df["open_time"].diff().dropna()
    gaps = time_diffs[time_diffs > interval_td * 1.5]
    if len(gaps) > 0:
        report["issues"].append(f"{len(gaps)} gaps ditemukan dalam data")
        report["gap_details"] = [
            {
                "index": idx,
                "from": str(df.loc[idx - 1, "open_time"]),
                "to": str(df.loc[idx, "open_time"]),
                "missing_candles": int(time_diffs[idx] / interval_td) - 1,
            }
            for idx in gaps.index[:5]  # Tampilkan max 5 gap
        ]

    # 3. Cek data anomali (harga negatif atau nol)
    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        invalid = (df[col] <= 0).sum()
        if invalid > 0:
            report["issues"].append(f"{invalid} baris dengan {col} <= 0")

    # 4. Cek OHLC consistency (high >= low, high >= open/close)
    ohlc_invalid = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) |
        (df["high"] < df["close"]) |
        (df["low"] > df["open"]) |
        (df["low"] > df["close"])
    ).sum()
    if ohlc_invalid > 0:
        report["issues"].append(f"{ohlc_invalid} baris dengan OHLC tidak konsisten")

    # 5. Cek volume nol
    zero_vol = (df["volume"] == 0).sum()
    if zero_vol > 0:
        pct = (zero_vol / len(df)) * 100
        report["issues"].append(f"{zero_vol} baris ({pct:.1f}%) volume = 0")

    # Ringkasan
    report["date_range"] = f"{df['open_time'].iloc[0]} → {df['open_time'].iloc[-1]}"
    report["status"] = "✅ CLEAN" if not report["issues"] else "⚠️ ISSUES FOUND"

    return report


# ============================================================================
# PIPELINE UTAMA
# ============================================================================

def download_all(days: int = 1095, skip_existing: bool = False):
    """
    Download data untuk semua symbol dan interval.

    Args:
        days: Jumlah hari data ke belakang (default: 1095 = 3 tahun)
        skip_existing: Jika True, skip download jika file CSV sudah ada
    """
    # Buat direktori output
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Hitung range waktu
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)

    log.info("=" * 65)
    log.info("CRYPTO AI — DATA DOWNLOADER")
    log.info("=" * 65)
    log.info(f"Endpoint  : {BASE_URL}")
    log.info(f"Symbols   : {', '.join(SYMBOLS)}")
    log.info(f"Intervals : {', '.join(INTERVALS)}")
    log.info(f"Range     : {start_dt.strftime('%Y-%m-%d')} → {end_dt.strftime('%Y-%m-%d')} ({days} days)")
    log.info(f"Output    : {RAW_DIR.absolute()}")
    log.info("=" * 65)

    all_reports = []
    total_tasks = len(SYMBOLS) * len(INTERVALS)
    task_num = 0

    for symbol in SYMBOLS:
        for interval in INTERVALS:
            task_num += 1
            coin = symbol.replace("USDT", "")
            filename = f"{coin}_{interval}.csv"
            filepath = RAW_DIR / filename

            log.info(f"\n[{task_num}/{total_tasks}] ▶ {symbol} — {interval}")

            # Skip jika sudah ada
            if skip_existing and filepath.exists():
                log.info(f"  ⏭ File sudah ada: {filename}, skip.")
                # Load existing untuk report
                df = pd.read_csv(filepath, parse_dates=["open_time", "close_time"])
                report = validate_data(df, symbol, interval)
                all_reports.append(report)
                continue

            # Download
            try:
                df = fetch_all_klines(symbol, interval, start_ms, end_ms)
            except RuntimeError as e:
                log.error(f"  ✗ GAGAL: {e}")
                all_reports.append({
                    "symbol": symbol, "interval": interval,
                    "status": "❌ FAILED", "issues": [str(e)]
                })
                continue

            if df.empty:
                log.warning(f"  ⚠ Tidak ada data untuk {symbol} {interval}")
                continue

            # Simpan CSV
            df.to_csv(filepath, index=False)
            log.info(f"  ✓ Saved: {filename} ({len(df):,} rows)")

            # Validasi
            report = validate_data(df, symbol, interval)
            all_reports.append(report)

            if report["issues"]:
                for issue in report["issues"]:
                    log.warning(f"  ⚠ {issue}")
            else:
                log.info(f"  ✅ Data bersih")

    # ========================================================================
    # Ringkasan akhir
    # ========================================================================
    log.info("\n" + "=" * 65)
    log.info("RINGKASAN DOWNLOAD")
    log.info("=" * 65)

    for r in all_reports:
        status = r.get("status", "?")
        total = r.get("total_rows", 0)
        date_range = r.get("date_range", "-")
        log.info(
            f"  {r['symbol']:10s} {r['interval']:4s} │ "
            f"{total:>7,} rows │ {status} │ {date_range}"
        )

    # Simpan semua ke Parquet gabungan (opsional)
    _save_combined_parquet()

    log.info("\n✅ Selesai!")


def _save_combined_parquet() -> None:
    """
    Gabungkan semua CSV menjadi satu file Parquet per-interval
    untuk akses cepat saat training.
    """
    parquet_dir = DATA_DIR / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    for interval in INTERVALS:
        frames = []
        for symbol in SYMBOLS:
            coin = symbol.replace("USDT", "")
            csv_path = RAW_DIR / f"{coin}_{interval}.csv"
            if csv_path.exists():
                df = pd.read_csv(csv_path, parse_dates=["open_time", "close_time"])
                df.insert(0, "symbol", symbol)
                frames.append(df)

        if frames:
            combined = pd.concat(frames, ignore_index=True)
            out_path = parquet_dir / f"all_{interval}.parquet"
            combined.to_parquet(out_path, index=False, engine="pyarrow")
            log.info(f"  📦 Parquet: {out_path.name} ({len(combined):,} rows)")


# ============================================================================
# UTILITY — Fungsi bantu untuk load data
# ============================================================================

def load_coin_data(coin: str, interval: str,
                   data_dir: str = None) -> pd.DataFrame:
    """
    Load data satu koin dari CSV.

    Args:
        coin: Simbol koin tanpa USDT (misal: "BTC", "ETH")
        interval: Timeframe ("1h", "4h", "1d")
        data_dir: Path ke direktori data (default: data/raw)

    Returns:
        DataFrame dengan kolom OHLCV standar

    Example:
        df = load_coin_data("BTC", "4h")
    """
    if data_dir is None:
        data_dir = RAW_DIR

    filepath = Path(data_dir) / f"{coin.upper()}_{interval}.csv"
    if not filepath.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {filepath}\n"
            f"Jalankan `python get_data.py` terlebih dahulu."
        )

    df = pd.read_csv(filepath, parse_dates=["open_time", "close_time"])

    # Rename kolom agar konsisten dengan indicators.py
    # indicators.py mengharapkan: open, high, low, close, volume
    return df


def load_all_coins(interval: str) -> dict:
    """
    Load data semua koin untuk satu interval.

    Returns:
        Dict[str, DataFrame] — key = nama koin, value = DataFrame

    Example:
        data = load_all_coins("4h")
        btc = data["BTC"]
    """
    result = {}
    for symbol in SYMBOLS:
        coin = symbol.replace("USDT", "")
        try:
            result[coin] = load_coin_data(coin, interval)
        except FileNotFoundError:
            log.warning(f"Data {coin} {interval} tidak ditemukan, skip.")
    return result


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download data OHLCV crypto dari Binance API"
    )
    parser.add_argument(
        "--days", type=int, default=1095,
        help="Jumlah hari data ke belakang (default: 1095 = 3 tahun)"
    )
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip download jika file CSV sudah ada"
    )
    args = parser.parse_args()

    download_all(days=args.days, skip_existing=args.skip_existing)
