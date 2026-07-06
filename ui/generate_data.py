"""
================================================================================
CRYPTO AI — GENERATE DASHBOARD DATA (Multi-Timeframe)
================================================================================
Membaca data raw (1h, 4h, 1d) dan labeled (4h) CSV, lalu menghasilkan
file JSON ringkas untuk dashboard visualisasi labeling.

Usage:
    python ui/generate_data.py          # Dari root project
    python generate_data.py             # Dari folder ui/

Output:
    ui/data/dashboard_data.json
================================================================================
"""

import json
import sys
import io
from datetime import datetime
from pathlib import Path

# Fix Windows console encoding
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

import numpy as np
import pandas as pd

# ============================================================================
# KONFIGURASI
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
if (SCRIPT_DIR.parent / "data").exists():
    PROJECT_ROOT = SCRIPT_DIR.parent
else:
    PROJECT_ROOT = SCRIPT_DIR

RAW_DIR     = PROJECT_ROOT / "data" / "raw"
LABELED_DIR = PROJECT_ROOT / "data" / "labeled"
OUTPUT_DIR  = SCRIPT_DIR / "data"

COINS      = ["BTC", "BNB", "SOL", "XRP", "ETH", "ADA", "DOGE"]
INTERVALS  = ["1h", "4h", "1d"]   # 3 timeframe yang tersedia

# Parameter labeling (sesuai labeling.py)
TP_MULT    = 2.0
SL_MULT    = 1.0
MAX_HOLD   = 20
ATR_PERIOD = 14

# Sampling untuk performa browser
MAX_PRICE_POINTS   = 600
MAX_RATIO_POINTS   = 200
ROLLING_WINDOW     = 50


# ============================================================================
# FUNGSI: Proses data harga raw untuk satu timeframe
# ============================================================================

def process_raw_price(coin: str, interval: str) -> list | None:
    """Baca CSV raw, sampling, kembalikan list dict untuk JSON."""
    raw_path = RAW_DIR / f"{coin}_{interval}.csv"
    if not raw_path.exists():
        return None

    df = pd.read_csv(raw_path, parse_dates=["open_time"])
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    total = len(df)
    step = max(1, total // MAX_PRICE_POINTS)
    sampled = df.iloc[::step]

    price_data = []
    for _, row in sampled.iterrows():
        price_data.append({
            "t": row["open_time"].isoformat(),
            "o": round(float(row["open"]), 2),
            "h": round(float(row["high"]), 2),
            "l": round(float(row["low"]), 2),
            "c": round(float(row["close"]), 2),
            "v": round(float(row["volume"]), 1),
        })

    return price_data


# ============================================================================
# FUNGSI: Proses data labeled (hanya 4h)
# ============================================================================

def process_labeled(coin: str) -> dict | None:
    """Baca CSV labeled 4h, hasilkan summary + overlay + stats."""
    labeled_path = LABELED_DIR / f"{coin}_4h_labeled.csv"
    if not labeled_path.exists():
        return None

    df = pd.read_csv(labeled_path, parse_dates=["open_time", "close_time"])
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    total   = len(df)
    n_buy   = int((df["label"] == 1).sum())
    n_hold  = int((df["label"] == 0).sum())
    pct_buy = round(n_buy / total * 100, 1) if total > 0 else 0

    bc = df["barrier_touched"].value_counts()
    upper_pct = round(bc.get("upper", 0) / total * 100, 1)
    lower_pct = round(bc.get("lower", 0) / total * 100, 1)
    time_pct  = round(bc.get("time",  0) / total * 100, 1)

    avg_exit_buy  = round(float(df[df["label"] == 1]["candles_to_exit"].mean()), 1)
    avg_exit_hold = round(float(df[df["label"] == 0]["candles_to_exit"].mean()), 1)
    avg_atr       = round(float(df["atr_14"].mean()), 4)

    date_start = df["open_time"].iloc[0].strftime("%Y-%m-%d")
    date_end   = df["open_time"].iloc[-1].strftime("%Y-%m-%d")

    # --- Labeled overlay (sampled) ---
    step = max(1, total // MAX_PRICE_POINTS)
    sampled = df.iloc[::step]

    labeled_overlay = []
    for _, row in sampled.iterrows():
        labeled_overlay.append({
            "t": row["open_time"].isoformat(),
            "c": round(float(row["close"]), 2),
            "tp": round(float(row["tp_price"]), 2),
            "sl": round(float(row["sl_price"]), 2),
            "label": int(row["label"]),
            "barrier": str(row["barrier_touched"]),
            "exit_candles": int(row["candles_to_exit"]),
        })

    # --- Rolling BUY ratio ---
    rolling = df["label"].rolling(window=ROLLING_WINDOW, min_periods=1).mean()
    ratio_step = max(1, len(rolling) // MAX_RATIO_POINTS)
    label_over_time = []
    for idx in range(0, len(rolling), ratio_step):
        label_over_time.append({
            "t": df["open_time"].iloc[idx].strftime("%Y-%m-%d"),
            "ratio": round(float(rolling.iloc[idx]), 3),
        })

    # --- Exit distribution (histogram 1-20) ---
    exit_buy  = df[df["label"] == 1]["candles_to_exit"]
    exit_hold = df[df["label"] == 0]["candles_to_exit"]
    exit_distribution = {"buy": {}, "hold": {}}
    for i in range(1, MAX_HOLD + 1):
        exit_distribution["buy"][str(i)]  = int((exit_buy == i).sum())
        exit_distribution["hold"][str(i)] = int((exit_hold == i).sum())

    return {
        "summary": {
            "total": total,
            "n_buy": n_buy,
            "n_hold": n_hold,
            "pct_buy": pct_buy,
            "upper_pct": upper_pct,
            "lower_pct": lower_pct,
            "time_pct": time_pct,
            "avg_candles_to_exit_buy": avg_exit_buy,
            "avg_candles_to_exit_hold": avg_exit_hold,
            "avg_atr": avg_atr,
            "date_range": [date_start, date_end],
        },
        "labeled_overlay": labeled_overlay,
        "label_over_time": label_over_time,
        "exit_distribution": exit_distribution,
    }


# ============================================================================
# FUNGSI: Proses satu koin (semua timeframe)
# ============================================================================

def process_coin(coin: str) -> dict | None:
    """Proses satu koin: raw prices (3 TF) + labeled data (4h)."""

    # Harga raw untuk setiap timeframe
    timeframes = {}
    for interval in INTERVALS:
        price = process_raw_price(coin, interval)
        if price is not None:
            timeframes[interval] = {"price_data": price}
            print(f"    {interval}: {len(price)} titik data")

    if not timeframes:
        print(f"  ⚠ Tidak ada data raw untuk {coin} — skip.")
        return None

    # Data labeled (hanya 4h)
    labeled = process_labeled(coin)

    result = {"timeframes": timeframes}

    if labeled:
        result["summary"]           = labeled["summary"]
        result["labeled_overlay"]   = labeled["labeled_overlay"]
        result["label_over_time"]   = labeled["label_over_time"]
        result["exit_distribution"] = labeled["exit_distribution"]

        s = labeled["summary"]
        print(f"  📊 {coin}: {s['total']:,} labeled | "
              f"BUY {s['pct_buy']}% | "
              f"Upper {s['upper_pct']}% Lower {s['lower_pct']}% Time {s['time_pct']}%")
    else:
        print(f"  ⚠ {coin}: Data labeled 4h tidak ditemukan (hanya raw)")

    return result


# ============================================================================
# PIPELINE UTAMA
# ============================================================================

def generate_dashboard_data():
    """Generate dashboard_data.json multi-timeframe."""

    print("=" * 60)
    print("CRYPTO AI — GENERATE DASHBOARD DATA (Multi-TF)")
    print("=" * 60)
    print(f"  Raw dir    : {RAW_DIR}")
    print(f"  Labeled dir: {LABELED_DIR}")
    print(f"  Output dir : {OUTPUT_DIR}")
    print(f"  Coins      : {', '.join(COINS)}")
    print(f"  Timeframes : {', '.join(INTERVALS)}")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    coins_data = {}
    for coin in COINS:
        print(f"\n▶ {coin}/USDT")
        result = process_coin(coin)
        if result is not None:
            coins_data[coin] = result

    if not coins_data:
        print("\n❌ Tidak ada data yang berhasil diproses!")
        sys.exit(1)

    dashboard = {
        "generated_at": datetime.now().isoformat(),
        "parameters": {
            "tp_mult": TP_MULT,
            "sl_mult": SL_MULT,
            "max_hold": MAX_HOLD,
            "atr_period": ATR_PERIOD,
            "intervals": INTERVALS,
        },
        "coins": coins_data,
    }

    out_path = OUTPUT_DIR / "dashboard_data.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dashboard, f, ensure_ascii=False)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\n✅ Dashboard data berhasil di-generate!")
    print(f"   📁 {out_path}")
    print(f"   📏 {size_mb:.2f} MB")
    print(f"   🪙 {len(coins_data)} koin × {len(INTERVALS)} timeframe")
    print(f"\n💡 Untuk membuka dashboard:")
    print(f"   cd ui && python -m http.server 8080")
    print(f"   Buka http://localhost:8080")


if __name__ == "__main__":
    generate_dashboard_data()
