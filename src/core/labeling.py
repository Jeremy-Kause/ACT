"""
================================================================================
CRYPTO AI — LABELING MODULE (Triple Barrier Method)
================================================================================
Metode  : Triple Barrier Method (Lopez de Prado, "Advances in Financial ML")
Timeframe: 4h (swing trading, spot — BUY only)

Logika Triple Barrier:
    Dari setiap candle potensial entry, buat 3 barrier:
    1. Upper Barrier (Take Profit) = entry_close + TP_MULT  × ATR_14
    2. Lower Barrier (Stop Loss)   = entry_close - SL_MULT  × ATR_14
    3. Time Barrier (Timeout)      = entry + MAX_HOLD candle ke depan

    Label = 1 (BUY)  → Upper barrier kena PERTAMA
    Label = 0 (HOLD) → Lower barrier ATAU Time barrier kena duluan

Parameter default (4h swing trading):
    TP_MULT   = 2.0  × ATR  (risk:reward ~ 1:2)
    SL_MULT   = 1.0  × ATR
    MAX_HOLD  = 20 candle   (= ~3.3 hari kalender)
    ATR_PERIOD= 14

Output: CSV dengan kolom asli + [atr_14, tp_price, sl_price,
        barrier_touched, candles_to_exit, label]

Usage:
    python labeling.py                  # Semua koin, simpan ke data/labeled/
    python labeling.py --coin BTC       # Hanya BTC
    python labeling.py --preview        # Tampilkan statistik tanpa simpan
================================================================================
"""

import argparse
import sys
import io
import warnings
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

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# KONFIGURASI
# ============================================================================

RAW_DIR     = Path("data/raw")
LABELED_DIR = Path("data/labeled")
COINS       = ["BTC", "BNB", "SOL", "XRP", "ETH", "ADA", "DOGE"]
INTERVAL    = "4h"          # Fokus swing trading

# Triple Barrier Parameters
TP_MULT    = 2.0   # Take Profit = entry + TP_MULT × ATR
SL_MULT    = 1.0   # Stop Loss   = entry - SL_MULT × ATR
MAX_HOLD   = 20    # Maksimum candle ditahan (20 × 4h = ~3.3 hari)
ATR_PERIOD = 14    # Period ATR untuk dynamic barrier


# ============================================================================
# HELPER: KALKULASI ATR
# ============================================================================

def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    ATR (Average True Range) — Wilder's smoothing.
    Digunakan sebagai dasar dynamic barrier.
    """
    high  = df["high"]
    low   = df["low"]
    close = df["close"]

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return atr


def _check_timestamp_continuity(
    df: pd.DataFrame,
    expected_interval: str = "4h",
) -> None:
    """
    Validasi bahwa timestamp candle berurutan tanpa gap.
    Cetak warning jika ada gap (exchange downtime, missing data),
    tapi tidak menghentikan eksekusi.
    """
    interval_map = {
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
        "1d": pd.Timedelta(days=1),
    }
    expected_td = interval_map.get(expected_interval)
    if expected_td is None or "open_time" not in df.columns:
        return

    diffs = df["open_time"].diff().dropna()
    gaps = diffs[diffs > expected_td]

    if len(gaps) > 0:
        print(f"  ⚠ Timestamp gaps detected: {len(gaps)} gap(s)")
        for idx in gaps.index[:5]:  # Show max 5 gaps
            gap_start = df["open_time"].iloc[idx - 1]
            gap_end   = df["open_time"].iloc[idx]
            print(f"    Gap: {gap_start} → {gap_end} "
                  f"(missing ~{int(gaps[idx] / expected_td) - 1} candle(s))")
        if len(gaps) > 5:
            print(f"    ... and {len(gaps) - 5} more gap(s)")


# ============================================================================
# FUNGSI UTAMA — TRIPLE BARRIER LABELING
# ============================================================================

def apply_triple_barrier(
    df: pd.DataFrame,
    tp_mult:    float = TP_MULT,
    sl_mult:    float = SL_MULT,
    max_hold:   int   = MAX_HOLD,
    atr_period: int   = ATR_PERIOD,
) -> pd.DataFrame:
    """
    Terapkan Triple Barrier Method ke seluruh DataFrame.

    Untuk setiap baris i:
        - Hitung ATR[i] → tentukan TP & SL price
        - Iterasi harga candle i+1 ... i+max_hold
        - Tentukan barrier mana yang kena pertama

    Returns DataFrame dengan kolom tambahan:
        atr_14          : nilai ATR saat entry
        tp_price        : harga target take profit
        sl_price        : harga target stop loss
        barrier_touched : 'upper' | 'lower' | 'time'
        candles_to_exit : berapa candle sampai exit
        label           : 1 (BUY) | 0 (HOLD)

    Note: Baris dengan NaN ATR (awal data) atau tidak cukup
    candle ke depan (akhir data) akan di-drop.
    """
    result = df.copy()

    # Hitung ATR
    result["atr_14"] = _compute_atr(df, period=atr_period)

    # Inisialisasi kolom output
    n = len(result)
    barrier_touched    = np.full(n, "none",  dtype=object)
    candles_to_exit    = np.full(n, np.nan,  dtype=float)
    labels             = np.full(n, np.nan,  dtype=float)
    tp_prices          = np.full(n, np.nan,  dtype=float)
    sl_prices          = np.full(n, np.nan,  dtype=float)
    actual_exit_prices = np.full(n, np.nan,  dtype=float)

    close_arr  = result["close"].values
    high_arr   = result["high"].values
    low_arr    = result["low"].values
    open_arr   = result["open"].values
    atr_arr    = result["atr_14"].values

    # Simultaneous hit tracking
    simultaneous_count = 0
    simul_upper = 0
    simul_lower = 0

    for i in range(n - max_hold):
        entry_close = close_arr[i]
        atr_val     = atr_arr[i]

        # Skip jika ATR NaN (periode awal data)
        if np.isnan(atr_val) or atr_val <= 0:
            continue

        tp = entry_close + tp_mult * atr_val
        sl = entry_close - sl_mult * atr_val

        tp_prices[i] = tp
        sl_prices[i] = sl

        # Scan candle ke depan: cek high (TP) dan low (SL)
        hit = "time"
        exit_candle = max_hold  # default: timeout
        act_price = close_arr[i + max_hold]

        for j in range(1, max_hold + 1):
            future_high = high_arr[i + j]
            future_low  = low_arr[i + j]
            future_open = open_arr[i + j]

            upper_hit = future_high >= tp
            lower_hit = future_low  <= sl

            if upper_hit and lower_hit:
                # Kedua barrier kena dalam satu candle (gap/spike)
                simultaneous_count += 1
                dist_to_tp = tp - future_open
                dist_to_sl = future_open - sl

                if dist_to_tp < dist_to_sl:
                    hit = "upper"
                    simul_upper += 1
                    act_price = tp
                else:
                    hit = "lower"
                    simul_lower += 1
                    act_price = min(sl, future_open) if future_open < sl else sl
                exit_candle = j
                break
            elif upper_hit:
                hit = "upper"
                exit_candle = j
                act_price = tp
                break
            elif lower_hit:
                hit = "lower"
                exit_candle = j
                act_price = min(sl, future_open) if future_open < sl else sl
                break

        barrier_touched[i]    = hit
        candles_to_exit[i]    = exit_candle
        labels[i]             = 1.0 if hit == "upper" else 0.0
        actual_exit_prices[i] = act_price

    result["tp_price"]           = tp_prices
    result["sl_price"]           = sl_prices
    result["barrier_touched"]    = barrier_touched
    result["candles_to_exit"]    = candles_to_exit
    result["label"]              = labels
    result["actual_exit_price"]  = actual_exit_prices

    # Log simultaneous hit summary
    if simultaneous_count > 0:
        print(f"  ⚡ Simultaneous hits: {simultaneous_count} "
              f"(→ upper: {simul_upper}, → lower: {simul_lower})")

    # Drop baris yang tidak bisa di-label:
    # 1. Awal data (ATR NaN atau barrier belum bisa dihitung)
    # 2. Akhir data (tidak cukup candle ke depan)
    result = result[result["label"].notna()].copy()
    result["label"] = result["label"].astype(int)

    return result


# ============================================================================
# STATISTIK & LAPORAN
# ============================================================================

def print_label_stats(df_labeled: pd.DataFrame, coin: str):
    """Cetak statistik label untuk satu koin."""
    total   = len(df_labeled)
    n_buy   = (df_labeled["label"] == 1).sum()
    n_hold  = (df_labeled["label"] == 0).sum()
    pct_buy = n_buy / total * 100 if total > 0 else 0

    # Distribusi barrier
    barrier_counts = df_labeled["barrier_touched"].value_counts()
    upper_pct = barrier_counts.get("upper", 0) / total * 100
    lower_pct = barrier_counts.get("lower", 0) / total * 100
    time_pct  = barrier_counts.get("time",  0) / total * 100

    # Rata-rata candle sampai exit
    avg_exit_buy  = df_labeled[df_labeled["label"] == 1]["candles_to_exit"].mean()
    avg_exit_hold = df_labeled[df_labeled["label"] == 0]["candles_to_exit"].mean()

    # Rata-rata ATR
    avg_atr = df_labeled["atr_14"].mean()
    avg_tp  = df_labeled["tp_price"].dropna().mean()
    avg_sl  = df_labeled["sl_price"].dropna().mean()

    print(f"\n{'─'*60}")
    print(f"  {coin}/USDT — 4h | Triple Barrier Labeling Stats")
    print(f"{'─'*60}")
    print(f"  Total rows labeled : {total:,}")
    print(f"  Date range         : {df_labeled['open_time'].iloc[0].strftime('%Y-%m-%d')} "
          f"→ {df_labeled['open_time'].iloc[-1].strftime('%Y-%m-%d')}")
    print(f"\n  ┌─ Label Distribution ────────────────────────")
    print(f"  │  BUY  (1) : {n_buy:>6,}  ({pct_buy:>5.1f}%)")
    print(f"  │  HOLD (0) : {n_hold:>6,}  ({100-pct_buy:>5.1f}%)")
    print(f"  │  Imbalance ratio : 1 : {n_hold/n_buy:.1f}" if n_buy > 0 else "  │  No BUY labels!")
    print(f"  └─────────────────────────────────────────────")
    print(f"\n  ┌─ Barrier Breakdown ─────────────────────────")
    print(f"  │  Upper (TP hit) : {barrier_counts.get('upper',0):>6,}  ({upper_pct:>5.1f}%)")
    print(f"  │  Lower (SL hit) : {barrier_counts.get('lower',0):>6,}  ({lower_pct:>5.1f}%)")
    print(f"  │  Time  (timeout): {barrier_counts.get('time', 0):>6,}  ({time_pct:>5.1f}%)")
    print(f"  └─────────────────────────────────────────────")
    print(f"\n  ┌─ Exit Timing ───────────────────────────────")
    print(f"  │  Avg candles to exit (BUY)  : {avg_exit_buy:.1f} candle ({avg_exit_buy*4:.0f}h)")
    print(f"  │  Avg candles to exit (HOLD) : {avg_exit_hold:.1f} candle ({avg_exit_hold*4:.0f}h)")
    print(f"  └─────────────────────────────────────────────")
    print(f"\n  ┌─ Barrier Levels (avg) ──────────────────────")
    print(f"  │  Avg ATR_14 : {avg_atr:.4f}")
    print(f"  │  Avg TP     : {avg_tp:.4f}  (+{TP_MULT}× ATR)")
    print(f"  │  Avg SL     : {avg_sl:.4f}  (-{SL_MULT}× ATR)")
    print(f"  └─────────────────────────────────────────────")


def generate_summary_report(all_stats: list, out_dir: Path):
    """Buat file ringkasan semua koin."""
    lines = [
        "=" * 65,
        "CRYPTO AI — TRIPLE BARRIER LABELING SUMMARY REPORT",
        f"Parameters: TP={TP_MULT}×ATR | SL={SL_MULT}×ATR | MaxHold={MAX_HOLD} candle",
        "=" * 65,
        f"\n{'Coin':<6} {'Total':>8} {'BUY(1)':>8} {'HOLD(0)':>9} {'BUY%':>7} "
        f"{'Upper%':>8} {'Lower%':>8} {'Time%':>7}",
        "-" * 65,
    ]

    for s in all_stats:
        lines.append(
            f"{s['coin']:<6} {s['total']:>8,} {s['n_buy']:>8,} {s['n_hold']:>9,} "
            f"{s['pct_buy']:>6.1f}% {s['upper_pct']:>7.1f}% "
            f"{s['lower_pct']:>7.1f}% {s['time_pct']:>6.1f}%"
        )

    lines += [
        "\n" + "─" * 65,
        "CATATAN UNTUK TRAINING:",
        "─" * 65,
        "  • BUY% idealnya 15–35% (jika terlalu rendah → pertimbangkan",
        "    turunkan TP_MULT atau naikkan MAX_HOLD)",
        "  • Gunakan scale_pos_weight di XGBoost untuk handle imbalance:",
        "    scale_pos_weight = n_hold / n_buy",
        "  • Jangan random split! Gunakan TimeSeriesSplit / walk-forward",
        "=" * 65,
    ]

    report = "\n".join(lines)
    print("\n" + report)

    path = out_dir / "labeling_report.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n📄 Report saved: {path}")


# ============================================================================
# PIPELINE UTAMA
# ============================================================================

def run_labeling(
    coins:    list  = None,
    preview:  bool  = False,
    tp_mult:  float = TP_MULT,
    sl_mult:  float = SL_MULT,
    max_hold: int   = MAX_HOLD,
):
    """
    Jalankan Triple Barrier labeling untuk semua koin.

    Args:
        coins   : List koin (default: semua)
        preview : Jika True, hanya tampilkan stats, tidak simpan CSV
        tp_mult : Take profit multiplier (×ATR)
        sl_mult : Stop loss multiplier (×ATR)
        max_hold: Maksimum candle ditahan
    """
    coins = coins or COINS

    if not preview:
        LABELED_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CRYPTO AI — TRIPLE BARRIER LABELING")
    print("=" * 65)
    print(f"  Timeframe : {INTERVAL} (swing trading, spot)")
    print(f"  TP        : {tp_mult}× ATR_{ATR_PERIOD}")
    print(f"  SL        : {sl_mult}× ATR_{ATR_PERIOD}")
    print(f"  Max Hold  : {max_hold} candle ({max_hold * 4}h = {max_hold * 4 / 24:.1f} hari)")
    print(f"  Coins     : {', '.join(coins)}")
    print(f"  Mode      : {'PREVIEW (tidak simpan)' if preview else 'SAVE ke data/labeled/'}")
    print("=" * 65)

    all_stats = []

    for coin in coins:
        csv_path = RAW_DIR / f"{coin}_{INTERVAL}.csv"

        if not csv_path.exists():
            print(f"\n⚠  Data tidak ditemukan: {csv_path} — skip.")
            continue

        print(f"\n▶ Processing {coin}/USDT {INTERVAL}...")

        # Load data
        df = pd.read_csv(csv_path, parse_dates=["open_time", "close_time"])
        df.sort_values("open_time", inplace=True)
        df.reset_index(drop=True, inplace=True)
        print(f"  Loaded {len(df):,} candles "
              f"({df['open_time'].iloc[0].strftime('%Y-%m-%d')} → "
              f"{df['open_time'].iloc[-1].strftime('%Y-%m-%d')})")

        # Cek timestamp continuity
        _check_timestamp_continuity(df, expected_interval=INTERVAL)
        # Apply Triple Barrier
        df_labeled = apply_triple_barrier(
            df,
            tp_mult=tp_mult,
            sl_mult=sl_mult,
            max_hold=max_hold,
            atr_period=ATR_PERIOD,
        )

        # Stats
        total  = len(df_labeled)
        n_buy  = (df_labeled["label"] == 1).sum()
        n_hold = (df_labeled["label"] == 0).sum()
        bc     = df_labeled["barrier_touched"].value_counts()

        print_label_stats(df_labeled, coin)

        all_stats.append({
            "coin"      : coin,
            "total"     : total,
            "n_buy"     : n_buy,
            "n_hold"    : n_hold,
            "pct_buy"   : n_buy / total * 100 if total > 0 else 0,
            "upper_pct" : bc.get("upper", 0) / total * 100,
            "lower_pct" : bc.get("lower", 0) / total * 100,
            "time_pct"  : bc.get("time",  0) / total * 100,
        })

        # Simpan
        if not preview:
            out_path = LABELED_DIR / f"{coin}_{INTERVAL}_labeled.csv"
            df_labeled.to_csv(out_path, index=False)
            print(f"\n  ✅ Saved: {out_path.name} ({total:,} rows)")

    # Ringkasan akhir
    if all_stats:
        generate_summary_report(all_stats, LABELED_DIR if not preview else Path("."))

    print("\n✅ Labeling selesai!")


# ============================================================================
# FUNGSI UTILITY — Untuk dipakai modul lain
# ============================================================================

def load_labeled_data(coin: str, interval: str = "4h") -> pd.DataFrame:
    """
    Load data yang sudah di-label.

    Usage:
        from src.core.labeling import load_labeled_data
        df = load_labeled_data("BTC")
    """
    path = LABELED_DIR / f"{coin.upper()}_{interval}_labeled.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Labeled data tidak ditemukan: {path}\n"
            f"Jalankan `python labeling.py` terlebih dahulu."
        )
    df = pd.read_csv(path, parse_dates=["open_time", "close_time"])
    return df


def get_class_weights(coin: str, interval: str = "4h") -> dict:
    """
    Hitung class weight untuk handle imbalance di XGBoost.

    Returns:
        dict dengan key 'scale_pos_weight' untuk XGBoost
        (= n_hold / n_buy)

    Usage:
        weights = get_class_weights("BTC")
        model = XGBClassifier(scale_pos_weight=weights["scale_pos_weight"])
    """
    df = load_labeled_data(coin, interval)
    n_buy  = (df["label"] == 1).sum()
    n_hold = (df["label"] == 0).sum()

    if n_buy == 0:
        raise ValueError(f"Tidak ada label BUY untuk {coin}!")

    spw = n_hold / n_buy
    return {
        "scale_pos_weight": round(spw, 4),
        "n_buy"           : int(n_buy),
        "n_hold"          : int(n_hold),
        "total"           : int(len(df)),
        "pct_buy"         : round(n_buy / len(df) * 100, 2),
    }


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crypto AI — Triple Barrier Labeling untuk 4h swing trading"
    )
    parser.add_argument(
        "--coin", type=str,
        help="Proses satu koin saja (misal: BTC). Default: semua koin."
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Hanya tampilkan statistik, tidak simpan file CSV."
    )
    parser.add_argument(
        "--tp", type=float, default=TP_MULT,
        help=f"Take profit multiplier (×ATR). Default: {TP_MULT}"
    )
    parser.add_argument(
        "--sl", type=float, default=SL_MULT,
        help=f"Stop loss multiplier (×ATR). Default: {SL_MULT}"
    )
    parser.add_argument(
        "--max-hold", type=int, default=MAX_HOLD,
        help=f"Maksimum candle ditahan. Default: {MAX_HOLD}"
    )
    args = parser.parse_args()

    target_coins = [args.coin.upper()] if args.coin else None

    run_labeling(
        coins=target_coins,
        preview=args.preview,
        tp_mult=args.tp,
        sl_mult=args.sl,
        max_hold=args.max_hold,
    )
