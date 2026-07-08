import argparse
import sys
import io
import pickle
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
from sklearn.preprocessing import RobustScaler

# Import modul proyek
from src.core.indicators import calculate_all_indicators, calculate_ema, calculate_adx
from src.core.smc_liquidity import calculate_smc_features
from src.core.labeling import load_labeled_data
from src.core.get_data import load_coin_data

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================================
# KONFIGURASI
# ============================================================================

LABELED_DIR  = Path("data/labeled")
FEATURES_DIR = Path("data/ml/features")
COINS        = ["BTC", "BNB", "SOL", "XRP", "ETH", "ADA", "DOGE"]
INTERVAL     = "4h"

# Rasio split kronologis
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15 (sisanya otomatis)

# ============================================================================
# DAFTAR FITUR YANG DIPILIH
# ============================================================================
#
# Prinsip pemilihan:
#   ✅ Sudah stationary / normalized  → aman langsung pakai
#   ✅ Relevan untuk swing entry       → terbukti di literatur
#   ❌ Raw price absolut               → tidak stationary, dibuang
#   ❌ Fitur dengan lookahead bias     → swing_high/low (future data)
#   ❌ Kolom teknis bukan fitur        → tp_price, sl_price, barrier_touched
#
# ============================================================================

SELECTED_FEATURES = [
    # --- TREND ---
    "adx",              # Kekuatan trend (0-100), tidak ada arah
    "minus_di",         # Kekuatan bearish (-DI)
    "ema_distance_20",  # (Close - EMA20) / ATR → sudah normalized

    # --- MACRO GATEKEEPER (1D) ---
    # is_macro_bullish dropped

    # --- MOMENTUM ---
    "rsi_14",           # RSI 14 (0-100), sudah bounded
    "macd_hist",        # MACD Histogram — rate of change momentum
    "stoch_k",          # Stochastic %K (0-100)
    "roc_10",           # Rate of Change 10 periode (%)

    # --- VOLATILITAS ---
    "bb_width",         # BB Width — squeeze detector
    "atr_ratio",        # ATR(7)/ATR(14) — volatility acceleration
    "percent_b",        # Posisi dalam Bollinger Band (0=lower, 1=upper)

    # --- VOLUME ---
    "volume_ratio",     # Volume vs 20-SMA volume (spike detector)

    # --- NOISE / MARKET REGIME ---
    "choppiness",       # Choppiness Index 14 (Trending vs Ranging)
    "macro_trend",      # 1=Uptrend 1D, 0=Downtrend 1D
    "volatility_regime",# 1=High vol, 0=Low vol (ATR based)
    "zscore_20",        # Jarak ke VWAP/Mean (Reversion probability)

    # --- SMART MONEY CONCEPTS (LIQUIDITY & FVG) ---
    "sweep_low",        # Deteksi jarum bawah yang menyapu likuiditas
    "sweep_high",       # Deteksi jarum atas yang menyapu likuiditas
    "bullish_fvg",      # Gap kosong indikasi institusi beli
    "bearish_fvg",      # Gap kosong indikasi institusi jual
    "discount_premium", # 0=Diskon (Murah), 1=Premium (Mahal)
]

# Kolom yang TIDAK dipakai sebagai fitur (alasan di komentar)
EXCLUDED_COLS = [
    # Non-stationary absolut
    "open", "high", "low", "close", "volume",
    "ema_20", "ema_50", "ema_200", "sma_50", "sma_200",
    "bb_upper", "bb_middle", "bb_lower",
    "kc_upper", "kc_middle", "kc_lower",
    "obv", "vwap", "volume_sma_20",
    "quote_volume", "taker_buy_base", "taker_buy_quote", "trades",
    # Lookahead bias (dihitung dari data masa depan)
    "swing_high", "swing_low",
    # Label & barrier metadata
    "label", "atr_14", "tp_price", "sl_price",
    "barrier_touched", "candles_to_exit",
    # Timestamps
    "open_time", "close_time",
    # Pivot points (S/R absolut, tidak stationary)
    "pivot", "r1", "s1", "r2", "s2",
    # SHAP-dropped features (v2 — kontribusi nol, menambah noise)
    "is_trending",        # SHAP=0.0007 → redundant dengan adx+choppiness
    "candle_body_ratio",  # SHAP=0.0004 → irrelevant untuk 4H swing
    "bullish_divergence", # SHAP=0.0000 → nol kontribusi
    # Bearish divergence tidak relevan untuk BUY-only system
    "bearish_divergence",
]

# Fitur boolean yang TIDAK perlu di-scale
BINARY_FEATURES = []


# ============================================================================
# STEP 1 — LOAD & BUILD FEATURES
# ============================================================================

def build_feature_dataframe(coin: str, use_dl: bool = True) -> pd.DataFrame:
    """
    Load labeled data → hitung semua indikator → gabung menjadi
    satu DataFrame dengan kolom fitur + label.

    Returns DataFrame dengan semua indikator dihitung,
    NaN belum dibersihkan (dilakukan di tahap berikutnya).
    """
    # Load labeled data (4h)
    df = load_labeled_data(coin, INTERVAL)
    df = df.sort_values("open_time").reset_index(drop=True)

    # 🟢 MTF TAHAP 1: Macro Injection (1D)
    try:
        df_1d = load_coin_data(coin, "1d")
        df_1d = df_1d.sort_values("open_time").reset_index(drop=True)
        
        # Hitung indikator makro
        df_1d['ema_50'] = calculate_ema(df_1d, 50)
        adx_1d = calculate_adx(df_1d, 14)
        df_1d['adx'] = adx_1d['adx']
        
        # Kondisi Regime Bullish (trend jelas dan harga di atas EMA50)
        is_bullish = (df_1d['close'] > df_1d['ema_50']) & (df_1d['adx'] > 20)
        df_1d['is_macro_bullish'] = is_bullish.astype(int)
        
        # ⚠️ CRITICAL: Shift 1 period untuk mencegah Data Leakage
        # Candle 1D hari Senin baru boleh dibaca oleh candle 4H di hari Selasa
        df_1d['is_macro_bullish'] = df_1d['is_macro_bullish'].shift(1)
        
        df_macro = df_1d[['open_time', 'is_macro_bullish']].dropna()
        
        # Merge ke dataset 4H dengan mode backward (ambil data harian terbaru yang sudah close)
        df = pd.merge_asof(df, df_macro, on="open_time", direction="backward")
        
    except Exception as e:
        print(f"  ⚠ Gagal meload Macro 1D untuk {coin}: {e}")
        df['is_macro_bullish'] = 1 # Fallback jika data tidak ada

    # Hitung semua indikator 4h dari raw OHLCV
    # (labeled data sudah punya kolom OHLCV asli)
    df_ind = calculate_all_indicators(df)
    
    # Hitung Smart Money Concepts (SMC) & Likuiditas
    df_smc = calculate_smc_features(df)
    df_ind = pd.concat([df_ind, df_smc], axis=1)

    for col in ["label", "atr_14", "tp_price", "sl_price",
                "barrier_touched", "candles_to_exit"]:
        if col in df.columns and col not in df_ind.columns:
            df_ind[col] = df[col].values

    # 🟢 MTF TAHAP 2: Inject DL Vision Score
    if use_dl:
        dl_score_path = Path("data/dl/vision/dl_scores.csv")
        if dl_score_path.exists():
            df_dl = pd.read_csv(dl_score_path, parse_dates=['open_time'])
            df_dl_coin = df_dl[df_dl['coin'] == coin][['open_time', 'dl_vision_score']]
            df_dl_coin['open_time'] = pd.to_datetime(df_dl_coin['open_time'], utc=True)
            df_ind = pd.merge(df_ind, df_dl_coin, on='open_time', how='left')
            df_ind['dl_vision_score'] = df_ind['dl_vision_score'].fillna(0.0)
        else:
            print(f"  ⚠ Peringatan: dl_scores.csv belum dibuat. Menambahkan nilai 0.0")
            df_ind['dl_vision_score'] = 0.0

        # 🟢 MTF TAHAP 3: Inject LSTM Sequence Score (DINONAKTIFKAN SEMENTARA)
        # lstm_score_path = Path("data/dl/sequence/lstm_scores.csv")
        # if lstm_score_path.exists():
        #     df_lstm = pd.read_csv(lstm_score_path, parse_dates=['open_time'])
        #     df_lstm_coin = df_lstm[df_lstm['coin'] == coin][['open_time', 'lstm_score']]
        #     df_lstm_coin['open_time'] = pd.to_datetime(df_lstm_coin['open_time'], utc=True)
        #     df_ind = pd.merge(df_ind, df_lstm_coin, on='open_time', how='left')
        #     df_ind['lstm_score'] = df_ind['lstm_score'].fillna(0.0)
        # else:
        #     print(f"  ⚠ Peringatan: lstm_scores.csv belum dibuat. Menambahkan nilai 0.0")
        #     df_ind['lstm_score'] = 0.0

    return df_ind

# ============================================================================
# STEP 2 — SELEKSI & VALIDASI FITUR
# ============================================================================

def select_and_validate_features(df: pd.DataFrame, coin: str, use_dl: bool = True) -> pd.DataFrame:
    """
    Pilih kolom fitur yang relevan, periksa ketersediaannya,
    dan tambahkan label.

    Returns DataFrame dengan kolom = SELECTED_FEATURES + ['label', 'open_time']
    """
    selected_features = SELECTED_FEATURES.copy()
    if use_dl:
        selected_features.extend(["dl_vision_score"]) # LSTM score dinonaktifkan
        
    # Cek fitur yang ada vs yang diinginkan
    available = set(df.columns.tolist())
    selected  = set(selected_features)
    missing   = selected - available
    extra     = selected - missing  # yang benar-benar ada

    if missing:
        print(f"  ⚠ [{coin}] Fitur tidak ditemukan (akan di-skip): {sorted(missing)}")

    # Kolom yang benar-benar dipakai
    final_features = [f for f in selected_features if f in available]

    # Selalu sertakan open_time (untuk time-aware split) dan label
    keep_cols = ["open_time"] + final_features + ["label"]
    df_sel = df[keep_cols].copy()

    return df_sel, final_features


# ============================================================================
# STEP 3 — CLEANING
# ============================================================================

def clean_data(df: pd.DataFrame, coin: str) -> pd.DataFrame:
    """
    Bersihkan NaN dan nilai Inf dari DataFrame fitur.

    Strategi:
    - Inf  → ganti dengan NaN dulu
    - NaN  → drop baris (terutama dari warmup indikator di awal data)

    Tidak pakai forward-fill atau interpolasi karena:
    1. Data ini time series dengan urutan kritis
    2. NaN di awal = indikator belum punya cukup data (warmup)
       → lebih aman di-drop daripada di-fill dengan nilai tidak akurat
    """
    n_before = len(df)

    # Replace Inf dengan NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Drop baris dengan NaN di kolom fitur manapun
    feature_cols = [c for c in df.columns if c not in ["open_time", "label"]]
    df = df.dropna(subset=feature_cols)
    df = df.reset_index(drop=True)

    n_after   = len(df)
    n_dropped = n_before - n_after

    print(f"  🧹 [{coin}] Cleaning: {n_before:,} → {n_after:,} rows "
          f"(dropped {n_dropped} rows, {n_dropped/n_before*100:.1f}%)")

    return df


# ============================================================================
# STEP 4 — CHRONOLOGICAL SPLIT
# ============================================================================

def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float   = VAL_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data secara kronologis (berdasarkan tanggal).
    Train/Val: Data sebelum 1 Maret 2026
    Test: Data mulai 1 Maret 2026 (sisanya).
    Train/Val displit secara kronologis berdasarkan rasio relatif.
    """
    cutoff_date = pd.to_datetime('2026-03-01', utc=True)
    df['open_time'] = pd.to_datetime(df['open_time'], utc=True)
    
    train_val = df[df['open_time'] < cutoff_date].copy()
    test = df[df['open_time'] >= cutoff_date].copy()
    
    n = len(train_val)
    # Normalisasi rasio untuk train/val
    rel_train_ratio = train_ratio / (train_ratio + val_ratio)
    train_end = int(n * rel_train_ratio)

    train = train_val.iloc[:train_end].copy()
    val   = train_val.iloc[train_end:].copy()

    return train, val, test


# ============================================================================
# STEP 5 — SCALING
# ============================================================================

def fit_and_scale(
    train: pd.DataFrame,
    val:   pd.DataFrame,
    test:  pd.DataFrame,
    feature_cols: list,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RobustScaler]:
    """
    Fit RobustScaler pada train set → transform train, val, test.

    RobustScaler dipilih karena:
    - Menggunakan median & IQR, bukan mean & std
    - Lebih tahan terhadap outlier (crypto sangat volatile!)
    - Tidak mengasumsikan distribusi normal

    PENTING: Scaler HANYA difit pada train set.
    Val dan test di-transform saja (tidak refit) untuk
    mencegah data leakage dari masa depan.

    Binary features (is_trending, bullish_divergence) tidak di-scale.
    """
    # Kolom yang di-scale (non-binary)
    scale_cols = [f for f in feature_cols if f not in BINARY_FEATURES]

    scaler = RobustScaler()
    scaler.fit(train[scale_cols])

    for df_split in [train, val, test]:
        df_split[scale_cols] = scaler.transform(df_split[scale_cols])

    return train, val, test, scaler


# ============================================================================
# STEP 6 — LAPORAN & SIMPAN
# ============================================================================

def print_split_stats(
    coin:     str,
    train:    pd.DataFrame,
    val:      pd.DataFrame,
    test:     pd.DataFrame,
    features: list,
):
    """Cetak statistik split ke console."""
    def split_info(name, df):
        n_buy  = (df["label"] == 1).sum()
        n_hold = (df["label"] == 0).sum()
        start  = df["open_time"].iloc[0].strftime("%Y-%m-%d")
        end    = df["open_time"].iloc[-1].strftime("%Y-%m-%d")
        return name, len(df), n_buy, n_hold, n_buy/len(df)*100, start, end

    rows = [
        split_info("Train", train),
        split_info("Val",   val),
        split_info("Test",  test),
    ]

    print(f"\n  {'─'*60}")
    print(f"  {coin}/USDT — Feature Split Summary")
    print(f"  {'─'*60}")
    print(f"  {'Split':<6} {'Rows':>6} {'BUY':>6} {'HOLD':>6} {'BUY%':>6}  {'Period'}")
    print(f"  {'─'*60}")
    for name, n, nb, nh, pct, s, e in rows:
        print(f"  {name:<6} {n:>6,} {nb:>6,} {nh:>6,} {pct:>5.1f}%  {s} → {e}")
    print(f"  {'─'*60}")
    print(f"  Features used ({len(features)}): {', '.join(features)}")


def save_splits(
    coin:    str,
    train:   pd.DataFrame,
    val:     pd.DataFrame,
    test:    pd.DataFrame,
    scaler:  RobustScaler,
    features: list,
    out_dir: Path,
):
    """Simpan splits ke Parquet dan scaler ke pickle."""
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = features  # Tanpa open_time & label

    for split_name, df_split in [("train", train), ("val", val), ("test", test)]:
        # Simpan X (fitur saja)
        X = df_split[feature_cols]
        X.to_parquet(out_dir / f"{coin}_X_{split_name}.parquet", index=False)

        # Simpan y (label saja)
        y = df_split[["label"]].reset_index(drop=True)
        y.to_parquet(out_dir / f"{coin}_y_{split_name}.parquet", index=False)

        # Simpan juga open_time untuk keperluan analisis
        meta = df_split[["open_time", "label"]].reset_index(drop=True)
        meta.to_parquet(out_dir / f"{coin}_meta_{split_name}.parquet", index=False)

    # Simpan scaler
    if scaler is not None:
        with open(out_dir / f"{coin}_scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

    print(f"  ✅ Saved: {coin} → {out_dir}/")


# ============================================================================
# UTILITY — Dipakai modul lain
# ============================================================================

def load_features(
    coin: str,
    split: str = "train",
    scaled: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load fitur dan label untuk satu koin dan satu split.

    Args:
        coin  : Nama koin (misal "BTC")
        split : "train", "val", atau "test"
        scaled: Jika True, load versi yang sudah di-scale

    Returns:
        (X, y) — DataFrame fitur dan Series label

    Usage:
        from src.core.features import load_features
        X_train, y_train = load_features("BTC", "train")
        X_val,   y_val   = load_features("BTC", "val")
    """
    feat_dir = FEATURES_DIR
    x_path = feat_dir / f"{coin.upper()}_X_{split}.parquet"
    y_path = feat_dir / f"{coin.upper()}_y_{split}.parquet"

    if not x_path.exists():
        raise FileNotFoundError(
            f"Feature file tidak ditemukan: {x_path}\n"
            f"Jalankan `python features.py` terlebih dahulu."
        )

    X = pd.read_parquet(x_path)
    y = pd.read_parquet(y_path)["label"]
    return X, y


def load_scaler(coin: str) -> RobustScaler:
    """
    Load scaler yang sudah di-fit pada train set.

    Usage:
        from src.core.features import load_scaler
        scaler = load_scaler("BTC")
        X_live_scaled = scaler.transform(X_live_raw)
    """
    path = FEATURES_DIR / f"{coin.upper()}_scaler.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Scaler tidak ditemukan: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def get_feature_names(use_dl: bool = True) -> list:
    """Kembalikan daftar nama fitur yang digunakan."""
    feats = SELECTED_FEATURES.copy()
    if use_dl:
        feats.extend(["dl_vision_score"]) # LSTM score dinonaktifkan
    return feats


# ============================================================================
# PIPELINE UTAMA
# ============================================================================

def run_feature_engineering(
    coins:     list  = None,
    preview:   bool  = False,
    apply_scale: bool = True,
    use_dl: bool = True,
):
    """
    Jalankan full feature engineering pipeline.

    Args:
        coins      : List koin (default: semua)
        preview    : Jika True, hanya tampilkan info tanpa simpan
        apply_scale: Jika False, skip scaling (untuk tree-based model murni)
    """
    coins = coins or COINS

    if not preview:
        FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CRYPTO AI — FEATURE ENGINEERING & PREPROCESSING")
    print("=" * 65)
    print(f"  Timeframe      : {INTERVAL} (swing trading, spot)")
    print(f"  Split ratio    : Train {TRAIN_RATIO:.0%} | Val {VAL_RATIO:.0%} | Test {1-TRAIN_RATIO-VAL_RATIO:.0%}")
    print(f"  Scaling        : {'RobustScaler' if apply_scale else 'DISABLED (raw values)'}")
    print(f"  Features       : {len(SELECTED_FEATURES)} kandidat")
    print(f"  Mode           : {'PREVIEW' if preview else 'SAVE ke data/ml/features/'}")
    print(f"  Coins          : {', '.join(coins)}")
    print("=" * 65)

    all_stats = []

    for coin in coins:
        print(f"\n▶ Processing {coin}/USDT...")

        # --- Step 1: Build ---
        try:
            df_full = build_feature_dataframe(coin, use_dl=use_dl)
            print(f"  📊 Built: {len(df_full):,} rows, {len(df_full.columns)} columns")
        except FileNotFoundError as e:
            print(f"  ✗ {e}")
            continue

        # --- Step 2: Select & Validate ---
        df_sel, final_features = select_and_validate_features(df_full, coin, use_dl=use_dl)

        # --- Step 3: Clean ---
        df_clean = clean_data(df_sel, coin)

        if len(df_clean) < 200:
            print(f"  ✗ [{coin}] Data terlalu sedikit setelah cleaning ({len(df_clean)} rows). Skip.")
            continue

        # --- Step 4: Split ---
        train, val, test = chronological_split(df_clean)

        # --- Step 5: Scale ---
        scaler = None
        if apply_scale:
            train, val, test, scaler = fit_and_scale(train, val, test, final_features)

        # --- Step 6: Report ---
        print_split_stats(coin, train, val, test, final_features)

        # Scale pos weight untuk XGBoost
        n_buy  = (train["label"] == 1).sum()
        n_hold = (train["label"] == 0).sum()
        spw    = round(n_hold / n_buy, 4) if n_buy > 0 else 1.0
        print(f"\n  ⚖  scale_pos_weight (train) = {n_hold}/{n_buy} = {spw}")

        all_stats.append({
            "coin"       : coin,
            "n_features" : len(final_features),
            "n_train"    : len(train),
            "n_val"      : len(val),
            "n_test"     : len(test),
            "train_buy%" : round(n_buy / len(train) * 100, 1),
            "spw"        : spw,
        })

        # --- Simpan ---
        if not preview:
            save_splits(coin, train, val, test, scaler, final_features, FEATURES_DIR)

    # Ringkasan akhir
    if all_stats:
        _print_final_summary(all_stats, preview)

    print("\n✅ Feature engineering selesai!")


def _print_final_summary(stats: list, preview: bool):
    """Cetak tabel ringkasan akhir semua koin."""
    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 65)
    print(f"{'Coin':<6} {'Feats':>6} {'Train':>7} {'Val':>6} {'Test':>6} {'Buy%':>6} {'SPW':>6}")
    print("-" * 65)
    for s in stats:
        print(
            f"{s['coin']:<6} {s['n_features']:>6} {s['n_train']:>7,} "
            f"{s['n_val']:>6,} {s['n_test']:>6,} "
            f"{s['train_buy%']:>5.1f}% {s['spw']:>6.2f}"
        )
    print("=" * 65)
    if not preview:
        print(f"📁 Files saved to: {FEATURES_DIR.absolute()}")
        print("\nNext step:")
        print("  python train_entry.py")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crypto AI — Feature Engineering & Preprocessing"
    )
    parser.add_argument(
        "--coin", type=str,
        help="Proses satu koin saja (misal: BTC). Default: semua."
    )
    parser.add_argument(
        "--preview", action="store_true",
        help="Tampilkan info saja, tidak simpan file."
    )
    parser.add_argument(
        "--no-scale", action="store_true",
        help="Nonaktifkan scaling (untuk pure tree-based model)."
    )
    parser.add_argument(
        "--no-dl", action="store_true",
        help="Nonaktifkan injeksi skor DL (Vision & LSTM) untuk mode Pure ML."
    )
    args = parser.parse_args()

    target_coins = [args.coin.upper()] if args.coin else None

    run_feature_engineering(
        coins=target_coins,
        preview=args.preview,
        apply_scale=not args.no_scale,
        use_dl=not args.no_dl,
    )
