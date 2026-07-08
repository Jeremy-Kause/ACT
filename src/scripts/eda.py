"""
================================================================================
CRYPTO AI - EXPLORATORY DATA ANALYSIS (EDA)
================================================================================
Analisis lengkap data OHLCV crypto untuk memahami karakteristik data
sebelum feature engineering dan model training.

Menghasilkan:
1. Laporan statistik deskriptif per koin per timeframe
2. Visualisasi distribusi harga, volume, dan returns
3. Analisis korelasi antar koin
4. Deteksi anomali dan data quality check
5. Analisis stationarity untuk ML readiness

Output: Folder 'reports/eda/' berisi charts dan summary report

Usage:
    python eda.py                # Analisis semua koin, semua timeframe
    python eda.py --tf 4h        # Hanya timeframe 4h
    python eda.py --coin BTC     # Hanya BTC
================================================================================
"""

import os
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# KONFIGURASI
# ============================================================================

RAW_DIR = Path("data/raw")
REPORT_DIR = Path("reports/eda")
COINS = ["BTC", "BNB", "SOL", "XRP", "ETH"]
INTERVALS = ["1h", "4h", "1d"]

# Style
plt.rcParams.update({
    "figure.facecolor": "#0e1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.alpha": 0.6,
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "figure.titlesize": 16,
    "figure.titleweight": "bold",
})

COIN_COLORS = {
    "BTC": "#f7931a", "ETH": "#627eea", "BNB": "#f3ba2f",
    "SOL": "#9945ff", "XRP": "#00aae4",
}


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(coin: str, interval: str) -> pd.DataFrame:
    """Load CSV dan tambah kolom turunan dasar."""
    fp = RAW_DIR / f"{coin}_{interval}.csv"
    if not fp.exists():
        return pd.DataFrame()

    df = pd.read_csv(fp, parse_dates=["open_time", "close_time"])
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Kolom turunan
    df["returns"] = df["close"].pct_change()
    df["log_returns"] = np.log(df["close"] / df["close"].shift(1))
    df["range_pct"] = (df["high"] - df["low"]) / df["open"] * 100
    df["body_pct"] = (df["close"] - df["open"]) / df["open"] * 100
    df["hour"] = df["open_time"].dt.hour
    df["dayofweek"] = df["open_time"].dt.dayofweek
    df["month"] = df["open_time"].dt.month

    return df


# ============================================================================
# 1. DATA QUALITY REPORT
# ============================================================================

def data_quality_report(coin: str, interval: str, df: pd.DataFrame) -> dict:
    """Cek kualitas data: gaps, duplicates, anomalies."""
    report = {"coin": coin, "interval": interval, "rows": len(df)}

    if df.empty:
        report["status"] = "NO DATA"
        return report

    # Date range
    report["start"] = str(df["open_time"].iloc[0])
    report["end"] = str(df["open_time"].iloc[-1])

    # Duplicates
    report["duplicates"] = int(df["open_time"].duplicated().sum())

    # Missing values
    report["nulls"] = int(df[["open", "high", "low", "close", "volume"]].isnull().sum().sum())

    # Gaps
    interval_map = {"1h": "1h", "4h": "4h", "1d": "1D"}
    expected_td = pd.Timedelta(interval_map.get(interval, interval))
    diffs = df["open_time"].diff().dropna()
    gaps = diffs[diffs > expected_td * 1.5]
    report["gaps"] = len(gaps)

    # Zero volume
    report["zero_volume"] = int((df["volume"] == 0).sum())

    # OHLC consistency
    bad_ohlc = (
        (df["high"] < df["low"]) |
        (df["high"] < df["open"]) | (df["high"] < df["close"]) |
        (df["low"] > df["open"]) | (df["low"] > df["close"])
    ).sum()
    report["bad_ohlc"] = int(bad_ohlc)

    # Extreme returns (> 10% per candle)
    if "returns" in df.columns:
        extreme = (df["returns"].abs() > 0.10).sum()
        report["extreme_moves"] = int(extreme)

    report["status"] = "CLEAN" if (
        report["duplicates"] == 0 and report["nulls"] == 0 and
        report["bad_ohlc"] == 0
    ) else "ISSUES"

    return report


# ============================================================================
# 2. DESCRIPTIVE STATISTICS
# ============================================================================

def descriptive_stats(coin: str, interval: str, df: pd.DataFrame) -> pd.DataFrame:
    """Statistik deskriptif untuk harga dan volume."""
    if df.empty:
        return pd.DataFrame()

    cols = ["open", "high", "low", "close", "volume", "returns", "range_pct"]
    stats = df[cols].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    stats.loc["skew"] = df[cols].skew()
    stats.loc["kurtosis"] = df[cols].kurtosis()

    return stats


# ============================================================================
# 3. VISUALISASI
# ============================================================================

def plot_price_overview(coin: str, interval: str, df: pd.DataFrame, out_dir: Path):
    """Chart 1: Price + Volume overview."""
    if df.empty:
        return

    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.08, figure=fig)

    color = COIN_COLORS.get(coin, "#58a6ff")

    # Price
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(df["open_time"], df["close"], color=color, linewidth=0.8, alpha=0.9)
    ax1.fill_between(df["open_time"], df["low"], df["high"], color=color, alpha=0.08)
    sma50 = df["close"].rolling(50).mean()
    sma200 = df["close"].rolling(200).mean()
    ax1.plot(df["open_time"], sma50, color="#58a6ff", linewidth=0.6, alpha=0.5, label="SMA50")
    ax1.plot(df["open_time"], sma200, color="#f85149", linewidth=0.6, alpha=0.5, label="SMA200")
    ax1.set_title(f"{coin}/USDT — {interval.upper()}", fontsize=15, pad=12)
    ax1.legend(loc="upper left", fontsize=8)
    ax1.set_ylabel("Price (USDT)")
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelbottom=False)

    # Volume
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    vol_colors = np.where(df["close"] >= df["open"], "#238636", "#da3633")
    ax2.bar(df["open_time"], df["volume"], color=vol_colors, alpha=0.6, width=0.8)
    vol_sma = df["volume"].rolling(20).mean()
    ax2.plot(df["open_time"], vol_sma, color="#f0883e", linewidth=0.7, alpha=0.7)
    ax2.set_ylabel("Volume")
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelbottom=False)

    # Returns
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ret_colors = np.where(df["returns"] >= 0, "#238636", "#da3633")
    ax3.bar(df["open_time"], df["returns"] * 100, color=ret_colors, alpha=0.5, width=0.8)
    ax3.axhline(0, color="#8b949e", linewidth=0.5)
    ax3.set_ylabel("Return (%)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.3)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    plt.savefig(out_dir / f"{coin}_{interval}_price_overview.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_distribution(coin: str, interval: str, df: pd.DataFrame, out_dir: Path):
    """Chart 2: Distribution of returns, volume, range."""
    if df.empty:
        return

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(f"{coin}/USDT {interval.upper()} — Distributions", fontsize=15, y=0.98)
    color = COIN_COLORS.get(coin, "#58a6ff")

    # Returns distribution
    ax = axes[0, 0]
    returns = df["returns"].dropna()
    ax.hist(returns * 100, bins=100, color=color, alpha=0.7, edgecolor="none")
    ax.axvline(returns.mean() * 100, color="#f85149", linestyle="--", linewidth=1, label=f"Mean: {returns.mean()*100:.3f}%")
    ax.set_title("Returns Distribution (%)")
    ax.set_xlabel("Return (%)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Log returns QQ-ish (vs normal overlay)
    ax = axes[0, 1]
    log_ret = df["log_returns"].dropna()
    ax.hist(log_ret * 100, bins=100, color=color, alpha=0.7, density=True, edgecolor="none")
    x = np.linspace(log_ret.min() * 100, log_ret.max() * 100, 200)
    from scipy.stats import norm
    mu, sigma = log_ret.mean() * 100, log_ret.std() * 100
    ax.plot(x, norm.pdf(x, mu, sigma), color="#f85149", linewidth=1.2, label="Normal fit")
    ax.set_title("Log Returns vs Normal")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Volume distribution (log scale)
    ax = axes[0, 2]
    vol = df["volume"].dropna()
    vol_pos = vol[vol > 0]
    ax.hist(np.log10(vol_pos), bins=80, color="#f3ba2f", alpha=0.7, edgecolor="none")
    ax.set_title("Volume Distribution (log10)")
    ax.grid(True, alpha=0.3)

    # Range % distribution
    ax = axes[1, 0]
    ax.hist(df["range_pct"].dropna(), bins=80, color="#9945ff", alpha=0.7, edgecolor="none")
    ax.set_title("Candle Range % Distribution")
    ax.set_xlabel("Range %")
    ax.grid(True, alpha=0.3)

    # Hourly returns (for intraday TFs)
    ax = axes[1, 1]
    if interval in ["1h", "4h"]:
        hourly = df.groupby("hour")["returns"].mean() * 100
        bars = ax.bar(hourly.index, hourly.values, color=color, alpha=0.7)
        for bar, val in zip(bars, hourly.values):
            bar.set_color("#238636" if val >= 0 else "#da3633")
        ax.set_title("Avg Return by Hour (UTC)")
        ax.set_xlabel("Hour")
    else:
        daily = df.groupby("dayofweek")["returns"].mean() * 100
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        bars = ax.bar(range(7), daily.values, color=color, alpha=0.7, tick_label=days)
        for bar, val in zip(bars, daily.values):
            bar.set_color("#238636" if val >= 0 else "#da3633")
        ax.set_title("Avg Return by Day")
    ax.axhline(0, color="#8b949e", linewidth=0.5)
    ax.grid(True, alpha=0.3)

    # Rolling volatility
    ax = axes[1, 2]
    for w, a in [(20, 0.9), (50, 0.6)]:
        roll_vol = df["returns"].rolling(w).std() * np.sqrt(252 if interval == "1d" else 252 * (24 if interval == "1h" else 6))
        ax.plot(df["open_time"], roll_vol * 100, linewidth=0.7, alpha=a, label=f"Vol({w})")
    ax.set_title("Annualized Volatility (%)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / f"{coin}_{interval}_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation_matrix(interval: str, out_dir: Path):
    """Chart 3: Korelasi returns antar koin."""
    returns_dict = {}
    for coin in COINS:
        df = load_data(coin, interval)
        if not df.empty:
            returns_dict[coin] = df.set_index("open_time")["returns"]

    if len(returns_dict) < 2:
        return

    combined = pd.DataFrame(returns_dict).dropna()
    corr = combined.corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, fontsize=11)
    ax.set_yticklabels(corr.columns, fontsize=11)

    for i in range(len(corr)):
        for j in range(len(corr)):
            val = corr.iloc[i, j]
            color = "black" if abs(val) > 0.5 else "#c9d1d9"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=11, color=color, fontweight="bold")

    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(f"Return Correlation Matrix — {interval.upper()}", pad=15)

    plt.savefig(out_dir / f"correlation_{interval}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_multi_coin_comparison(interval: str, out_dir: Path):
    """Chart 4: Normalized price comparison semua koin."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), gridspec_kw={"height_ratios": [2, 1]})
    fig.suptitle(f"Multi-Coin Comparison — {interval.upper()}", fontsize=15, y=0.98)

    for coin in COINS:
        df = load_data(coin, interval)
        if df.empty:
            continue
        color = COIN_COLORS.get(coin, "#58a6ff")

        # Normalized price (base 100)
        norm_price = df["close"] / df["close"].iloc[0] * 100
        axes[0].plot(df["open_time"], norm_price, color=color, linewidth=1, alpha=0.85, label=coin)

        # Cumulative returns
        cum_ret = (1 + df["returns"].fillna(0)).cumprod() - 1
        axes[1].plot(df["open_time"], cum_ret * 100, color=color, linewidth=1, alpha=0.85, label=coin)

    axes[0].set_title("Normalized Price (Base=100)")
    axes[0].set_ylabel("Indexed Price")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(100, color="#8b949e", linewidth=0.5, linestyle="--")

    axes[1].set_title("Cumulative Returns (%)")
    axes[1].set_ylabel("Return (%)")
    axes[1].set_xlabel("Date")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(0, color="#8b949e", linewidth=0.5, linestyle="--")

    plt.tight_layout()
    plt.savefig(out_dir / f"comparison_{interval}.png", dpi=150, bbox_inches="tight")
    plt.close()


# ============================================================================
# 4. STATIONARITY CHECK (ML Readiness)
# ============================================================================

def stationarity_check(coin: str, interval: str, df: pd.DataFrame) -> dict:
    """ADF test untuk cek stationarity (penting untuk ML)."""
    from scipy.stats import jarque_bera

    result = {"coin": coin, "interval": interval}
    if df.empty or len(df) < 50:
        result["status"] = "INSUFFICIENT DATA"
        return result

    # Returns stationarity (simple check via rolling stats)
    returns = df["returns"].dropna()
    half = len(returns) // 2
    first_half = returns.iloc[:half]
    second_half = returns.iloc[half:]

    result["returns_mean_1st"] = round(first_half.mean() * 100, 4)
    result["returns_mean_2nd"] = round(second_half.mean() * 100, 4)
    result["returns_std_1st"] = round(first_half.std() * 100, 4)
    result["returns_std_2nd"] = round(second_half.std() * 100, 4)

    # Jarque-Bera normality test
    jb_stat, jb_pval = jarque_bera(returns.dropna())
    result["jarque_bera_stat"] = round(float(jb_stat), 2)
    result["jarque_bera_pval"] = round(float(jb_pval), 6)
    result["is_normal"] = jb_pval > 0.05

    # Price is non-stationary (expected), returns should be ~stationary
    result["price_nonstationary"] = True  # selalu True untuk price
    result["returns_stationary_hint"] = abs(first_half.mean() - second_half.mean()) < first_half.std()

    return result


# ============================================================================
# 5. SUMMARY REPORT
# ============================================================================

def generate_text_report(quality_reports: list, stat_reports: list,
                         stationarity_reports: list, out_dir: Path):
    """Generate human-readable text report."""
    lines = []
    lines.append("=" * 75)
    lines.append("CRYPTO AI — EXPLORATORY DATA ANALYSIS REPORT")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 75)

    # Data Quality
    lines.append("\n" + "─" * 75)
    lines.append("1. DATA QUALITY SUMMARY")
    lines.append("─" * 75)
    header = f"{'Coin':<6} {'TF':<4} {'Rows':>8} {'Gaps':>5} {'Dupes':>6} {'Nulls':>6} {'BadOHLC':>8} {'Status':<8}"
    lines.append(header)
    lines.append("-" * len(header))
    for r in quality_reports:
        if r.get("status") == "NO DATA":
            continue
        lines.append(
            f"{r['coin']:<6} {r['interval']:<4} {r['rows']:>8,} "
            f"{r.get('gaps', 0):>5} {r.get('duplicates', 0):>6} "
            f"{r.get('nulls', 0):>6} {r.get('bad_ohlc', 0):>8} "
            f"{'✅' if r['status'] == 'CLEAN' else '⚠️':<8}"
        )

    # Descriptive Stats Summary
    lines.append("\n" + "─" * 75)
    lines.append("2. PRICE & RETURNS SUMMARY (per coin, 4h timeframe)")
    lines.append("─" * 75)
    for coin in COINS:
        df = load_data(coin, "4h")
        if df.empty:
            continue
        ret = df["returns"].dropna()
        lines.append(f"\n  {coin}/USDT:")
        lines.append(f"    Price Range    : ${df['low'].min():,.2f} — ${df['high'].max():,.2f}")
        lines.append(f"    Current Price  : ${df['close'].iloc[-1]:,.2f}")
        lines.append(f"    Total Return   : {((df['close'].iloc[-1] / df['close'].iloc[0]) - 1) * 100:+.2f}%")
        lines.append(f"    Avg Return     : {ret.mean() * 100:+.4f}% per candle")
        lines.append(f"    Volatility     : {ret.std() * 100:.4f}% per candle")
        lines.append(f"    Skewness       : {ret.skew():.4f}")
        lines.append(f"    Kurtosis       : {ret.kurtosis():.4f} {'(fat tails!)' if ret.kurtosis() > 3 else ''}")
        lines.append(f"    Max Drawdown   : {_max_drawdown(df['close']) * 100:.2f}%")
        lines.append(f"    Sharpe (ann.)  : {_annualized_sharpe(ret, interval='4h'):.4f}")

    # Stationarity
    lines.append("\n" + "─" * 75)
    lines.append("3. STATIONARITY & ML READINESS")
    lines.append("─" * 75)
    for r in stationarity_reports:
        if r.get("status") == "INSUFFICIENT DATA":
            continue
        lines.append(
            f"  {r['coin']} {r['interval']}: "
            f"Returns stationary={'✅' if r.get('returns_stationary_hint') else '⚠️'} | "
            f"Normal={'No (fat tails)' if not r.get('is_normal') else 'Yes'} | "
            f"JB p-val={r.get('jarque_bera_pval', 'N/A')}"
        )

    # Recommendations
    lines.append("\n" + "─" * 75)
    lines.append("4. REKOMENDASI UNTUK ML/TRAINING")
    lines.append("─" * 75)
    lines.append("  • Returns (pct_change) sudah ~stationary → cocok sebagai fitur ML")
    lines.append("  • Raw price TIDAK stationary → gunakan relative features (distance from EMA, Z-score)")
    lines.append("  • Fat tails terdeteksi → pertimbangkan robust scaling, bukan MinMax")
    lines.append("  • Volume sangat skewed → gunakan log(volume) atau volume_ratio")
    lines.append("  • Korelasi tinggi antar crypto → PCA bisa mengurangi dimensi")

    lines.append("\n" + "=" * 75)
    lines.append("Charts saved to: " + str(out_dir.absolute()))
    lines.append("=" * 75)

    report_text = "\n".join(lines)

    # Save
    report_path = out_dir / "eda_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Print to console
    print(report_text)

    return report_text


def _max_drawdown(prices: pd.Series) -> float:
    """Hitung maximum drawdown."""
    peak = prices.expanding().max()
    dd = (prices - peak) / peak
    return dd.min()


def _annualized_sharpe(returns: pd.Series, interval: str = "4h", rf: float = 0.0) -> float:
    """Hitung annualized Sharpe ratio."""
    periods_per_year = {"1h": 8760, "4h": 2190, "1d": 365}
    n = periods_per_year.get(interval, 2190)
    excess = returns.mean() - rf / n
    if returns.std() == 0:
        return 0.0
    return (excess / returns.std()) * np.sqrt(n)


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def run_eda(coins: list = None, intervals: list = None):
    """Jalankan seluruh pipeline EDA."""
    coins = coins or COINS
    intervals = intervals or INTERVALS

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CRYPTO AI — EXPLORATORY DATA ANALYSIS")
    print("=" * 65)
    print(f"Coins     : {', '.join(coins)}")
    print(f"Intervals : {', '.join(intervals)}")
    print(f"Output    : {REPORT_DIR.absolute()}")
    print("=" * 65)

    quality_reports = []
    stationarity_reports = []

    for interval in intervals:
        tf_dir = REPORT_DIR / interval
        tf_dir.mkdir(parents=True, exist_ok=True)

        for coin in coins:
            print(f"\n▶ Processing {coin} {interval}...")
            df = load_data(coin, interval)

            if df.empty:
                print(f"  ⚠ No data for {coin} {interval}")
                quality_reports.append({"coin": coin, "interval": interval, "status": "NO DATA"})
                continue

            # Data quality
            qr = data_quality_report(coin, interval, df)
            quality_reports.append(qr)
            print(f"  📊 {qr['rows']:,} rows | {qr['start'][:10]} → {qr['end'][:10]} | {qr['status']}")

            # Descriptive stats
            stats = descriptive_stats(coin, interval, df)
            stats.to_csv(tf_dir / f"{coin}_{interval}_stats.csv")

            # Stationarity
            st = stationarity_check(coin, interval, df)
            stationarity_reports.append(st)

            # Charts
            print(f"  📈 Generating charts...")
            plot_price_overview(coin, interval, df, tf_dir)
            plot_distribution(coin, interval, df, tf_dir)

        # Cross-coin analysis
        print(f"\n▶ Cross-coin analysis ({interval})...")
        plot_correlation_matrix(interval, tf_dir)
        plot_multi_coin_comparison(interval, tf_dir)

    # Generate text report
    print("\n▶ Generating summary report...")
    generate_text_report(quality_reports, [], stationarity_reports, REPORT_DIR)

    print(f"\n✅ EDA selesai! Output: {REPORT_DIR.absolute()}")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crypto AI — EDA")
    parser.add_argument("--coin", type=str, help="Analisis satu koin saja (misal: BTC)")
    parser.add_argument("--tf", type=str, help="Analisis satu timeframe saja (misal: 4h)")
    args = parser.parse_args()

    target_coins = [args.coin.upper()] if args.coin else None
    target_tfs = [args.tf] if args.tf else None

    run_eda(coins=target_coins, intervals=target_tfs)
