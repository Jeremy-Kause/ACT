"""
================================================================================
CRYPTO AI - TECHNICAL INDICATORS LIBRARY
================================================================================
Berisi 25 fungsi indikator teknikal, dikelompokkan berdasarkan kategori:
1. Trend        : EMA, SMA, ADX
2. Momentum     : RSI, MACD, Stochastic, ROC
3. Volatilitas  : Bollinger Bands, ATR, BB Width
4. Volume       : OBV, Volume SMA, VWAP
5. Pattern      : Swing High/Low, Fibonacci Retracement, Pivot Points
6. Regime       : ADX Filter, Choppiness Index, RSI Divergence
7. Statistical  : Z-Score, Keltner Channel, Percent B
8. Microstructure : Candle Body Ratio, EMA Distance, ATR Ratio, Volume Ratio

Input  : pandas DataFrame dengan kolom ['open','high','low','close','volume']
Output : pandas Series atau dict of Series
================================================================================
"""

import pandas as pd
import numpy as np


# ============================================================================
# KATEGORI 1 — TREND
# ============================================================================

def calculate_ema(df: pd.DataFrame, period: int = 20, column: str = "close") -> pd.Series:
    """
    EMA (Exponential Moving Average)
    --------------------------------
    Rumus:
        Multiplier (k) = 2 / (period + 1)
        EMA_today = (Close_today * k) + (EMA_yesterday * (1 - k))

    Beda dengan SMA: EMA memberi bobot lebih besar pada harga terbaru,
    sehingga lebih cepat merespons perubahan harga.

    Kegunaan: Mengukur arah trend jangka pendek (20), menengah (50),
    dan panjang (200). Crossover EMA 50/200 = "Golden Cross" / "Death Cross".
    """
    return df[column].ewm(span=period, adjust=False).mean()


def calculate_sma(df: pd.DataFrame, period: int = 50, column: str = "close") -> pd.Series:
    """
    SMA (Simple Moving Average)
    ----------------------------
    Rumus:
        SMA = (P1 + P2 + ... + Pn) / n

    Rata-rata harga selama n periode terakhir, setiap titik data
    punya bobot yang sama (tidak seperti EMA).

    Kegunaan: Identifikasi trend jangka panjang yang lebih "halus"
    (less noisy) dibanding EMA, cocok sebagai filter trend utama.
    """
    return df[column].rolling(window=period).mean()


def calculate_adx(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    ADX (Average Directional Index)
    --------------------------------
    Rumus (langkah demi langkah):
        1. +DM = High_today - High_yesterday   (jika positif & > -DM, else 0)
           -DM = Low_yesterday - Low_today      (jika positif & > +DM, else 0)
        2. TR  = max(High-Low, |High-Close_prev|, |Low-Close_prev|)
        3. +DI = 100 * EMA(+DM, period) / EMA(TR, period)
           -DI = 100 * EMA(-DM, period) / EMA(TR, period)
        4. DX  = 100 * |(+DI - -DI)| / (+DI + -DI)
        5. ADX = EMA(DX, period)

    ADX TIDAK menunjukkan arah, hanya KEKUATAN trend (0-100).
    ADX < 20  -> market sideways/lemah
    ADX > 25  -> trend kuat (naik ATAU turun)

    Kegunaan: Filter agar sinyal trading hanya aktif saat trend cukup
    kuat, menghindari false signal di market choppy.
    """
    high, low, close = df["high"], df["low"], df["close"]

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=df.index)
    minus_dm = pd.Series(minus_dm, index=df.index)

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * (plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)
    minus_di = 100 * (minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()

    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx})


# ============================================================================
# KATEGORI 2 — MOMENTUM
# ============================================================================

def calculate_rsi(df: pd.DataFrame, period: int = 14, column: str = "close") -> pd.Series:
    """
    RSI (Relative Strength Index)
    -------------------------------
    Rumus:
        RS  = Average Gain (n periode) / Average Loss (n periode)
        RSI = 100 - (100 / (1 + RS))

    Hasil berkisar 0-100.
    RSI > 70 -> overbought (potensi reversal turun)
    RSI < 30 -> oversold   (potensi reversal naik)

    Kegunaan: Mengukur kecepatan & besaran perubahan harga untuk
    deteksi kondisi jenuh beli/jual.
    """
    delta = df[column].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Wilder's smoothing (EMA with alpha=1/period) — standar industri
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9, column: str = "close") -> pd.DataFrame:
    """
    MACD (Moving Average Convergence Divergence)
    ----------------------------------------------
    Rumus:
        MACD Line   = EMA(fast=12) - EMA(slow=26)
        Signal Line = EMA(MACD Line, signal=9)
        Histogram   = MACD Line - Signal Line

    Kegunaan: Mendeteksi momentum & potensi perubahan trend.
    MACD line memotong ke atas Signal line = sinyal bullish.
    MACD line memotong ke bawah Signal line = sinyal bearish.
    """
    ema_fast = df[column].ewm(span=fast, adjust=False).mean()
    ema_slow = df[column].ewm(span=slow, adjust=False).mean()

    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line

    return pd.DataFrame({
        "macd": macd_line,
        "macd_signal": signal_line,
        "macd_hist": histogram
    })


def calculate_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3, smooth: int = 3) -> pd.DataFrame:
    """
    Stochastic Oscillator
    ------------------------
    Rumus:
        %K_raw = 100 * (Close - Lowest_Low(n)) / (Highest_High(n) - Lowest_Low(n))
        %K     = SMA(%K_raw, smooth)
        %D     = SMA(%K, d_period)

    Membandingkan posisi close saat ini relatif terhadap range
    high-low selama n periode terakhir.
    %K/%D > 80 -> overbought | %K/%D < 20 -> oversold

    Kegunaan: Mirip RSI tapi lebih sensitif terhadap pergerakan
    harga jangka pendek, bagus untuk timing entry/exit.
    """
    lowest_low = df["low"].rolling(window=k_period).min()
    highest_high = df["high"].rolling(window=k_period).max()

    range_hl = highest_high - lowest_low
    range_hl = range_hl.replace(0, np.nan)  # Hindari division by zero saat flat market
    k_raw = 100 * (df["close"] - lowest_low) / range_hl
    k = k_raw.rolling(window=smooth).mean()
    d = k.rolling(window=d_period).mean()

    return pd.DataFrame({"stoch_k": k, "stoch_d": d})


def calculate_roc(df: pd.DataFrame, period: int = 10, column: str = "close") -> pd.Series:
    """
    ROC (Rate of Change)
    -----------------------
    Rumus:
        ROC = ((Close_today - Close_n_periode_lalu) / Close_n_periode_lalu) * 100

    Kegunaan: Mengukur persentase perubahan harga dalam periode
    tertentu — momentum murni tanpa normalisasi seperti RSI.
    ROC positif besar = momentum naik kuat, sebaliknya untuk negatif.
    """
    return ((df[column] - df[column].shift(period)) / df[column].shift(period)) * 100


# ============================================================================
# KATEGORI 3 — VOLATILITAS
# ============================================================================

def calculate_bollinger_bands(df: pd.DataFrame, period: int = 20,
                               std_dev: int = 2, column: str = "close") -> pd.DataFrame:
    """
    Bollinger Bands
    -----------------
    Rumus:
        Middle Band = SMA(close, period)
        Upper Band  = Middle Band + (std_dev * StdDev(close, period))
        Lower Band  = Middle Band - (std_dev * StdDev(close, period))

    Kegunaan: Mengukur volatilitas relatif. Harga menyentuh upper
    band = relatif "mahal", menyentuh lower band = relatif "murah".
    Band yang menyempit (squeeze) sering mendahului breakout besar.
    """
    middle = df[column].rolling(window=period).mean()
    std = df[column].rolling(window=period).std()

    upper = middle + (std_dev * std)
    lower = middle - (std_dev * std)

    return pd.DataFrame({"bb_upper": upper, "bb_middle": middle, "bb_lower": lower})


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    ATR (Average True Range)
    ---------------------------
    Rumus:
        TR  = max(High-Low, |High-Close_prev|, |Low-Close_prev|)
        ATR = EMA(TR, period)   -- atau rolling mean, tergantung versi

    Mengukur rata-rata rentang pergerakan harga (volatilitas absolut
    dalam satuan harga, bukan persentase).

    Kegunaan: SANGAT PENTING untuk menentukan jarak Stop Loss &
    Take Profit secara dinamis (misal: SL = entry - 1.5*ATR).
    """
    high, low, close = df["high"], df["low"], df["close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    return atr


def calculate_swing_low(df: pd.DataFrame, lookback: int = 5) -> pd.Series:
    """
    Swing Low — Rolling minimum of `low` column over lookback candles.
    ──────────────────────────────────────────────────────────────────
    Returns a Series where each value is the lowest low of the
    `lookback` candles *immediately preceding* the current candle.
    Uses .shift(1) to prevent lookahead bias — only completed
    candles before the entry candle are considered.

    The first `lookback` rows will be NaN (insufficient history).

    Used as structural support anchor for adaptive stop-loss placement.
    """
    swing_low = df["low"].rolling(lookback).min().shift(1)
    return swing_low

def calculate_bb_width(df: pd.DataFrame, period: int = 20, std_dev: int = 2,
                       bb_df: pd.DataFrame = None) -> pd.Series:
    """
    Bollinger Band Width (Squeeze Detector)
    ------------------------------------------
    Rumus:
        BB Width = (Upper Band - Lower Band) / Middle Band

    Nilai mengecil drastis = "squeeze" -> volatilitas rendah,
    biasanya terjadi SEBELUM breakout besar (naik atau turun).

    Kegunaan: Deteksi dini potensi breakout sebelum harga benar-benar
    bergerak — sinyal "siap-siap", bukan sinyal arah.

    Parameter bb_df: Jika sudah dihitung sebelumnya, pass agar tidak
    menghitung ulang (optimisasi performa).
    """
    if bb_df is None:
        bb_df = calculate_bollinger_bands(df, period, std_dev)
    width = (bb_df["bb_upper"] - bb_df["bb_lower"]) / bb_df["bb_middle"]
    return width


# ============================================================================
# KATEGORI 4 — VOLUME
# ============================================================================

def calculate_obv(df: pd.DataFrame) -> pd.Series:
    """
    OBV (On Balance Volume)
    --------------------------
    Rumus:
        Jika Close_today > Close_yesterday : OBV = OBV_prev + Volume_today
        Jika Close_today < Close_yesterday : OBV = OBV_prev - Volume_today
        Jika Close_today == Close_yesterday: OBV = OBV_prev

    Volume bersifat kumulatif berdasarkan arah harga.

    Kegunaan: Konfirmasi apakah trend harga didukung oleh volume
    nyata. Jika harga naik tapi OBV turun -> trend lemah/palsu
    (divergence), sinyal peringatan reversal.
    """
    direction = np.sign(df["close"].diff()).fillna(0)
    obv = (direction * df["volume"]).cumsum()
    return obv


def calculate_volume_sma(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Volume SMA
    ------------
    Rumus:
        Volume_SMA = (Vol1 + Vol2 + ... + Voln) / n

    Kegunaan: Baseline volume "normal". Volume saat ini di atas
    Volume SMA = ada minat pasar lebih tinggi dari biasanya,
    sering dipakai untuk konfirmasi breakout valid (bukan fake-out).
    """
    return df["volume"].rolling(window=period).mean()


def calculate_vwap(df: pd.DataFrame, rolling_period: int = None) -> pd.Series:
    """
    VWAP (Volume Weighted Average Price)
    ---------------------------------------
    Rumus:
        Typical Price = (High + Low + Close) / 3
        VWAP = Cumsum(Typical Price * Volume) / Cumsum(Volume)

    Jika rolling_period diberikan, gunakan rolling VWAP (lebih relevan
    untuk swing trading karena tidak terdilusi oleh data lama).
    Default (None) = cumulative VWAP sepanjang dataset.

    Kegunaan: Menunjukkan harga rata-rata "wajar" berdasarkan volume.
    Harga di atas VWAP = tekanan beli dominan, di bawah = tekanan jual.
    """
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    tp_vol = typical_price * df["volume"]

    if rolling_period is not None:
        vwap = tp_vol.rolling(window=rolling_period).sum() / df["volume"].rolling(window=rolling_period).sum()
    else:
        vwap = tp_vol.cumsum() / df["volume"].cumsum()
    return vwap


# ============================================================================
# KATEGORI 5 — PATTERN & STRUKTUR HARGA
# ============================================================================

def detect_swing_points(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """
    Swing High / Swing Low Detection
    ------------------------------------
    Logika:
        Titik dianggap Swing High jika High-nya lebih tinggi dari
        seluruh High di kiri-kanan sejauh `window` candle.
        Swing Low sebaliknya (Low terendah di sekitarnya).

    Ini BUKAN rumus matematis tunggal, melainkan perbandingan lokal
    (local maxima/minima) menggunakan rolling window.

    Kegunaan: Membentuk struktur trend (Higher High/Higher Low untuk
    uptrend, Lower High/Lower Low untuk downtrend) — dasar dari
    analisis price action manual maupun otomatis.
    """
    highs = df["high"]
    lows = df["low"]

    is_swing_high = highs == highs.rolling(window=window * 2 + 1, center=True).max()
    is_swing_low = lows == lows.rolling(window=window * 2 + 1, center=True).min()

    return pd.DataFrame({
        "swing_high": np.where(is_swing_high, highs, np.nan),
        "swing_low": np.where(is_swing_low, lows, np.nan)
    }, index=df.index)


def calculate_fibonacci_retracement(df: pd.DataFrame, lookback: int = 100) -> dict:
    """
    Fibonacci Retracement
    -------------------------
    Rumus:
        Range = Highest_High(lookback) - Lowest_Low(lookback)
        Level_X = High - (Range * rasio_fibonacci)

        Rasio standar: 0.236, 0.382, 0.5, 0.618, 0.786

    Kegunaan: Level support/resistance dinamis berdasarkan swing
    high-low terakhir. Level 0.618 ("golden ratio") sering jadi
    area pantulan harga yang kuat dalam swing trading.
    """
    recent = df.tail(lookback)
    high = recent["high"].max()
    low = recent["low"].min()
    diff = high - low

    levels = {
        "fib_0.0": high,
        "fib_0.236": high - diff * 0.236,
        "fib_0.382": high - diff * 0.382,
        "fib_0.5": high - diff * 0.5,
        "fib_0.618": high - diff * 0.618,
        "fib_0.786": high - diff * 0.786,
        "fib_1.0": low,
    }
    return levels


def calculate_pivot_points(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot Points (Standard)
    ---------------------------
    Rumus (dihitung dari candle SEBELUMNYA, lalu berlaku untuk candle ini):
        PP  = (High_prev + Low_prev + Close_prev) / 3
        R1  = (2 * PP) - Low_prev
        S1  = (2 * PP) - High_prev
        R2  = PP + (High_prev - Low_prev)
        S2  = PP - (High_prev - Low_prev)

    Kegunaan: Level support (S1, S2) & resistance (R1, R2) yang
    banyak dipakai trader institusional sebagai area entry/exit.
    """
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    prev_close = df["close"].shift(1)

    pp = (prev_high + prev_low + prev_close) / 3
    r1 = (2 * pp) - prev_low
    s1 = (2 * pp) - prev_high
    r2 = pp + (prev_high - prev_low)
    s2 = pp - (prev_high - prev_low)

    return pd.DataFrame({"pivot": pp, "r1": r1, "s1": s1, "r2": r2, "s2": s2})


# ============================================================================
# KATEGORI 6 — MARKET REGIME / FILTER
# ============================================================================

def calculate_choppiness_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Choppiness Index (CHOP)
    ---------------------------
    Rumus:
        CHOP = 100 * LOG10( SUM(TR, period) / (Highest_High(period) - Lowest_Low(period)) )
               / LOG10(period)

    Hasil berkisar 0-100.
    CHOP > 61.8  -> market sideways/choppy (hindari strategi trend-following)
    CHOP < 38.2  -> market trending kuat (strategi trend-following efektif)

    Kegunaan: Filter tambahan selain ADX untuk memastikan kondisi
    market sebelum AI memberi sinyal entry.
    """
    high, low, close = df["high"], df["low"], df["close"]

    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    sum_tr = tr.rolling(window=period).sum()
    range_hl = high.rolling(window=period).max() - low.rolling(window=period).min()

    chop = 100 * np.log10(sum_tr / range_hl) / np.log10(period)
    return chop


def detect_rsi_divergence(df: pd.DataFrame, rsi_period: int = 14,
                           window: int = 5) -> pd.DataFrame:
    """
    RSI Divergence Detector
    ----------------------------
    Logika (bukan rumus tunggal, tapi perbandingan dua struktur):
        Bearish Divergence : Harga membentuk Higher High,
                              tapi RSI membentuk Lower High
                              -> momentum naik melemah, potensi turun

        Bullish Divergence : Harga membentuk Lower Low,
                              tapi RSI membentuk Higher Low
                              -> momentum turun melemah, potensi naik

    Kegunaan: Salah satu sinyal reversal paling kuat untuk swing
    trading, sering dipakai sebagai konfirmasi titik EXIT atau ENTRY
    sebelum perubahan trend besar terjadi.
    """
    rsi = calculate_rsi(df, period=rsi_period)
    swings = detect_swing_points(df, window=window)

    price_highs = swings["swing_high"].dropna()
    price_lows = swings["swing_low"].dropna()

    bearish_div = pd.Series(False, index=df.index)
    bullish_div = pd.Series(False, index=df.index)

    # Vectorized: bandingkan setiap swing point dengan yang sebelumnya
    if len(price_highs) >= 2:
        ph_prev = price_highs.shift(1)
        rsi_at_highs = rsi.reindex(price_highs.index)
        rsi_prev = rsi_at_highs.shift(1)
        bear_mask = (price_highs > ph_prev) & (rsi_at_highs < rsi_prev)
        bearish_div.loc[bear_mask.index[bear_mask]] = True

    if len(price_lows) >= 2:
        pl_prev = price_lows.shift(1)
        rsi_at_lows = rsi.reindex(price_lows.index)
        rsi_prev = rsi_at_lows.shift(1)
        bull_mask = (price_lows < pl_prev) & (rsi_at_lows > rsi_prev)
        bullish_div.loc[bull_mask.index[bull_mask]] = True

    return pd.DataFrame({
        "bearish_divergence": bearish_div,
        "bullish_divergence": bullish_div
    })


def adx_regime_filter(df: pd.DataFrame, period: int = 14,
                       threshold: int = 25, adx_df: pd.DataFrame = None) -> pd.Series:
    """
    ADX Regime Filter
    ---------------------
    Rumus: turunan langsung dari ADX (lihat calculate_adx)
        is_trending = ADX > threshold

    Kegunaan: Fungsi pembantu sederhana untuk langsung memberi
    label boolean "market sedang trending atau tidak" — dipakai
    sebagai salah satu fitur filter sebelum sinyal BUY/SELL valid.

    Parameter adx_df: Jika sudah dihitung sebelumnya, pass agar tidak
    menghitung ulang (optimisasi performa).
    """
    if adx_df is None:
        adx_df = calculate_adx(df, period)
    return adx_df["adx"] > threshold


# ============================================================================
# FUNGSI GABUNGAN — Hitung semua indikator sekaligus
# ============================================================================

def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menjalankan SEMUA fungsi indikator di atas dan menggabungkan
    hasilnya ke dalam satu DataFrame, siap dipakai sebagai fitur
    untuk algoritma klasik, ML, maupun DL.
    """
    result = df.copy()

    # Trend
    result["ema_20"] = calculate_ema(df, 20)
    result["ema_50"] = calculate_ema(df, 50)
    result["ema_200"] = calculate_ema(df, 200)
    result["sma_50"] = calculate_sma(df, 50)
    result["sma_200"] = calculate_sma(df, 200)
    adx_df = calculate_adx(df, 14)
    result = pd.concat([result, adx_df], axis=1)

    # Momentum
    result["rsi_14"] = calculate_rsi(df, 14)
    macd_df = calculate_macd(df)
    result = pd.concat([result, macd_df], axis=1)
    stoch_df = calculate_stochastic(df)
    result = pd.concat([result, stoch_df], axis=1)
    result["roc_10"] = calculate_roc(df, 10)

    # Volatilitas
    bb_df = calculate_bollinger_bands(df)
    result = pd.concat([result, bb_df], axis=1)
    result["atr_14"] = calculate_atr(df, 14)
    result["bb_width"] = calculate_bb_width(df, bb_df=bb_df)  # Reuse pre-computed BB

    # Volume
    result["obv"] = calculate_obv(df)
    result["volume_sma_20"] = calculate_volume_sma(df, 20)
    result["vwap"] = calculate_vwap(df)

    # Pattern
    swing_df = detect_swing_points(df)
    result = pd.concat([result, swing_df], axis=1)
    pivot_df = calculate_pivot_points(df)
    result = pd.concat([result, pivot_df], axis=1)

    # Regime (reuse pre-computed ADX)
    result["choppiness"] = calculate_choppiness_index(df)
    result["is_trending"] = adx_regime_filter(df, adx_df=adx_df)
    div_df = detect_rsi_divergence(df)
    result = pd.concat([result, div_df], axis=1)

    # Statistical
    result["zscore_20"] = calculate_zscore(df)
    keltner_df = calculate_keltner_channel(df)
    result = pd.concat([result, keltner_df], axis=1)
    result["percent_b"] = calculate_percent_b(df, bb_df=bb_df)

    # Microstructure & ML Features
    result["candle_body_ratio"] = calculate_candle_body_ratio(df)
    result["ema_distance_20"] = calculate_ema_distance(df, ema_period=20, atr_period=14)
    result["atr_ratio"] = calculate_atr_ratio(df)
    result["volume_ratio"] = calculate_volume_ratio(df)

    # Market Regime / Context Features (To address out-of-sample shift)
    result["macro_trend"] = df["close"] / result["sma_200"]
    result["volatility_regime"] = result["atr_14"] / result["atr_14"].rolling(100).mean()

    return result


# ============================================================================
# KATEGORI 7 — STATISTICAL / MEAN REVERSION
# ============================================================================

def calculate_zscore(df: pd.DataFrame, period: int = 20,
                     column: str = "close") -> pd.Series:
    """
    Z-Score
    ---------
    Rumus:
        Z = (Close - SMA(close, period)) / StdDev(close, period)

    Mengukur berapa standar deviasi harga saat ini dari mean-nya.
    Z > +2  -> sangat overbought
    Z < -2  -> sangat oversold

    Kegunaan: Sudah stasioner (mean ~0, std ~1), ideal sebagai fitur
    ML tanpa perlu normalisasi tambahan. Bagus untuk mean reversion.
    """
    mean = df[column].rolling(window=period).mean()
    std = df[column].rolling(window=period).std()
    std = std.replace(0, np.nan)  # Hindari division by zero
    return (df[column] - mean) / std


def calculate_keltner_channel(df: pd.DataFrame, ema_period: int = 20,
                              atr_period: int = 14,
                              multiplier: float = 1.5) -> pd.DataFrame:
    """
    Keltner Channel
    ------------------
    Rumus:
        Middle = EMA(close, ema_period)
        Upper  = Middle + multiplier * ATR(atr_period)
        Lower  = Middle - multiplier * ATR(atr_period)

    Alternatif BB berbasis ATR (bukan std dev) — lebih robust terhadap
    outlier. Dipakai bersama BB untuk squeeze detection (TTM Squeeze).

    Kegunaan: Saat BB masuk ke dalam Keltner = squeeze aktif,
    menandakan potensi breakout besar.
    """
    middle = calculate_ema(df, ema_period)
    atr = calculate_atr(df, atr_period)
    upper = middle + multiplier * atr
    lower = middle - multiplier * atr
    return pd.DataFrame({"kc_upper": upper, "kc_middle": middle, "kc_lower": lower})


def calculate_percent_b(df: pd.DataFrame, period: int = 20,
                        std_dev: int = 2, bb_df: pd.DataFrame = None) -> pd.Series:
    """
    %B (Percent B)
    -----------------
    Rumus:
        %B = (Close - Lower Band) / (Upper Band - Lower Band)

    Posisi harga relatif dalam Bollinger Band.
    %B = 0 -> harga di lower band | %B = 1 -> harga di upper band
    %B > 1 -> breakout atas | %B < 0 -> breakout bawah

    Kegunaan: Sudah ter-normalisasi (0-1), ideal sebagai fitur ML
    untuk mengukur posisi relatif harga dalam channel volatilitas.
    """
    if bb_df is None:
        bb_df = calculate_bollinger_bands(df, period, std_dev)
    band_range = bb_df["bb_upper"] - bb_df["bb_lower"]
    band_range = band_range.replace(0, np.nan)
    return (df["close"] - bb_df["bb_lower"]) / band_range


# ============================================================================
# KATEGORI 8 — MARKET MICROSTRUCTURE & ML FEATURES
# ============================================================================

def calculate_candle_body_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Candle Body Ratio
    --------------------
    Rumus:
        Body Ratio = |Close - Open| / (High - Low)

    Mengukur conviction candle:
    Ratio ~1.0 = Marubozu (candle penuh, conviction kuat)
    Ratio ~0.0 = Doji (indecision, potensi reversal)

    Kegunaan: Fitur penting untuk ML yang menangkap sentiment
    per-candle tanpa perlu pattern recognition kompleks.
    """
    body = (df["close"] - df["open"]).abs()
    range_hl = df["high"] - df["low"]
    range_hl = range_hl.replace(0, np.nan)
    return body / range_hl


def calculate_ema_distance(df: pd.DataFrame, ema_period: int = 20,
                           atr_period: int = 14) -> pd.Series:
    """
    EMA Distance (ATR-Normalized)
    --------------------------------
    Rumus:
        EMA Distance = (Close - EMA(period)) / ATR(atr_period)

    Mengukur seberapa jauh harga dari EMA, dinormalisasi oleh ATR
    agar nilainya comparable across different price levels.

    Kegunaan: Fitur ML yang sudah stasioner. Nilai besar positif =
    harga jauh di atas EMA (overbought), negatif = oversold.
    """
    ema = calculate_ema(df, ema_period)
    atr = calculate_atr(df, atr_period)
    atr = atr.replace(0, np.nan)
    return (df["close"] - ema) / atr


def calculate_atr_ratio(df: pd.DataFrame, fast: int = 7,
                        slow: int = 14) -> pd.Series:
    """
    ATR Ratio (Volatility Acceleration)
    ---------------------------------------
    Rumus:
        ATR Ratio = ATR(fast) / ATR(slow)

    Ratio > 1 = volatilitas jangka pendek meningkat vs jangka panjang
    (acceleration). Ratio < 1 = volatilitas menurun (deceleration).

    Kegunaan: Deteksi dini peningkatan volatilitas sebelum
    breakout terjadi. Cocok sebagai fitur ML yang sudah stasioner.
    """
    atr_fast = calculate_atr(df, fast)
    atr_slow = calculate_atr(df, slow)
    atr_slow = atr_slow.replace(0, np.nan)
    return atr_fast / atr_slow


def calculate_volume_ratio(df: pd.DataFrame, period: int = 20) -> pd.Series:
    """
    Volume Ratio
    ---------------
    Rumus:
        Volume Ratio = Volume / Volume_SMA(period)

    Ratio > 1 = volume di atas rata-rata (minat pasar tinggi)
    Ratio > 2 = volume spike (konfirmasi breakout kuat)

    Kegunaan: Fitur ML yang sudah ter-normalisasi untuk mengukur
    aktivitas volume relatif terhadap baseline.
    """
    vol_sma = calculate_volume_sma(df, period)
    vol_sma = vol_sma.replace(0, np.nan)
    return df["volume"] / vol_sma
