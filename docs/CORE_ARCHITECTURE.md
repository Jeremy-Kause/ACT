# Core Architecture: Crypto Algorithmic Trading

This document details the core logic and pipeline of the Data Preprocessing and Feature Engineering for the Crypto Algorithmic Trading project. The core logic resides in the `src/core/` directory.

## Pipeline Overview

The general flow of data from raw extraction to machine-learning-ready features follows a sequential pipeline:

1. **Data Ingestion (`get_data.py`)**: Raw OHLCV (Open, High, Low, Close, Volume) data is fetched from the Binance Public API for various pairs and timeframes.
2. **Labeling (`labeling.py`)**: Applies the Triple Barrier Method to create objective labels (Buy/Hold) based on take-profit, stop-loss, and time-timeout barriers.
3. **Technical Indicators (`indicators.py`)**: Calculates a comprehensive suite of classical technical indicators spanning trend, momentum, volatility, volume, and statistical measures.
4. **Smart Money Concepts (`smc_liquidity.py`)**: Computes institutional trading features like liquidity sweeps and fair value gaps.
5. **Feature Engineering & Preprocessing (`features.py`)**: Aggregates raw data, labels, technical indicators, and SMC features. It filters out non-stationary or lookahead-biased columns, cleans the data, splits it chronologically, scales it robustly, and saves the final datasets ready for model training.

---

## File Breakdown

### 1. `get_data.py` (Data Fetcher)
**Purpose**: Fetches historical OHLCV data from the `data-api.binance.vision` public endpoint. It is designed to be robust with auto-pagination, rate limit handling (exponential backoff), and validation.
**Important Function**: `fetch_all_klines`
```python
def fetch_all_klines(symbol: str, interval: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """
    Fetch klines secara paginated (karena API max 1000 candle per request).
    Mengembalikan DataFrame OHLCV yang sudah bersih.
    """
    # ... handles pagination, rate limits, and conversions to DataFrame
```

### 2. `labeling.py` (Triple Barrier Method)
**Purpose**: Generates classification labels using the Triple Barrier Method. It evaluates future price action over a maximum holding period (`max_hold`) to see if an upper barrier (Take Profit) or a lower/time barrier (Stop Loss / Timeout) is hit first.
**Important Function**: `apply_triple_barrier`
```python
def apply_triple_barrier(
    df: pd.DataFrame,
    tp_mult:    float = TP_MULT,
    sl_mult:    float = SL_MULT,
    max_hold:   int   = MAX_HOLD,
    atr_period: int   = ATR_PERIOD,
) -> pd.DataFrame:
    """
    Terapkan Triple Barrier Method ke seluruh DataFrame.
    Returns DataFrame dengan kolom tambahan: atr_14, tp_price, sl_price, barrier_touched, candles_to_exit, label.
    Label = 1 (BUY) jika Upper barrier kena PERTAMA, selain itu 0 (HOLD).
    """
```

### 3. `indicators.py` (Technical Indicators Library)
**Purpose**: Houses 25 technical indicator functions grouped into 8 categories (Trend, Momentum, Volatility, Volume, Pattern, Regime, Statistical, Microstructure). These are calculated over the OHLCV data to serve as signals or features.
**Important Function**: `calculate_all_indicators`
```python
def calculate_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menjalankan SEMUA fungsi indikator di atas dan menggabungkan
    hasilnya ke dalam satu DataFrame, siap dipakai sebagai fitur
    untuk algoritma klasik, ML, maupun DL.
    """
```

### 4. `smc_liquidity.py` (Smart Money Concepts)
**Purpose**: Extracts institutional trading concepts (SMC) to capture market maker dynamics, such as stop hunts and fair value gaps.
**Important Function**: `calculate_smc_features`
```python
def calculate_smc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung fitur Smart Money Concepts (SMC):
    1. Liquidity Sweeps (Stop Hunts) - Sweep Low & Sweep High
    2. Fair Value Gaps (FVG) - Bullish & Bearish
    3. Premium / Discount Zone (Diskon vs Mahal)
    """
```

### 5. `features.py` (Feature Engineering Pipeline)
**Purpose**: The central hub that constructs the final machine learning dataset. It builds the complete DataFrame, drops raw price columns (to ensure stationarity), cleans NaNs, applies chronological train/val/test splits, and performs RobustScaling.
**Important Functions**:
- `build_feature_dataframe`: Merges the labeled data with macroscopic 1D context, calculated indicators, SMC features, and optionally deep learning vision scores.
- `chronological_split`: Ensures no future data leakage.
```python
def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float   = VAL_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data secara kronologis (berdasarkan tanggal).
    Train/Val: Data sebelum 1 Maret 2026
    Test: Data mulai 1 Maret 2026 (sisanya).
    """
```
- `fit_and_scale`: Uses `RobustScaler` fit strictly on the train set.
```python
def fit_and_scale(
    train: pd.DataFrame,
    val:   pd.DataFrame,
    test:  pd.DataFrame,
    feature_cols: list,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RobustScaler]:
    """
    Fit RobustScaler pada train set → transform train, val, test.
    Lebih tahan terhadap outlier (crypto sangat volatile!).
    """
```

## Summary of Feature Engineering Pipeline
The pipeline ensures that all ML models are trained on stationary, normalized, and lookahead-bias-free features. Time-series integrity is carefully maintained via chronological splitting and scaling parameters derived only from the training period.
