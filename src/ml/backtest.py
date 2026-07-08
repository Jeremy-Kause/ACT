"""
================================================================================
CRYPTO AI — BACKTESTING ENGINE (Paper Trading Offline)
================================================================================
Modul  : backtest.py
Tujuan : Simulasi trading offline menggunakan model entry yang sudah di-train.
         Menjawab pertanyaan sesungguhnya: "Apakah model ini menghasilkan uang?"

Arsitektur Simulasi:
    ┌─────────────────────────────────────────────────────────────────┐
    │  Layer 1: Market Regime Filter  → (belum aktif, Phase 2)        │
    │  Layer 2: Entry Signal Model    → model.predict_proba()         │
    │  Layer 3: Exit Management       → ATR-based SL/TP + Timeout     │
    └─────────────────────────────────────────────────────────────────┘

    Untuk setiap candle di test period:
    1. Jika TIDAK ada posisi terbuka:
       - Model memprediksi probabilitas BUY
       - Jika proba >= threshold → ENTER posisi
       - Entry price = close candle saat itu (+ slippage)
       - Set TP = entry + TP_MULT × ATR
       - Set SL = entry - SL_MULT × ATR
       - Set countdown = MAX_HOLD candle

    2. Jika ADA posisi terbuka:
       - Cek high candle >= TP → EXIT di TP (win)
       - Cek low candle  <= SL → EXIT di SL (loss)
       - Cek timeout habis     → EXIT di close (timeout)
       - Prioritas: SL dulu (konservatif, matching labeling.py)

    3. Setelah semua candle selesai:
       - Hitung metrics: Return, Sharpe, Drawdown, Win Rate, Profit Factor
       - Bandingkan dengan Buy-and-Hold benchmark
       - Generate laporan dan chart

Biaya Trading:
    Fee      = 0.1% per sisi (beli + jual = 0.2% round trip)
    Slippage = 0.05% per sisi (estimasi market impact)

Usage:
    python backtest.py                          # Backtest semua koin
    python backtest.py --coin BTC               # Satu koin saja
    python backtest.py --capital 5000            # Modal awal $5000
    python backtest.py --threshold 0.45          # Threshold prediksi
    python backtest.py --combined                # Pakai COMBINED model
    python backtest.py --fee 0.075 --slippage 0  # Custom fee, tanpa slippage
================================================================================
"""

import argparse
import io
import json
import sys
import warnings
from dataclasses import dataclass, field, asdict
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

# Import modul proyek
from src.core.features import load_features, FEATURES_DIR
from src.core.get_data import load_coin_data
from src.core.indicators import calculate_atr, calculate_swing_low, calculate_sma, calculate_choppiness_index
from src.ml.train_entry import load_entry_model

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================================
# KONFIGURASI
# ============================================================================

COINS        = ["BTC", "BNB", "SOL", "XRP", "ETH", "ADA", "DOGE"]
MODEL_DIR    = Path("models")
REPORT_DIR   = Path("reports/backtest")
INTERVAL     = "4h"

# --- Trading Parameters ---
INITIAL_CAPITAL = 10000.0   # Modal per koin (USD)
FEE_RATE        = 0.001     # 0.1% per sisi (Binance spot default)
SLIPPAGE_RATE   = 0.0005    # 0.05% per sisi (market impact estimation)
THRESHOLD       = 0.55      # Probabilitas minimum untuk BUY signal

# --- Risk-Based Position Sizing (menggantikan CAPITAL_PER_TRADE) ---
# DEPRECATED: CAPITAL_PER_TRADE = 1000.0 → Digantikan oleh RISK_PCT.
# Alasan: Alokasi tetap $500-$1000/trade mengabaikan volatilitas koin.
# Dengan risk-based sizing, setiap trade merisikokan persentase modal
# yang konsisten, dan position size otomatis menyesuaikan volatilitas.
RISK_PCT                = 0.01   # 1% risiko per trade (dari modal per koin)
MAX_CAPITAL_EXPOSURE_PCT = 0.60  # Maks 60% modal terikat di posisi terbuka

# --- Adaptive Stop Loss ---
# DEPRECATED: SL_MULT = 1.0 → Digantikan oleh formula adaptif.
# Alasan: SL kaku 1.0×ATR terlalu sempit — 57.9% SL hits terjadi
# dalam ≤3 candle. Formula baru menggunakan swing low sebagai anchor.
SL_ATR_FLOOR   = 1.0    # Minimum SL distance = 1.0× ATR
SL_ATR_CAP     = 2.5    # Maksimum SL distance = 2.5× ATR
SL_BUFFER_PCT  = 0.001  # 0.1% buffer di bawah swing low
SWING_LOOKBACK = 5      # Lookback candle untuk swing low

# --- Layer 1 Hard Filters ---
REQUIRE_MACRO_BULLISH = True   # Wajib ON: terbukti memotong DD dari -33.6% → -14.5%
MAX_CHOPPINESS        = 50.0   # Blok trade jika market ranging

# --- Exit Parameters ---
TP_MULT         = 3.5       # TP dinamis: Entry + (3.5 * ATR)
MAX_HOLD        = 20        # Maksimum hold time (candle)


# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Trade:
    """Representasi satu trade tunggal."""
    trade_id:       int
    coin:           str
    entry_time:     str       # ISO format timestamp
    exit_time:      str
    entry_price:    float
    exit_price:     float
    quantity:       float     # Jumlah koin yang dibeli
    capital_used:   float     # Modal yang dipakai (sebelum fee)
    entry_fee:      float
    exit_fee:       float
    pnl_gross:      float     # PnL sebelum fee
    pnl_net:        float     # PnL setelah fee
    return_pct:     float     # Return % (net)
    exit_reason:    str       # "tp" | "sl" | "timeout"
    hold_candles:   int       # Berapa candle posisi ditahan
    atr_at_entry:   float
    proba:          float     # Probabilitas BUY saat entry


@dataclass
class BacktestResult:
    """Hasil lengkap satu backtest run."""
    coin:             str
    model_type:       str     # "per-coin" | "combined"
    threshold:        float
    initial_capital:  float
    final_capital:    float
    total_return_pct: float
    n_trades:         int
    n_wins:           int
    n_losses:         int
    win_rate:         float
    avg_win_pct:      float
    avg_loss_pct:     float
    profit_factor:    float   # Sum(wins) / Sum(losses)
    max_drawdown_pct: float
    sharpe_ratio:     float
    avg_hold_candles: float
    # Adaptive sizing metrics (replaces max_concurrent_trades)
    avg_position_size:        float = 0.0   # Mean capital_used per trade
    avg_sl_distance_atr:      float = 0.0   # Mean SL distance in ATR units
    peak_active_capital_used: float = 0.0   # Max simultaneous $ exposure
    capital_utilization_pct:  float = 0.0
    signals_rejected_no_capital: int = 0
    # Breakdown per exit reason
    n_tp:             int = 0
    n_sl:             int = 0
    n_timeout:        int = 0
    # Benchmark
    buyhold_return_pct: float = 0.0
    alpha_pct:          float = 0.0   # Strategy return - Buy&Hold return
    # Period
    start_date:       str = ""
    end_date:         str = ""
    total_candles:    int = 0
    # Trade list
    trades:           list = field(default_factory=list)
    # Equity curve
    equity_curve:     list = field(default_factory=list)


# ============================================================================
# STEP 1 — LOAD DATA UNTUK BACKTEST
# ============================================================================

def load_backtest_data(
    coin:      str,
    model_type: str = "per-coin",
) -> dict:
    """
    Load semua data yang dibutuhkan untuk backtest satu koin.

    Returns dict dengan:
        X_test       : DataFrame fitur (scaled) untuk prediksi
        y_test       : Series label aktual
        meta_test    : DataFrame dengan open_time
        df_raw       : DataFrame OHLCV mentah (full timeline)
        atr_series   : Series ATR-14 pada raw data
        model        : XGBClassifier yang sudah trained
    """
    # Load model
    model_name = "COMBINED" if model_type == "combined" else coin
    model = load_entry_model(model_name)

    # Load test features dan metadata
    X_test, y_test = load_features(coin, "test")
    meta_path = FEATURES_DIR / f"{coin}_meta_test.parquet"
    meta_test = pd.read_parquet(meta_path)

    # Load raw OHLCV data (full timeline)
    df_raw = load_coin_data(coin, INTERVAL)
    df_raw = df_raw.sort_values("open_time").reset_index(drop=True)

    # Hitung ATR-14 pada raw data
    atr_series = calculate_atr(df_raw, period=14)
    df_raw["atr_14"] = atr_series

    # Hitung raw macro dan chop
    df_raw["sma_200"] = calculate_sma(df_raw, period=200)
    df_raw["choppiness"] = calculate_choppiness_index(df_raw)

    return {
        "X_test":    X_test,
        "y_test":    y_test,
        "meta_test": meta_test,
        "df_raw":    df_raw,
        "model":     model,
    }


# ============================================================================
# STEP 2 — SIMULASI TRADING
# ============================================================================

def calculate_sl_price(
    entry_price: float,
    atr: float,
    swing_low: float,
    sl_buffer_pct: float = SL_BUFFER_PCT,
    sl_atr_floor: float = SL_ATR_FLOOR,
    sl_atr_cap: float = SL_ATR_CAP,
) -> tuple[float, float]:
    """
    Adaptive Stop Loss — menghitung sl_price dan sl_distance.

    Formula:
        sl_distance = min(max(sl_atr_floor×atr, entry - swing_low×(1-buffer)), sl_atr_cap×atr)
        sl_price    = entry - sl_distance

    Returns:
        (sl_price, sl_distance)
    """
    floor_dist = sl_atr_floor * atr

    if np.isnan(swing_low) or swing_low <= 0:
        # NaN fallback: use ATR floor only
        sl_distance = floor_dist
    else:
        swing_dist = entry_price - swing_low * (1 - sl_buffer_pct)
        sl_distance = max(floor_dist, swing_dist)

    # Hard cap at sl_atr_cap × ATR
    cap_dist = sl_atr_cap * atr
    sl_distance = min(sl_distance, cap_dist)

    # Guard clause
    if sl_distance <= 0:
        warnings.warn(
            f"Invalid sl_distance={sl_distance:.6f} for entry={entry_price:.2f}, "
            f"atr={atr:.6f}, swing_low={swing_low}. Falling back to ATR floor."
        )
        sl_distance = floor_dist if floor_dist > 0 else atr * 1.5

    sl_price = entry_price - sl_distance
    return sl_price, sl_distance


def simulate_trading(
    predictions:    np.ndarray,   # Probabilitas BUY per candle
    meta_test:      pd.DataFrame, # Timestamps test period
    df_raw:         pd.DataFrame, # Full OHLCV + ATR
    coin:           str,
    macro_flags:    np.ndarray = None,
    choppiness_flags: np.ndarray = None,
    threshold:      float = THRESHOLD,
    initial_capital: float = INITIAL_CAPITAL,
    fee_rate:       float = FEE_RATE,
    slippage_rate:  float = SLIPPAGE_RATE,
    tp_mult:        float = TP_MULT,
    max_hold:       int   = MAX_HOLD,
    require_macro_bullish: bool  = REQUIRE_MACRO_BULLISH,
    max_choppiness:        float = MAX_CHOPPINESS,
    # --- Adaptive sizing (new) ---
    risk_pct:              float = RISK_PCT,
    max_capital_exposure_pct: float = MAX_CAPITAL_EXPOSURE_PCT,
    sl_atr_floor:          float = SL_ATR_FLOOR,
    sl_atr_cap:            float = SL_ATR_CAP,
    sl_buffer_pct:         float = SL_BUFFER_PCT,
    swing_lookback:        int   = SWING_LOOKBACK,
    # --- DEPRECATED (backward compat) ---
    capital_per_trade:     float = None,
) -> tuple:
    """
    Mesin simulasi trading utama dengan Adaptive SL & Risk-Based Position Sizing.

    Perubahan vs versi lama:
    - SL dihitung per-trade: max(1.5×ATR, swing_low_5c), cap 3×ATR
    - Qty dihitung dari risk budget: qty = risk_dollar / sl_distance
    - Capital exposure cap (60%) menggantikan max_concurrent_trades

    Returns:
        (trades, equity_curve, metrics)
    """
    # Deprecation warning
    if capital_per_trade is not None:
        warnings.warn(
            "capital_per_trade is DEPRECATED. Use risk_pct instead. "
            "Position sizing is now calculated from risk budget and SL distance.",
            DeprecationWarning, stacklevel=2
        )

    # Map test timestamps ke indices di raw data
    raw_times = df_raw["open_time"].values

    test_indices = []
    time_to_raw_idx = {}
    for i, t in enumerate(raw_times):
        time_to_raw_idx[t] = i

    for t in meta_test["open_time"].values:
        if t in time_to_raw_idx:
            test_indices.append(time_to_raw_idx[t])
        else:
            diffs = np.abs(raw_times.astype("int64") - np.int64(pd.Timestamp(t).value))
            test_indices.append(np.argmin(diffs))

    # Arrays untuk simulasi
    raw_high   = df_raw["high"].values
    raw_low    = df_raw["low"].values
    raw_close  = df_raw["close"].values
    raw_atr    = df_raw["atr_14"].values
    n_raw      = len(df_raw)

    # Pre-compute swing low series (Task 3.3)
    swing_low_series = calculate_swing_low(df_raw, lookback=swing_lookback).values

    # State
    capital = initial_capital
    active_trades = []
    completed_trades = []
    equity_curve = []
    trade_id = 0

    # Tracking (adaptive sizing metrics)
    active_capital_used = 0.0        # Dollar tracker (replaces slot count)
    peak_active_capital_used = 0.0   # Peak simultaneous exposure
    signals_rejected_no_capital = 0
    risk_dollar = initial_capital * risk_pct
    all_capital_used = []            # For avg_position_size
    all_sl_distance_atr = []         # For avg_sl_distance_atr
    utilization_history = []

    start_raw_idx = test_indices[0] if test_indices else 0
    end_raw_idx = test_indices[-1] if test_indices else -1

    raw_idx_to_test_pos = {idx: pos for pos, idx in enumerate(test_indices)}
    max_exposure = initial_capital * max_capital_exposure_pct

    for raw_idx in range(start_raw_idx, end_raw_idx + 1):
        current_time = raw_times[raw_idx]

        if raw_idx in raw_idx_to_test_pos:
            test_pos = raw_idx_to_test_pos[raw_idx]
            proba = predictions[test_pos] if test_pos < len(predictions) else 0.0
            is_bull = macro_flags[raw_idx] if macro_flags is not None and raw_idx < len(macro_flags) else 1
            chop_val = choppiness_flags[raw_idx] if choppiness_flags is not None and raw_idx < len(choppiness_flags) else 0.0
        else:
            proba = 0.0
            is_bull = 0
            chop_val = 100.0

        # === EXIT CONDITIONS (processed first — frees capital) ===
        surviving_trades = []
        for t in active_trades:
            t["hold_countdown"] -= 1
            candle_high = raw_high[raw_idx]
            candle_low  = raw_low[raw_idx]
            candle_close = raw_close[raw_idx]

            exit_triggered = False
            exit_price = 0.0
            exit_reason = ""

            if candle_low <= t["sl_price"]:
                exit_price = t["sl_price"] * (1 - slippage_rate)
                exit_reason = "sl"
                exit_triggered = True
            elif candle_high >= t["tp_price"]:
                exit_price = t["tp_price"]
                exit_reason = "tp"
                exit_triggered = True
            elif t["hold_countdown"] <= 0:
                exit_price = candle_close * (1 - slippage_rate)
                exit_reason = "timeout"
                exit_triggered = True

            if exit_triggered:
                exit_fee = exit_price * t["quantity"] * fee_rate
                gross_revenue = exit_price * t["quantity"]
                pnl_gross = (exit_price - t["entry_price"]) * t["quantity"]
                pnl_net = pnl_gross - t["entry_fee_paid"] - exit_fee

                capital += (gross_revenue - exit_fee)
                capital = max(capital, 0.0)

                # Release capital (Task 4.3)
                active_capital_used -= t["capital_used"]
                active_capital_used = max(active_capital_used, 0.0)

                trade_obj = Trade(
                    trade_id=t["trade_id"],
                    coin=coin,
                    entry_time=str(pd.Timestamp(t["entry_time"])),
                    exit_time=str(pd.Timestamp(current_time)),
                    entry_price=round(t["entry_price"], 6),
                    exit_price=round(exit_price, 6),
                    quantity=round(t["quantity"], 8),
                    capital_used=round(t["capital_used"], 2),
                    entry_fee=round(t["entry_fee_paid"], 4),
                    exit_fee=round(exit_fee, 4),
                    pnl_gross=round(pnl_gross, 4),
                    pnl_net=round(pnl_net, 4),
                    return_pct=round(pnl_net / t["capital_used"] * 100, 4) if t["capital_used"] > 0 else 0.0,
                    exit_reason=exit_reason,
                    hold_candles=max_hold - t["hold_countdown"],
                    atr_at_entry=round(t["entry_atr"], 6),
                    proba=round(t["entry_proba"], 4),
                )
                completed_trades.append(trade_obj)
            else:
                surviving_trades.append(t)

        active_trades = surviving_trades

        # === ENTRY CONDITIONS ===
        macro_ok = (not require_macro_bullish) or (is_bull == 1)
        chop_ok  = chop_val <= max_choppiness
        if proba >= threshold and macro_ok and chop_ok:
            candle_close = raw_close[raw_idx]
            candle_atr = raw_atr[raw_idx]

            if not (np.isnan(candle_atr) or candle_atr <= 0) and (n_raw - raw_idx - 1 >= 1):
                entry_price = candle_close * (1 + slippage_rate)

                # Adaptive SL (Task 3.4)
                swing_low_val = swing_low_series[raw_idx]
                sl_price, sl_distance = calculate_sl_price(
                    entry_price, candle_atr, swing_low_val,
                    sl_buffer_pct=sl_buffer_pct,
                    sl_atr_floor=sl_atr_floor,
                    sl_atr_cap=sl_atr_cap,
                )

                # Guard: skip if sl_distance invalid
                if sl_distance <= 0:
                    continue

                # Risk-based position sizing (Task 3.5, 3.6)
                qty = risk_dollar / sl_distance
                this_capital_used = qty * entry_price
                entry_fee_paid = this_capital_used * fee_rate
                qty = (this_capital_used - entry_fee_paid) / entry_price

                # Capital exposure cap check (Task 4.2)
                if active_capital_used + this_capital_used > max_exposure:
                    signals_rejected_no_capital += 1
                    continue

                # Check sufficient free cash
                if capital < this_capital_used:
                    signals_rejected_no_capital += 1
                    continue

                capital -= this_capital_used
                active_capital_used += this_capital_used
                trade_id += 1

                # Track metrics
                all_capital_used.append(this_capital_used)
                all_sl_distance_atr.append(sl_distance / candle_atr)

                active_trades.append({
                    "trade_id": trade_id,
                    "entry_time": current_time,
                    "entry_price": entry_price,
                    "quantity": qty,
                    "capital_used": this_capital_used,
                    "entry_fee_paid": entry_fee_paid,
                    "entry_atr": candle_atr,
                    "entry_proba": proba,
                    "tp_price": entry_price + tp_mult * candle_atr,
                    "sl_price": sl_price,
                    "hold_countdown": max_hold
                })

        # Track peak exposure
        if active_capital_used > peak_active_capital_used:
            peak_active_capital_used = active_capital_used

        utilization_history.append(active_capital_used / initial_capital * 100)

        current_close = raw_close[raw_idx]
        unrealized_value = sum((current_close * t["quantity"]) * (1 - fee_rate) for t in active_trades)
        current_equity = capital + unrealized_value

        equity_curve.append({
            "time": str(pd.Timestamp(current_time)),
            "equity": round(current_equity, 2),
            "in_position": len(active_trades) > 0,
        })

    # Force close remaining
    for t in active_trades:
        last_idx = test_indices[-1] if test_indices else n_raw - 1
        exit_price = raw_close[last_idx] * (1 - slippage_rate)
        exit_fee = exit_price * t["quantity"] * fee_rate
        pnl_gross = (exit_price - t["entry_price"]) * t["quantity"]
        pnl_net = pnl_gross - t["entry_fee_paid"] - exit_fee

        capital += (exit_price * t["quantity"]) - exit_fee
        capital = max(capital, 0.0)
        active_capital_used -= t["capital_used"]

        trade_obj = Trade(
            trade_id=t["trade_id"],
            coin=coin,
            entry_time=str(pd.Timestamp(t["entry_time"])),
            exit_time=str(pd.Timestamp(raw_times[last_idx])),
            entry_price=round(t["entry_price"], 6),
            exit_price=round(exit_price, 6),
            quantity=round(t["quantity"], 8),
            capital_used=round(t["capital_used"], 2),
            entry_fee=round(t["entry_fee_paid"], 4),
            exit_fee=round(exit_fee, 4),
            pnl_gross=round(pnl_gross, 4),
            pnl_net=round(pnl_net, 4),
            return_pct=round(pnl_net / t["capital_used"] * 100, 4) if t["capital_used"] > 0 else 0.0,
            exit_reason="forced_close",
            hold_candles=max_hold - t["hold_countdown"],
            atr_at_entry=round(t["entry_atr"], 6),
            proba=round(t["entry_proba"], 4),
        )
        completed_trades.append(trade_obj)

    avg_utilization = sum(utilization_history) / len(utilization_history) if utilization_history else 0.0

    metrics = {
        "avg_position_size": np.mean(all_capital_used) if all_capital_used else 0.0,
        "avg_sl_distance_atr": np.mean(all_sl_distance_atr) if all_sl_distance_atr else 0.0,
        "peak_active_capital_used": peak_active_capital_used,
        "capital_utilization_pct": avg_utilization,
        "signals_rejected_no_capital": signals_rejected_no_capital
    }

    return completed_trades, equity_curve, metrics


# ============================================================================
# STEP 3 — KALKULASI METRIK
# ============================================================================

def calculate_metrics(
    trades:          list[Trade],
    equity_curve:    list[dict],
    sim_metrics:     dict,
    initial_capital: float,
    df_raw:          pd.DataFrame,
    test_indices:    list[int],
    coin:            str,
    model_type:      str,
    threshold:       float,
) -> BacktestResult:
    """
    Hitung semua metrik trading dari daftar trades dan equity curve.
    """
    n_trades = len(trades)

    if n_trades == 0:
        # Tidak ada trade
        first_idx = test_indices[0] if test_indices else 0
        last_idx = test_indices[-1] if test_indices else len(df_raw) - 1
        start_price = df_raw["close"].iloc[first_idx]
        end_price = df_raw["close"].iloc[last_idx]
        bh_return = (end_price - start_price) / start_price * 100

        return BacktestResult(
            coin=coin, model_type=model_type, threshold=threshold,
            initial_capital=initial_capital, final_capital=initial_capital,
            total_return_pct=0.0, n_trades=0, n_wins=0, n_losses=0,
            win_rate=0.0, avg_win_pct=0.0, avg_loss_pct=0.0,
            profit_factor=0.0, max_drawdown_pct=0.0, sharpe_ratio=0.0,
            avg_hold_candles=0.0, 
            avg_position_size=0.0,
            avg_sl_distance_atr=0.0,
            peak_active_capital_used=0.0,
            capital_utilization_pct=0.0,
            signals_rejected_no_capital=sim_metrics.get("signals_rejected_no_capital", 0),
            n_tp=0, n_sl=0, n_timeout=0,
            buyhold_return_pct=round(bh_return, 2), alpha_pct=round(-bh_return, 2),
            start_date=str(df_raw["open_time"].iloc[first_idx]),
            end_date=str(df_raw["open_time"].iloc[last_idx]),
            total_candles=len(test_indices),
        )

    # --- Basic Stats ---
    final_capital = equity_curve[-1]["equity"] if equity_curve else initial_capital
    total_return = (final_capital - initial_capital) / initial_capital * 100

    wins = [t for t in trades if t.pnl_net > 0]
    losses = [t for t in trades if t.pnl_net <= 0]
    n_wins = len(wins)
    n_losses = len(losses)
    win_rate = n_wins / n_trades * 100 if n_trades > 0 else 0.0

    avg_win = np.mean([t.return_pct for t in wins]) if wins else 0.0
    avg_loss = np.mean([t.return_pct for t in losses]) if losses else 0.0

    # Profit Factor = Gross Profit / Gross Loss
    total_profit = sum(t.pnl_net for t in wins) if wins else 0.0
    total_loss = abs(sum(t.pnl_net for t in losses)) if losses else 0.001
    profit_factor = total_profit / total_loss if total_loss > 0 else float("inf")

    # Exit reason breakdown
    n_tp = sum(1 for t in trades if t.exit_reason == "tp")
    n_sl = sum(1 for t in trades if t.exit_reason == "sl")
    n_timeout = sum(1 for t in trades if t.exit_reason in ("timeout", "forced_close"))

    avg_hold = np.mean([t.hold_candles for t in trades])

    # --- Max Drawdown ---
    equities = [e["equity"] for e in equity_curve]
    if equities:
        peak = equities[0]
        max_dd = 0.0
        for eq in equities:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak * 100 if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd
    else:
        max_dd = 0.0

    # --- Sharpe Ratio ---
    # Annualized dari periodic equity returns (per candle)
    equities = [e["equity"] for e in equity_curve]
    if len(equities) > 1:
        periodic_returns = np.diff(equities) / equities[:-1]
        avg_ret = np.mean(periodic_returns)
        std_ret = np.std(periodic_returns, ddof=1)
        if std_ret > 0:
            # Estimasi 2190 candle per tahun untuk interval 4h
            sharpe = avg_ret / std_ret * np.sqrt(2190)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0

    # --- Buy & Hold Benchmark ---
    first_idx = test_indices[0] if test_indices else 0
    last_idx = test_indices[-1] if test_indices else len(df_raw) - 1
    start_price = df_raw["close"].iloc[first_idx]
    end_price = df_raw["close"].iloc[last_idx]
    bh_return = (end_price - start_price) / start_price * 100

    # --- Period ---
    start_date = str(df_raw["open_time"].iloc[first_idx])
    end_date = str(df_raw["open_time"].iloc[last_idx])

    return BacktestResult(
        coin=coin,
        model_type=model_type,
        threshold=threshold,
        initial_capital=round(initial_capital, 2),
        final_capital=round(final_capital, 2),
        total_return_pct=round(total_return, 2),
        n_trades=n_trades,
        n_wins=n_wins,
        n_losses=n_losses,
        win_rate=round(win_rate, 2),
        avg_win_pct=round(avg_win, 2),
        avg_loss_pct=round(avg_loss, 2),
        profit_factor=round(profit_factor, 4),
        max_drawdown_pct=round(max_dd, 2),
        sharpe_ratio=round(sharpe, 4),
        avg_hold_candles=round(avg_hold, 1),
        avg_position_size=round(sim_metrics.get("avg_position_size", 0.0), 2),
        avg_sl_distance_atr=round(sim_metrics.get("avg_sl_distance_atr", 0.0), 2),
        peak_active_capital_used=round(sim_metrics.get("peak_active_capital_used", 0.0), 2),
        capital_utilization_pct=round(sim_metrics.get("capital_utilization_pct", 0.0), 2),
        signals_rejected_no_capital=sim_metrics.get("signals_rejected_no_capital", 0),
        n_tp=n_tp,
        n_sl=n_sl,
        n_timeout=n_timeout,
        buyhold_return_pct=round(bh_return, 2),
        alpha_pct=round(total_return - bh_return, 2),
        start_date=start_date,
        end_date=end_date,
        total_candles=len(test_indices),
        trades=[asdict(t) for t in trades],
        equity_curve=equity_curve,
    )


# ============================================================================
# STEP 4 — LAPORAN CONSOLE
# ============================================================================

def print_backtest_report(result: BacktestResult):
    """Cetak laporan backtest ke console."""
    r = result
    print(f"\n  {'═'*60}")
    print(f"  📊 BACKTEST REPORT — {r.coin}/USDT")
    print(f"  {'═'*60}")
    print(f"  Model       : {r.model_type}")
    print(f"  Threshold   : {r.threshold}")
    print(f"  Period      : {r.start_date[:10]} → {r.end_date[:10]}")
    print(f"  Candles     : {r.total_candles:,}")

    print(f"\n  ┌─ Capital ───────────────────────────────────")
    print(f"  │  Initial    : ${r.initial_capital:,.2f}")
    print(f"  │  Final      : ${r.final_capital:,.2f}")
    print(f"  │  Return     : {r.total_return_pct:+.2f}%")
    print(f"  │  B&H Return : {r.buyhold_return_pct:+.2f}%")
    print(f"  │  Alpha      : {r.alpha_pct:+.2f}%"
          f"  {'✅' if r.alpha_pct > 0 else '❌'}")
    print(f"  └──────────────────────────────────────────────")

    print(f"\n  ┌─ Trading Stats ─────────────────────────────")
    print(f"  │  Total Trades    : {r.n_trades}")
    print(f"  │  Wins / Losses   : {r.n_wins} / {r.n_losses}")
    print(f"  │  Win Rate        : {r.win_rate:.1f}%")
    print(f"  │  Avg Win         : {r.avg_win_pct:+.2f}%")
    print(f"  │  Avg Loss        : {r.avg_loss_pct:+.2f}%")
    print(f"  │  Profit Factor   : {r.profit_factor:.2f}"
          f"  {'✅ >1' if r.profit_factor > 1 else '❌ <1'}")
    print(f"  │  Avg Hold        : {r.avg_hold_candles:.1f} candle"
          f" ({r.avg_hold_candles * 4:.0f}h)")
    print(f"  │  Avg Position $  : ${r.avg_position_size:,.0f}")
    print(f"  │  Avg SL Distance : {r.avg_sl_distance_atr:.2f}x ATR")
    print(f"  │  Peak Exposure   : ${r.peak_active_capital_used:,.0f}")
    print(f"  │  Capital Util    : {r.capital_utilization_pct:.1f}%")
    print(f"  │  Rejected (No $) : {r.signals_rejected_no_capital}")
    print(f"  └──────────────────────────────────────────────")

    print(f"\n  ┌─ Exit Breakdown ─────────────────────────────")
    if r.n_trades > 0:
        print(f"  │  Take Profit (TP) : {r.n_tp:>4}"
              f"  ({r.n_tp / r.n_trades * 100:5.1f}%)")
        print(f"  │  Stop Loss (SL)   : {r.n_sl:>4}"
              f"  ({r.n_sl / r.n_trades * 100:5.1f}%)")
        print(f"  │  Timeout          : {r.n_timeout:>4}"
              f"  ({r.n_timeout / r.n_trades * 100:5.1f}%)")
    else:
        print(f"  │  No trades executed.")
    print(f"  └──────────────────────────────────────────────")

    print(f"\n  ┌─ Risk Metrics ────────────────────────────────")
    print(f"  │  Max Drawdown   : {r.max_drawdown_pct:.2f}%")
    print(f"  │  Sharpe Ratio   : {r.sharpe_ratio:.4f}"
          f"  {'✅' if r.sharpe_ratio > 0.5 else '⚡' if r.sharpe_ratio > 0 else '❌'}")
    print(f"  └──────────────────────────────────────────────")
    print(f"  {'═'*60}")

    # Interpretasi
    if r.n_trades == 0:
        print(f"\n  ⚠  Tidak ada trade! Coba turunkan threshold.")
    elif r.total_return_pct > 0 and r.profit_factor > 1:
        print(f"\n  ✅ Model PROFITABLE pada test period!")
        if r.alpha_pct > 0:
            print(f"     Dan mengalahkan Buy & Hold sebesar {r.alpha_pct:+.2f}%!")
        else:
            print(f"     Tapi belum mengalahkan Buy & Hold ({r.alpha_pct:+.2f}%).")
    elif r.total_return_pct > 0:
        print(f"\n  ⚡ Model menghasilkan profit, tapi Profit Factor < 1.")
        print(f"     Perlu investigasi distribusi win/loss.")
    else:
        print(f"\n  ❌ Model RUGI pada test period ({r.total_return_pct:+.2f}%).")
        print(f"     Pertimbangkan: tune threshold, retrain, atau cek regime shift.")


def print_trade_log(trades: list[Trade], max_show: int = 20):
    """Cetak daftar trade ke console."""
    if not trades:
        print("\n  📋 No trades to display.")
        return

    n = len(trades)
    show = min(n, max_show)

    print(f"\n  📋 Trade Log ({show}/{n} trades shown):")
    print(f"  {'#':<4} {'Entry':<12} {'Exit':<12} {'Entry$':<10} {'Exit$':<10} "
          f"{'PnL$':<9} {'Ret%':<8} {'Reason':<8} {'Hold':<5}")
    print(f"  {'─'*80}")

    for t in trades[:show]:
        pnl_color = "+" if t.pnl_net > 0 else ""
        print(f"  {t.trade_id:<4} {t.entry_time[5:16]:<12} {t.exit_time[5:16]:<12} "
              f"{t.entry_price:<10.2f} {t.exit_price:<10.2f} "
              f"{pnl_color}{t.pnl_net:<8.2f} {pnl_color}{t.return_pct:<7.2f}% "
              f"{t.exit_reason:<8} {t.hold_candles:<5}")

    if n > max_show:
        print(f"  ... ({n - max_show} more trades)")


# ============================================================================
# STEP 5 — VISUALISASI
# ============================================================================

def plot_backtest(result: BacktestResult, out_dir: Path):
    """
    Generate chart backtest:
    1. Equity curve vs Buy & Hold
    2. Drawdown over time
    3. Trade distribution (PnL histogram)
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠  matplotlib tidak tersedia, skip chart.")
        return

    if not result.equity_curve or not result.trades:
        print("  ⚠  Tidak cukup data untuk chart.")
        return

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), height_ratios=[3, 1, 1])
    fig.suptitle(
        f"{result.coin}/USDT — Backtest Report "
        f"(Return: {result.total_return_pct:+.2f}% | "
        f"B&H: {result.buyhold_return_pct:+.2f}%)",
        fontsize=14, fontweight="bold"
    )

    # --- Panel 1: Equity Curve ---
    ax = axes[0]
    eq_df = pd.DataFrame(result.equity_curve)
    eq_df["time"] = pd.to_datetime(eq_df["time"])

    ax.plot(eq_df["time"], eq_df["equity"], color="#2196F3", linewidth=1.5,
            label=f"Strategy ({result.total_return_pct:+.2f}%)")
    ax.axhline(y=result.initial_capital, color="gray", linestyle="--",
               alpha=0.5, label="Initial Capital")

    # Buy & Hold line
    initial_eq = eq_df["equity"].iloc[0]
    bh_factor = 1 + result.buyhold_return_pct / 100
    bh_start = result.initial_capital
    bh_end = bh_start * bh_factor
    n_points = len(eq_df)
    bh_line = np.linspace(bh_start, bh_end, n_points)
    ax.plot(eq_df["time"], bh_line, color="#FF9800", linewidth=1,
            linestyle="--", alpha=0.7,
            label=f"Buy & Hold ({result.buyhold_return_pct:+.2f}%)")

    # Mark trades
    for t_dict in result.trades:
        color = "#4CAF50" if t_dict["pnl_net"] > 0 else "#F44336"
        ax.axvline(x=pd.Timestamp(t_dict["entry_time"]),
                   color=color, alpha=0.15, linewidth=0.8)

    ax.set_ylabel("Equity ($)")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    ax.set_title("Equity Curve")

    # --- Panel 2: Drawdown ---
    ax = axes[1]
    equities = eq_df["equity"].values
    peak = np.maximum.accumulate(equities)
    drawdown = (peak - equities) / peak * 100
    ax.fill_between(eq_df["time"], 0, -drawdown, color="#F44336", alpha=0.3)
    ax.plot(eq_df["time"], -drawdown, color="#F44336", linewidth=0.8)
    ax.set_ylabel("Drawdown (%)")
    ax.set_title(f"Drawdown (Max: {result.max_drawdown_pct:.2f}%)")
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Trade PnL Distribution ---
    ax = axes[2]
    if result.trades:
        pnls = [t["return_pct"] for t in result.trades]
        colors = ["#4CAF50" if p > 0 else "#F44336" for p in pnls]
        ax.bar(range(len(pnls)), pnls, color=colors, alpha=0.7, width=0.8)
        ax.axhline(y=0, color="gray", linewidth=0.8)
        ax.set_xlabel("Trade #")
        ax.set_ylabel("Return (%)")
        ax.set_title(f"Per-Trade Returns (Win Rate: {result.win_rate:.1f}%)")
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    chart_path = out_dir / f"{result.coin}_backtest.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  📊 Chart saved: {chart_path}")


# ============================================================================
# STEP 6 — SAVE REPORT
# ============================================================================

def save_backtest_report(result: BacktestResult, out_dir: Path):
    """Simpan laporan backtest sebagai JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Buat versi serializable (tanpa equity curve yang besar)
    report = asdict(result)
    # Simpan seluruh equity curve (tidak di-sample agar perhitungan DD portfolio akurat)
    report["equity_curve_sampled"] = result.equity_curve
    del report["equity_curve"]

    report_path = out_dir / f"{result.coin}_backtest_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"  📄 Report saved: {report_path}")


# ============================================================================
# PIPELINE UTAMA — SINGLE COIN
# ============================================================================

def run_backtest_single(
    coin:           str,
    model_type:     str   = "combined",
    threshold:      float = THRESHOLD,
    initial_capital: float = INITIAL_CAPITAL,
    risk_pct:       float = RISK_PCT,
    max_capital_exposure_pct: float = MAX_CAPITAL_EXPOSURE_PCT,
    fee_rate:       float = FEE_RATE,
    slippage_rate:  float = SLIPPAGE_RATE,
    require_macro_bullish: bool  = REQUIRE_MACRO_BULLISH,
    max_choppiness:        float = MAX_CHOPPINESS,
    # DEPRECATED
    capital_per_trade: float = None,
) -> BacktestResult:
    """
    Jalankan backtest lengkap untuk satu koin.
    """
    if capital_per_trade is not None:
        warnings.warn(
            "capital_per_trade is DEPRECATED in run_backtest_single. Use risk_pct.",
            DeprecationWarning, stacklevel=2
        )

    print(f"\n{'═'*65}")
    print(f"  🏦 BACKTEST: {coin}/USDT — Simulasi Trading Offline")
    print(f"{'═'*65}")
    print(f"  Model      : {model_type}")
    print(f"  Threshold  : {threshold}")
    print(f"  Capital    : ${initial_capital:,.2f}")
    print(f"  Risk/Trade : {risk_pct*100:.1f}% (${initial_capital * risk_pct:,.0f})")
    print(f"  Max Exposure: {max_capital_exposure_pct*100:.0f}%")
    print(f"  Fee        : {fee_rate * 100:.2f}% per side")
    print(f"  Slippage   : {slippage_rate * 100:.3f}% per side")
    print(f"  Hard Filter: macro_bullish={require_macro_bullish} | "
          f"max_chop={max_choppiness}")
    print(f"  SL Formula : max({SL_ATR_FLOOR}×ATR, swing_low_{SWING_LOOKBACK}c), "
          f"cap {SL_ATR_CAP}×ATR")
    print(f"  TP Rule    : {TP_MULT}×ATR | Timeout={MAX_HOLD} candle")

    # --- Load data ---
    print(f"\n  📂 Loading data...")
    data = load_backtest_data(coin, model_type)
    X_test = data["X_test"]
    y_test = data["y_test"]
    meta_test = data["meta_test"]
    df_raw = data["df_raw"]
    model = data["model"]

    print(f"     Test set   : {len(X_test):,} candles")
    print(f"     Raw data   : {len(df_raw):,} candles")
    print(f"     Actual BUY : {(y_test == 1).sum()} "
          f"({(y_test == 1).sum() / len(y_test) * 100:.1f}%)")

    # --- Predictions ---
    print(f"\n  🤖 Generating predictions...")
    y_proba = model.predict_proba(X_test)[:, 1]
    n_signals = (y_proba >= threshold).sum()
    print(f"     Signals (>={threshold})  : {n_signals} "
          f"({n_signals / len(y_proba) * 100:.1f}%)")

    # --- Simulate ---
    print(f"\n  ⚡ Running simulation...")

    # Build test_indices mapping
    test_times_set = set(meta_test["open_time"].values)
    raw_times = df_raw["open_time"].values
    time_to_raw_idx = {}
    for i, t in enumerate(raw_times):
        time_to_raw_idx[t] = i
    test_indices = []
    for t in meta_test["open_time"].values:
        if t in time_to_raw_idx:
            test_indices.append(time_to_raw_idx[t])
        else:
            diffs = np.abs(raw_times.astype("int64") -
                          np.int64(pd.Timestamp(t).value))
            test_indices.append(int(np.argmin(diffs)))

    macro_flags = (df_raw["close"] > df_raw["sma_200"]).astype(int).values
    choppiness_flags = df_raw["choppiness"].values

    trades, equity_curve, sim_metrics = simulate_trading(
        predictions=y_proba,
        meta_test=meta_test,
        df_raw=df_raw,
        coin=coin,
        macro_flags=macro_flags,
        choppiness_flags=choppiness_flags,
        threshold=threshold,
        initial_capital=initial_capital,
        risk_pct=risk_pct,
        max_capital_exposure_pct=max_capital_exposure_pct,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
        require_macro_bullish=require_macro_bullish,
        max_choppiness=max_choppiness,
    )

    print(f"     Trades executed: {len(trades)}")

    # --- Calculate metrics ---
    result = calculate_metrics(
        trades=trades,
        equity_curve=equity_curve,
        sim_metrics=sim_metrics,
        initial_capital=initial_capital,
        df_raw=df_raw,
        test_indices=test_indices,
        coin=coin,
        model_type=model_type,
        threshold=threshold,
    )

    # --- Report ---
    print_backtest_report(result)
    print_trade_log(trades)

    # --- Chart ---
    report_dir = REPORT_DIR / coin
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_backtest(result, report_dir)

    # --- Save ---
    save_backtest_report(result, REPORT_DIR)

    return result


# ============================================================================
# RINGKASAN AKHIR
# ============================================================================

def print_portfolio_summary(results: list[BacktestResult]):
    """Cetak ringkasan portfolio seluruh koin."""
    print(f"\n\n{'═'*75}")
    print("PORTFOLIO BACKTEST SUMMARY")
    print(f"{'═'*75}")
    print(f"{'Coin':<6} {'Capital':<10} {'Return%':<9} {'Trades':<7} "
          f"{'WinRate':<8} {'PF':<7} {'MaxDD':<7} {'Sharpe':<7} "
          f"{'B&H%':<8} {'Alpha':<7}")
    print(f"{'─'*75}")

    total_initial = 0
    total_final = 0

    for r in results:
        total_initial += r.initial_capital
        total_final += r.final_capital
        alpha_icon = "✅" if r.alpha_pct > 0 else "❌"
        print(
            f"{r.coin:<6} ${r.final_capital:<9,.0f} {r.total_return_pct:>+7.2f}% "
            f"{r.n_trades:<7} {r.win_rate:<7.1f}% {r.profit_factor:<7.2f} "
            f"{r.max_drawdown_pct:<6.1f}% {r.sharpe_ratio:<7.2f} "
            f"{r.buyhold_return_pct:>+7.2f}% {r.alpha_pct:>+6.2f}% {alpha_icon}"
        )

    portfolio_return = (total_final - total_initial) / total_initial * 100
    avg_bh = np.mean([r.buyhold_return_pct for r in results])
    total_trades = sum(r.n_trades for r in results)
    avg_wr = np.mean([r.win_rate for r in results if r.n_trades > 0])
    avg_pf = np.mean([r.profit_factor for r in results
                       if r.n_trades > 0 and r.profit_factor < 100])

    print(f"{'─'*75}")
    print(f"{'TOTAL':<6} ${total_final:<9,.0f} {portfolio_return:>+7.2f}% "
          f"{total_trades:<7} {avg_wr:<7.1f}% {avg_pf:<7.2f} "
          f"{'':6} {'':7} {avg_bh:>+7.2f}% "
          f"{portfolio_return - avg_bh:>+6.2f}%")
    print(f"{'═'*75}")

    # Verdikt
    n_profitable = sum(1 for r in results if r.total_return_pct > 0)
    n_alpha = sum(1 for r in results if r.alpha_pct > 0)

    print(f"\n  📊 Portfolio: ${total_initial:,.0f} → ${total_final:,.0f} "
          f"({portfolio_return:+.2f}%)")
    print(f"  📈 Profitable koin: {n_profitable}/{len(results)}")
    print(f"  🏆 Beat Buy&Hold  : {n_alpha}/{len(results)}")

    if portfolio_return > 0 and n_profitable >= len(results) // 2:
        print(f"\n  ✅ Portfolio secara keseluruhan PROFITABLE!")
        if n_alpha > len(results) // 2:
            print(f"     Dan mengalahkan Buy & Hold pada mayoritas koin!")
            print(f"\n     → Pertimbangkan untuk lanjut ke paper trading live (realtime.py)")
        else:
            print(f"     Tapi belum konsisten mengalahkan Buy & Hold.")
            print(f"     → Pertimbangkan: tune threshold, retrain dengan lebih banyak data")
    else:
        print(f"\n  ⚠  Portfolio belum konsisten profitable.")
        print(f"     → Pertimbangkan:")
        print(f"        1. Tune threshold (coba 0.40 atau 0.45)")
        print(f"        2. Retrain dengan data lebih panjang (3 tahun)")
        print(f"        3. Feature engineering tambahan")
        print(f"        4. Coba COMBINED model (python backtest.py --combined)")

    print(f"\n  📁 Reports saved to: {REPORT_DIR.absolute()}/")


# ============================================================================
# MULTI-THRESHOLD SWEEP
# ============================================================================

def threshold_sweep(
    coin:           str,
    model_type:     str   = "per-coin",
    initial_capital: float = INITIAL_CAPITAL,
) -> pd.DataFrame:
    """
    Jalankan backtest pada berbagai threshold untuk menemukan
    threshold optimal yang memaksimalkan profit.
    """
    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]

    print(f"\n  🔍 Threshold Sweep: {coin}/USDT")
    print(f"  {'Thresh':<8} {'Return%':<9} {'Trades':<7} {'WinRate':<8} "
          f"{'PF':<7} {'MaxDD':<7} {'Sharpe':<7} {'Alpha%':<8}")
    print(f"  {'─'*62}")

    rows = []
    for t in thresholds:
        # Suppress per-trade output during sweep
        import io as _io
        old_stdout = sys.stdout
        sys.stdout = _io.StringIO()
        try:
            r = run_backtest_single(coin, model_type, threshold=t,
                                    initial_capital=initial_capital)
        except Exception:
            sys.stdout = old_stdout
            continue
        sys.stdout = old_stdout

        rows.append({
            "threshold":  t,
            "return_pct": r.total_return_pct,
            "n_trades":   r.n_trades,
            "win_rate":   r.win_rate,
            "pf":         r.profit_factor,
            "max_dd":     r.max_drawdown_pct,
            "sharpe":     r.sharpe_ratio,
            "alpha":      r.alpha_pct,
        })
        best_marker = " ⭐" if r.alpha_pct > 0 and r.profit_factor > 1 else ""
        print(
            f"  {t:<8.2f} {r.total_return_pct:>+8.2f}% {r.n_trades:<7} "
            f"{r.win_rate:<7.1f}% {r.profit_factor:<7.2f} "
            f"{r.max_drawdown_pct:<6.1f}% {r.sharpe_ratio:<7.2f} "
            f"{r.alpha_pct:>+7.2f}%{best_marker}"
        )

    df = pd.DataFrame(rows)

    if not df.empty:
        # Rekomendasi threshold
        # Prioritas: profit_factor > 1, lalu return tertinggi
        profitable = df[df["pf"] > 1.0]
        if not profitable.empty:
            best = profitable.loc[profitable["return_pct"].idxmax()]
            print(f"\n  ⭐ Recommended threshold: {best['threshold']:.2f}"
                  f" (Return: {best['return_pct']:+.2f}%, PF: {best['pf']:.2f})")
        else:
            best = df.loc[df["return_pct"].idxmax()]
            print(f"\n  ⚡ Best threshold: {best['threshold']:.2f}"
                  f" (Return: {best['return_pct']:+.2f}% — but PF < 1)")

    return df


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crypto AI — Backtesting Engine (Paper Trading Offline)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python backtest.py                          # Backtest semua koin
  python backtest.py --coin BTC               # Satu koin saja
  python backtest.py --capital 5000           # Modal $5000
  python backtest.py --threshold 0.45         # Threshold 0.45
  python backtest.py --combined               # Pakai COMBINED model
  python backtest.py --sweep --coin XRP       # Threshold sweep
  python backtest.py --fee 0.075 --slippage 0 # Custom fee
        """,
    )
    parser.add_argument(
        "--coin", type=str,
        help="Backtest satu koin saja (misal: BTC). Default: semua.",
    )
    parser.add_argument(
        "--capital", type=float, default=INITIAL_CAPITAL,
        help=f"Modal awal per koin (default: ${INITIAL_CAPITAL}).",
    )
    parser.add_argument(
        "--risk-pct", type=float, default=RISK_PCT * 100,
        help=f"Risk per trade dalam persen dari modal (default: {RISK_PCT * 100}%%). "
             f"DEPRECATED: --capital-per-trade.",
    )
    parser.add_argument(
        "--max-exposure", type=float, default=MAX_CAPITAL_EXPOSURE_PCT * 100,
        help=f"Max capital exposure dalam persen (default: {MAX_CAPITAL_EXPOSURE_PCT * 100}%%).",
    )
    parser.add_argument(
        "--capital-per-trade", type=float, default=None,
        help="DEPRECATED: Gunakan --risk-pct. Jika tetap diberikan, akan diabaikan.",
    )
    parser.add_argument(
        "--threshold", type=float, default=THRESHOLD,
        help=f"Probabilitas minimum untuk BUY signal (default: {THRESHOLD}).",
    )
    parser.add_argument(
        "--per-coin", action="store_true",
        help="Gunakan model per-coin spesifik (default: COMBINED model).",
    )
    parser.add_argument(
        "--fee", type=float, default=FEE_RATE * 100,
        help=f"Trading fee per side dalam persen (default: {FEE_RATE * 100}%%).",
    )
    parser.add_argument(
        "--slippage", type=float, default=SLIPPAGE_RATE * 100,
        help=f"Slippage per side dalam persen (default: {SLIPPAGE_RATE * 100}%%).",
    )
    parser.add_argument(
        "--sweep", action="store_true",
        help="Jalankan threshold sweep untuk menemukan threshold optimal.",
    )
    parser.add_argument(
        "--disable-macro-filter", action="store_false", dest="require_macro_filter",
        help="Matikan hard filter macro bullish. Default filter adalah ON.",
    )
    parser.add_argument(
        "--max-chop", type=float, default=MAX_CHOPPINESS,
        help=f"Batas choppiness maksimum untuk entry (default: {MAX_CHOPPINESS}). Set 100 untuk disable.",
    )
    args = parser.parse_args()

    # Convert percentage to ratio
    fee = args.fee / 100
    slippage = args.slippage / 100
    risk_pct = args.risk_pct / 100
    max_exposure_pct = args.max_exposure / 100
    model_type = "per-coin" if args.per_coin else "combined"

    if args.capital_per_trade is not None:
        warnings.warn(
            "--capital-per-trade is DEPRECATED. Use --risk-pct instead.",
            DeprecationWarning
        )

    print("=" * 65)
    print("CRYPTO AI — BACKTESTING ENGINE")
    print("=" * 65)
    print(f"  Timestamp  : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Mode       : {'Threshold Sweep' if args.sweep else 'Standard Backtest'}")
    print(f"  Model      : {model_type}")
    print(f"  Capital    : ${args.capital:,.2f} per coin")
    print(f"  Risk/Trade : {risk_pct*100:.1f}% (${args.capital * risk_pct:,.0f})")
    print(f"  Max Exposure: {max_exposure_pct*100:.0f}%")
    print(f"  Threshold  : {args.threshold}")
    print(f"  Fee        : {fee * 100:.3f}% per side")
    print(f"  Slippage   : {slippage * 100:.3f}% per side")
    print(f"  Hard Filter: macro_bullish={args.require_macro_filter} | "
          f"max_chop={args.max_chop}")
    print(f"  SL Formula : max({SL_ATR_FLOOR}×ATR, swing_low_{SWING_LOOKBACK}c), "
          f"cap {SL_ATR_CAP}×ATR")
    print(f"  TP Rule    : {TP_MULT}×ATR | Timeout={MAX_HOLD} candle")
    print("=" * 65)

    target_coins = [args.coin.upper()] if args.coin else COINS

    if args.sweep:
        # Threshold sweep mode
        for coin in target_coins:
            try:
                threshold_sweep(coin, model_type, args.capital)
            except FileNotFoundError as e:
                print(f"\n  ✗ {coin}: {e}")
            except Exception as e:
                print(f"\n  ✗ {coin}: Error — {e}")
                import traceback
                traceback.print_exc()
    else:
        # Standard backtest
        all_results = []
        for coin in target_coins:
            try:
                result = run_backtest_single(
                    coin=coin,
                    model_type=model_type,
                    threshold=args.threshold,
                    initial_capital=args.capital,
                    risk_pct=risk_pct,
                    max_capital_exposure_pct=max_exposure_pct,
                    fee_rate=fee,
                    slippage_rate=slippage,
                    require_macro_bullish=args.require_macro_filter,
                    max_choppiness=args.max_chop,
                )
                all_results.append(result)
            except FileNotFoundError as e:
                print(f"\n  ✗ {coin}: {e}")
            except Exception as e:
                print(f"\n  ✗ {coin}: Error — {e}")
                import traceback
                traceback.print_exc()

        if len(all_results) > 1:
            print_portfolio_summary(all_results)
        elif len(all_results) == 1:
            print(f"\n  📁 Report saved to: {REPORT_DIR.absolute()}/")

    print("\n✅ Backtest selesai!")
