"""
================================================================================
CRYPTO AI — EXIT SIGNAL TRAINING (XGBoost Regressor)
================================================================================
Modul  : train_exit.py
Tujuan : Melatih model XGBoost Regressor untuk Layer 3 (Exit Management Phase 2)
         Menjawab pertanyaan: "Berapa ekspektasi profit/loss (dalam %) jika 
         posisi ditahan dari titik ini?"

Pipeline:
    1. Load meta_train/val/test untuk mendapatkan `open_time`.
    2. Load labeled data (CSV) untuk menghitung `Actual Return (%)` dari 
       Triple Barrier.
    3. Gabungkan fitur (X) dari `features.parquet` dengan target regresi (y).
    4. Tuning Hyperparameter dengan Optuna (Optional, flag --tune).
    5. Train XGBoost Regressor.
    6. Evaluasi performa regresi (R2 Score, MAE, RMSE) & Feature Importance.
    7. Simpan model dan Laporan (JSON & Chart).

Fitur Tambahan:
    - --combined : Melatih 1 model universal dari gabungan seluruh koin.
    - Export Laporan Otomatis.

Usage:
    python train_exit.py                     # Train per koin
    python train_exit.py --combined          # Train model gabungan
    python train_exit.py --tune              # Jalankan Optuna Tuning 50 trials
================================================================================
"""

import argparse
import io
import json
import pickle
import sys
import warnings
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from features import FEATURES_DIR, load_features, get_feature_names
from labeling import load_labeled_data

warnings.filterwarnings("ignore")

# ============================================================================
# KONFIGURASI
# ============================================================================

COINS      = ["BTC", "BNB", "SOL", "XRP", "ETH"]
INTERVAL   = "4h"
MODEL_DIR  = Path("models")
REPORT_DIR = Path("reports/training_exit")

DEFAULT_PARAMS = {
    "n_estimators":      500,
    "max_depth":         4,
    "learning_rate":     0.05,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "min_child_weight":  10,
    "gamma":             0.1,
    "reg_alpha":         1.0,
    "reg_lambda":        5.0,
    "objective":         "reg:squarederror",
    "eval_metric":       "rmse",
    "random_state":      42,
    "verbosity":         0,
    "early_stopping_rounds": 50,
}

OPTUNA_SEARCH_SPACE = {
    "n_estimators":     (200, 1000),
    "max_depth":        (3, 8),
    "learning_rate":    (0.01, 0.2),
    "subsample":        (0.6, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "min_child_weight": (1, 25),
    "gamma":            (0.0, 5.0),
    "reg_alpha":        (0.0, 5.0),
    "reg_lambda":       (0.5, 5.0),
}


# ============================================================================
# DATA PREPARATION
# ============================================================================

def compute_regression_target(df_labeled: pd.DataFrame) -> pd.DataFrame:
    df = df_labeled.copy().reset_index(drop=True)
    exit_prices = np.full(len(df), np.nan)
    
    upper_mask = df["barrier_touched"] == "upper"
    exit_prices[upper_mask] = df.loc[upper_mask, "tp_price"]
    
    lower_mask = df["barrier_touched"] == "lower"
    exit_prices[lower_mask] = df.loc[lower_mask, "sl_price"]
    
    time_mask = df["barrier_touched"] == "time"
    valid_indices = df.index + df["candles_to_exit"]
    
    for i in df.index[time_mask]:
        exit_idx = int(valid_indices[i])
        if exit_idx < len(df):
            exit_prices[i] = df.loc[exit_idx, "close"]
        else:
            exit_prices[i] = df.loc[len(df)-1, "close"]
            
    df["exit_price"] = exit_prices
    df["target_return_pct"] = (df["exit_price"] - df["close"]) / df["close"] * 100
    
    return df[["open_time", "target_return_pct"]]

def load_regression_data(coin: str, split: str) -> tuple[pd.DataFrame, pd.Series]:
    X, _ = load_features(coin, split)
    meta_path = FEATURES_DIR / f"{coin.upper()}_meta_{split}.parquet"
    if not meta_path.exists():
        raise FileNotFoundError(f"Meta file tidak ditemukan: {meta_path}")
    
    meta = pd.read_parquet(meta_path)
    df_labeled = load_labeled_data(coin, INTERVAL)
    df_targets = compute_regression_target(df_labeled)
    
    meta = meta.merge(df_targets, on="open_time", how="left")
    valid_mask = meta["target_return_pct"].notna()
    
    X_valid = X[valid_mask].reset_index(drop=True)
    y_valid = meta.loc[valid_mask, "target_return_pct"].reset_index(drop=True)
    
    return X_valid, y_valid

def load_combined_data(split: str) -> tuple[pd.DataFrame, pd.Series]:
    X_list, y_list = [], []
    for coin in COINS:
        try:
            X, y = load_regression_data(coin, split)
            X_list.append(X)
            y_list.append(y)
        except FileNotFoundError:
            print(f"  ⚠ Data {coin} tidak ditemukan, skip.")
            
    X_comb = pd.concat(X_list, ignore_index=True)
    y_comb = pd.concat(y_list, ignore_index=True)
    return X_comb, y_comb


# ============================================================================
# OPTUNA HYPERPARAMETER TUNING
# ============================================================================

def run_optuna_tuning(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, n_trials: int, name: str) -> dict:
    try:
        import optuna
        from optuna.samplers import TPESampler
    except ImportError:
        print("  ⚠  Optuna tidak terinstall. Menggunakan default parameters.")
        return DEFAULT_PARAMS.copy()

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", *OPTUNA_SEARCH_SPACE["n_estimators"]),
            "max_depth":        trial.suggest_int("max_depth", *OPTUNA_SEARCH_SPACE["max_depth"]),
            "learning_rate":    trial.suggest_float("learning_rate", *OPTUNA_SEARCH_SPACE["learning_rate"], log=True),
            "subsample":        trial.suggest_float("subsample", *OPTUNA_SEARCH_SPACE["subsample"]),
            "colsample_bytree": trial.suggest_float("colsample_bytree", *OPTUNA_SEARCH_SPACE["colsample_bytree"]),
            "min_child_weight": trial.suggest_int("min_child_weight", *OPTUNA_SEARCH_SPACE["min_child_weight"]),
            "gamma":            trial.suggest_float("gamma", *OPTUNA_SEARCH_SPACE["gamma"]),
            "reg_alpha":        trial.suggest_float("reg_alpha", *OPTUNA_SEARCH_SPACE["reg_alpha"]),
            "reg_lambda":       trial.suggest_float("reg_lambda", *OPTUNA_SEARCH_SPACE["reg_lambda"]),
            "objective":        "reg:squarederror",
            "eval_metric":      "rmse",
            "random_state":     42,
            "verbosity":        0,
        }

        model = XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred = model.predict(X_val)
        return np.sqrt(mean_squared_error(y_val, y_pred))

    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=42), study_name=f"exit_{name}")
    print(f"\n  🔍 Optuna Tuning: {n_trials} trials...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best["objective"] = "reg:squarederror"
    best["eval_metric"] = "rmse"
    best["random_state"] = 42
    best["verbosity"] = 0
    return best


# ============================================================================
# LAPORAN & PENYIMPANAN
# ============================================================================

def save_model_and_report(name: str, model: XGBRegressor, params: dict, test_metrics: dict, X_cols: list):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Simpan Model
    model_pkl = MODEL_DIR / f"{name}_exit_model.pkl"
    with open(model_pkl, "wb") as f:
        pickle.dump(model, f)
    
    # Feature Importance (Built-in XGBoost Gain)
    importances = model.feature_importances_
    importance_df = pd.DataFrame({"feature": X_cols, "importance": importances}).sort_values("importance", ascending=False)
    
    # Simpan Laporan JSON
    report = {
        "model_name": name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "params": {k: round(v, 6) if isinstance(v, float) else v for k, v in params.items()},
        "test_metrics": test_metrics,
        "feature_importance": importance_df.to_dict(orient="records")
    }
    
    report_path = REPORT_DIR / f"{name}_exit_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    # Plot Feature Importance
    plt.figure(figsize=(10, 6))
    top_n = importance_df.head(15)
    plt.barh(top_n["feature"][::-1], top_n["importance"][::-1], color="#4C72B0")
    plt.title(f"Top 15 Feature Importance (Gain) - {name}")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{name}_exit_importance.png", dpi=150)
    plt.close()

    print(f"\n  ✅ Model saved to: {model_pkl}")
    print(f"  📄 Report saved to: {report_path}")


# ============================================================================
# TRAINING PIPELINE
# ============================================================================

def train_and_evaluate(name: str, combined: bool, tune: bool, trials: int):
    print(f"\n{'='*60}")
    print(f"▶ Training Exit Regressor for {'COMBINED' if combined else name}")
    print(f"{'='*60}")
    
    try:
        if combined:
            X_train, y_train = load_combined_data("train")
            X_val, y_val     = load_combined_data("val")
            X_test, y_test   = load_combined_data("test")
        else:
            X_train, y_train = load_regression_data(name, "train")
            X_val, y_val     = load_regression_data(name, "val")
            X_test, y_test   = load_regression_data(name, "test")
    except Exception as e:
        print(f"  ✗ Gagal meload data: {e}")
        return

    print(f"  📦 Data loaded: Train={len(X_train)} | Val={len(X_val)} | Test={len(X_test)}")
    
    if tune:
        params = run_optuna_tuning(X_train, y_train, X_val, y_val, trials, name)
        params["early_stopping_rounds"] = 50
    else:
        params = DEFAULT_PARAMS.copy()

    print(f"\n  ⚙️ Melatih XGBoost Regressor...")
    model = XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
    
    y_pred = model.predict(X_test)
    metrics = {
        "mae": round(mean_absolute_error(y_test, y_pred), 4),
        "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
        "r2": round(r2_score(y_test, y_pred), 4)
    }
    
    print(f"  📈 Evaluasi Test Set: MAE={metrics['mae']}% | RMSE={metrics['rmse']}% | R2={metrics['r2']}")
    
    save_model_and_report(name, model, params, metrics, list(X_train.columns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", type=str, help="Proses satu koin saja. Default: semua.")
    parser.add_argument("--combined", action="store_true", help="Train 1 model raksasa gabungan semua koin.")
    parser.add_argument("--tune", action="store_true", help="Jalankan Optuna Hyperparameter Tuning.")
    parser.add_argument("--trials", type=int, default=50, help="Jumlah trials Optuna.")
    args = parser.parse_args()

    if args.combined:
        train_and_evaluate("COMBINED", combined=True, tune=args.tune, trials=args.trials)
    else:
        target_coins = [args.coin.upper()] if args.coin else COINS
        for coin in target_coins:
            train_and_evaluate(coin, combined=False, tune=args.tune, trials=args.trials)
