"""
================================================================================
CRYPTO AI — ENTRY SIGNAL TRAINING (XGBoost Classifier)
================================================================================
Modul  : train_entry.py
Tujuan : Melatih model XGBoost Classifier untuk Layer 2 (Entry Signal Model)
         Menjawab pertanyaan: "Apakah kondisi saat ini layak BUY?"

Pipeline:
    1. Load data yang sudah di-preprocessing dari features.py
    2. Hitung scale_pos_weight untuk handle class imbalance
    3. Optuna hyperparameter optimization (optional)
    4. Train XGBoost dengan parameter optimal
    5. Evaluasi pada validation & test set
    6. SHAP analysis untuk feature importance
    7. Walk-Forward Validation untuk robustness check
    8. Simpan model, laporan, dan chart

Arsitektur Training:
    ┌─────────────────────────────────────────────────────────────┐
    │  Mode 1: PER-COIN MODEL  (default)                        │
    │  → 1 model per koin, dioptimasi dan dievaluasi sendiri     │
    │  → Cocok jika setiap koin punya karakter berbeda           │
    │                                                            │
    │  Mode 2: COMBINED MODEL  (--combined)                      │
    │  → 1 model universal dari gabungan semua koin              │
    │  → Lebih banyak data training, tapi asumsi homogenitas     │
    └─────────────────────────────────────────────────────────────┘

Usage:
    python train_entry.py                     # Train semua koin, default params
    python train_entry.py --coin BTC          # Train satu koin saja
    python train_entry.py --tune              # Aktifkan Optuna tuning
    python train_entry.py --tune --trials 100 # Optuna 100 trials
    python train_entry.py --combined          # Train model gabungan
    python train_entry.py --walk-forward      # Walk-Forward Validation
    python train_entry.py --no-shap           # Skip SHAP analysis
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

# Fix Windows console encoding (cp1252 tidak support Unicode symbols)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

# Import modul proyek
from features import load_features, get_feature_names, FEATURES_DIR

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================================
# KONFIGURASI
# ============================================================================

COINS      = ["BTC", "BNB", "SOL", "XRP", "ETH"]
MODEL_DIR  = Path("models")
REPORT_DIR = Path("reports/training")

# --- Default XGBoost Parameters ---
# Dirancang AGRESIF anti-overfitting untuk dataset kecil (~1500 rows, 18 fitur)
# Hasil tuning pertama menunjukkan Train F1=0.93 vs Val F1=0.32 → overfitting berat
# Solusi: max_depth sangat dangkal, regularization kuat, early stopping aktif
DEFAULT_PARAMS = {
    "n_estimators":      500,          # Banyak trees, tapi early stopping akan potong
    "max_depth":         3,            # SANGAT dangkal → anti-overfit
    "learning_rate":     0.02,         # Sangat lambat → generalisasi lebih baik
    "subsample":         0.6,          # 60% data per tree → lebih stochastic
    "colsample_bytree":  0.6,          # 60% fitur per tree → diversitas tree
    "min_child_weight":  20,           # Min 20 samples per leaf → anti-noise
    "gamma":             1.0,          # Loss reduction tinggi → hanya split bermakna
    "reg_alpha":         1.0,          # L1 regularization kuat → sparsity
    "reg_lambda":        5.0,          # L2 regularization kuat → shrinkage
    "max_delta_step":    1,            # Batas step size → stabilitas pada imbalanced
    "objective":         "binary:logistic",
    "eval_metric":       "logloss",
    "random_state":      42,
    "verbosity":         0,
    "early_stopping_rounds": 50,       # Stop jika val loss tidak improve 50 round
}

# --- Optuna Search Space ---
OPTUNA_SEARCH_SPACE = {
    "n_estimators":     (100, 800),
    "max_depth":        (3, 8),
    "learning_rate":    (0.01, 0.3),
    "subsample":        (0.6, 1.0),
    "colsample_bytree": (0.5, 1.0),
    "min_child_weight": (1, 20),
    "gamma":            (0.0, 1.0),
    "reg_alpha":        (0.0, 2.0),
    "reg_lambda":       (0.5, 3.0),
}

# --- Walk-Forward Config ---
WF_N_SPLITS       = 5       # Jumlah fold
WF_MIN_TRAIN_SIZE = 500     # Minimum baris untuk train


# ============================================================================
# STEP 1 — LOAD DATA
# ============================================================================

def load_coin_data(coin: str) -> dict:
    """
    Load X dan y untuk train/val/test dari parquet files
    yang sudah dihasilkan oleh features.py.

    Returns:
        dict dengan keys: X_train, y_train, X_val, y_val, X_test, y_test
    """
    data = {}
    for split in ["train", "val", "test"]:
        X, y = load_features(coin, split)
        data[f"X_{split}"] = X
        data[f"y_{split}"] = y
    return data


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """
    Hitung scale_pos_weight untuk XGBoost:
        spw = n_negative / n_positive = n_hold / n_buy

    Ini memberitahu XGBoost bahwa setiap sample BUY bernilai
    `spw` kali lebih penting dari sample HOLD, sehingga model
    tidak bias ke kelas mayoritas (HOLD).
    """
    n_buy  = (y_train == 1).sum()
    n_hold = (y_train == 0).sum()
    if n_buy == 0:
        raise ValueError("Tidak ada label BUY dalam training set!")
    return round(n_hold / n_buy, 4)


# ============================================================================
# STEP 2 — OPTUNA HYPERPARAMETER TUNING (Opsional)
# ============================================================================

def run_optuna_tuning(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val:   pd.DataFrame,
    y_val:   pd.Series,
    spw:     float,
    n_trials: int = 50,
    coin:     str = "",
) -> dict:
    """
    Optuna Bayesian hyperparameter optimization.

    Optimasi target: F1-Score pada validation set.
    Menggunakan F1 (bukan accuracy) karena:
    - Dataset imbalanced (~35% BUY vs ~65% HOLD)
    - Kita ingin model yang presisi DAN recall bagus untuk BUY

    Returns:
        dict berisi best parameters
    """
    try:
        import optuna
        from optuna.samplers import TPESampler
    except ImportError:
        print("  ⚠  Optuna tidak terinstall. Jalankan: pip install optuna")
        print("     Menggunakan default parameters.")
        return DEFAULT_PARAMS.copy()

    # Suppress Optuna logging
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int(
                "n_estimators", *OPTUNA_SEARCH_SPACE["n_estimators"]),
            "max_depth":        trial.suggest_int(
                "max_depth", *OPTUNA_SEARCH_SPACE["max_depth"]),
            "learning_rate":    trial.suggest_float(
                "learning_rate", *OPTUNA_SEARCH_SPACE["learning_rate"], log=True),
            "subsample":        trial.suggest_float(
                "subsample", *OPTUNA_SEARCH_SPACE["subsample"]),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", *OPTUNA_SEARCH_SPACE["colsample_bytree"]),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", *OPTUNA_SEARCH_SPACE["min_child_weight"]),
            "gamma":            trial.suggest_float(
                "gamma", *OPTUNA_SEARCH_SPACE["gamma"]),
            "reg_alpha":        trial.suggest_float(
                "reg_alpha", *OPTUNA_SEARCH_SPACE["reg_alpha"]),
            "reg_lambda":       trial.suggest_float(
                "reg_lambda", *OPTUNA_SEARCH_SPACE["reg_lambda"]),
            "scale_pos_weight": spw,
            "objective":        "binary:logistic",
            "eval_metric":      "logloss",
            "random_state":     42,
            "verbosity":        0,
        }

        model = XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        y_pred = model.predict(X_val)
        return f1_score(y_val, y_pred, pos_label=1)

    study = optuna.create_study(
        direction="maximize",
        sampler=TPESampler(seed=42),
        study_name=f"entry_{coin}" if coin else "entry_combined",
    )

    print(f"\n  🔍 Optuna tuning: {n_trials} trials...")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    best["scale_pos_weight"] = spw
    best["objective"]        = "binary:logistic"
    best["eval_metric"]      = "logloss"
    best["random_state"]     = 42
    best["verbosity"]        = 0

    print(f"  ✅ Best F1: {study.best_value:.4f}")
    print(f"  📋 Best params: {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in study.best_params.items()}, indent=6)}")

    return best


# ============================================================================
# STEP 3 — TRAINING
# ============================================================================

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val:   pd.DataFrame,
    y_val:   pd.Series,
    params:  dict,
    spw:     float,
) -> XGBClassifier:
    """
    Train XGBoost Classifier dengan early stopping.

    Early stopping memantau val loss: jika tidak improve selama
    N round, training dihentikan otomatis untuk mencegah overfitting.
    Ini KRITIS untuk dataset kecil — tanpa early stopping, model
    akan membangun semua trees dan menghafal training data.
    """
    model_params = params.copy()
    model_params["scale_pos_weight"] = spw

    # XGBoost >= 2.0: early_stopping_rounds adalah constructor parameter
    # Pastikan ada default jika tidak di-set
    if "early_stopping_rounds" not in model_params:
        model_params["early_stopping_rounds"] = 50

    model = XGBClassifier(**model_params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    # Ambil jumlah estimator yang benar-benar dipakai
    best_iteration = getattr(model, "best_iteration", model.n_estimators)
    n_requested = params.get("n_estimators", 500)
    print(f"  🌲 Trees used: {best_iteration} / {n_requested}"
          f" (early stopped)" if best_iteration < n_requested else
          f"  🌲 Trees used: {best_iteration} / {n_requested}"
          f" (all used — consider increasing n_estimators)")

    return model


# ============================================================================
# STEP 4 — EVALUASI
# ============================================================================

def evaluate_model(
    model:    XGBClassifier,
    X:        pd.DataFrame,
    y:        pd.Series,
    set_name: str = "Test",
    threshold: float = 0.50,
) -> dict:
    """
    Evaluasi model pada satu split (val/test).

    Metrics yang dilaporkan:
    - Accuracy, Precision, Recall, F1 untuk kelas BUY (1)
    - ROC-AUC
    - Confusion Matrix

    threshold: probabilitas minimum untuk prediksi BUY.
    Default 0.5, bisa dinaikkan untuk prioritaskan precision.
    """
    y_proba = model.predict_proba(X)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    acc   = accuracy_score(y, y_pred)
    prec  = precision_score(y, y_pred, pos_label=1, zero_division=0)
    rec   = recall_score(y, y_pred, pos_label=1, zero_division=0)
    f1    = f1_score(y, y_pred, pos_label=1, zero_division=0)
    cm    = confusion_matrix(y, y_pred)

    try:
        auc = roc_auc_score(y, y_proba)
    except ValueError:
        auc = 0.0  # Jika hanya satu kelas di y

    print(f"\n  {'─'*55}")
    print(f"  📊 {set_name} Set Evaluation (threshold={threshold})")
    print(f"  {'─'*55}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}  (dari yang diprediksi BUY, berapa % benar)")
    print(f"  Recall    : {rec:.4f}  (dari semua BUY asli, berapa % terdeteksi)")
    print(f"  F1 Score  : {f1:.4f}  (harmonic mean precision & recall)")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                HOLD    BUY")
    print(f"  Actual HOLD  {cm[0][0]:>5}  {cm[0][1]:>5}")
    print(f"  Actual BUY   {cm[1][0]:>5}  {cm[1][1]:>5}")
    print(f"  {'─'*55}")

    return {
        "accuracy":   round(acc, 4),
        "precision":  round(prec, 4),
        "recall":     round(rec, 4),
        "f1":         round(f1, 4),
        "roc_auc":    round(auc, 4),
        "confusion_matrix": cm.tolist(),
        "threshold":  threshold,
        "n_samples":  len(y),
        "n_buy_actual": int((y == 1).sum()),
        "n_buy_pred":   int((y_pred == 1).sum()),
    }


def evaluate_thresholds(
    model: XGBClassifier,
    X:     pd.DataFrame,
    y:     pd.Series,
) -> pd.DataFrame:
    """
    Evaluasi model pada beberapa threshold untuk membantu
    memilih threshold optimal sesuai kebutuhan trading.

    Threshold tinggi → precision tinggi (sedikit sinyal, tapi akurat)
    Threshold rendah → recall tinggi (banyak sinyal, tapi banyak noise)
    """
    y_proba = model.predict_proba(X)[:, 1]
    thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]

    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        n_buy_pred = (y_pred == 1).sum()
        rows.append({
            "threshold": t,
            "precision": round(precision_score(y, y_pred, pos_label=1, zero_division=0), 4),
            "recall":    round(recall_score(y, y_pred, pos_label=1, zero_division=0), 4),
            "f1":        round(f1_score(y, y_pred, pos_label=1, zero_division=0), 4),
            "n_signals": int(n_buy_pred),
            "signal_%":  round(n_buy_pred / len(y) * 100, 1),
        })

    df_thresh = pd.DataFrame(rows)
    print("\n  📈 Threshold Analysis (Validation Set):")
    print(f"  {'Thresh':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'Signals':<8} {'Sig%':<6}")
    print(f"  {'─'*46}")
    for _, r in df_thresh.iterrows():
        print(f"  {r['threshold']:<8.2f} {r['precision']:<8.4f} {r['recall']:<8.4f} "
              f"{r['f1']:<8.4f} {r['n_signals']:<8} {r['signal_%']:<6.1f}")

    return df_thresh


# ============================================================================
# STEP 5 — SHAP FEATURE IMPORTANCE
# ============================================================================

def run_shap_analysis(
    model:    XGBClassifier,
    X_val:    pd.DataFrame,
    coin:     str,
    out_dir:  Path,
) -> pd.DataFrame | None:
    """
    SHAP (SHapley Additive exPlanations) analysis.

    SHAP menjelaskan kontribusi setiap fitur terhadap prediksi model.
    Berbeda dengan feature_importances_ bawaan XGBoost (gain-based),
    SHAP memberikan interpretasi yang lebih akurat dan konsisten.

    Output:
    - Tabel ranking fitur berdasarkan mean |SHAP value|
    - Summary plot (beeswarm) → disimpan sebagai PNG
    """
    try:
        import shap
    except ImportError:
        print("  ⚠  SHAP tidak terinstall. Jalankan: pip install shap")
        print("     Menggunakan XGBoost built-in feature importance sebagai fallback.")
        return _fallback_feature_importance(model, X_val)

    print(f"\n  🔬 SHAP Analysis untuk {coin}...")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)

    # Ranking fitur berdasarkan mean |SHAP|
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature":    X_val.columns,
        "mean_shap":  mean_abs_shap,
    }).sort_values("mean_shap", ascending=False).reset_index(drop=True)

    importance_df["rank"] = range(1, len(importance_df) + 1)

    print("\n  📊 Feature Importance (SHAP):")
    print(f"  {'Rank':<5} {'Feature':<25} {'Mean |SHAP|':<12}")
    print(f"  {'─'*42}")
    for _, r in importance_df.iterrows():
        bar = "█" * int(r["mean_shap"] / importance_df["mean_shap"].max() * 20)
        print(f"  {r['rank']:<5} {r['feature']:<25} {r['mean_shap']:<12.4f} {bar}")

    # Simpan summary plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(shap_values, X_val, show=False, max_display=18)
        plt.title(f"SHAP Feature Importance — {coin}/USDT Entry Model", fontsize=13)
        plt.tight_layout()

        plot_path = out_dir / f"{coin}_shap_summary.png"
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  📊 SHAP plot saved: {plot_path}")
    except Exception as e:
        print(f"  ⚠  SHAP plot gagal: {e}")

    return importance_df


def _fallback_feature_importance(
    model: XGBClassifier,
    X:     pd.DataFrame,
) -> pd.DataFrame:
    """
    Fallback jika SHAP tidak tersedia.
    Gunakan gain-based importance dari XGBoost.
    """
    importances = model.feature_importances_
    importance_df = pd.DataFrame({
        "feature":    X.columns,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    importance_df["rank"] = range(1, len(importance_df) + 1)

    print("\n  📊 Feature Importance (XGBoost Gain — fallback):")
    print(f"  {'Rank':<5} {'Feature':<25} {'Importance':<12}")
    print(f"  {'─'*42}")
    for _, r in importance_df.iterrows():
        bar = "█" * int(r["importance"] / importance_df["importance"].max() * 20)
        print(f"  {r['rank']:<5} {r['feature']:<25} {r['importance']:<12.4f} {bar}")

    return importance_df


# ============================================================================
# STEP 6 — WALK-FORWARD VALIDATION
# ============================================================================

def walk_forward_validation(
    coin:     str,
    params:   dict,
    spw:      float,
    n_splits: int = WF_N_SPLITS,
) -> pd.DataFrame:
    """
    Walk-Forward Validation (WFV) — simulasi cara model akan dipakai di dunia nyata.

    Konsep:
        Split data menjadi beberapa segmen kronologis.
        Untuk setiap fold, train pada data LAMPAU dan test pada data DEPAN.
        TIDAK ADA data masa depan yang bocor ke training.

        Fold 1: [=====TRAIN=====][==TEST==]
        Fold 2: [========TRAIN========][==TEST==]
        Fold 3: [===========TRAIN===========][==TEST==]
        ...

    Ini berbeda dari TimeSeriesSplit sklearn yang menggunakan
    expanding/sliding window. WFV ini selalu menggunakan expanding window
    (semakin banyak data training di fold berikutnya).

    Output:
        DataFrame berisi metrik per fold + rata-rata.
    """
    # Load seluruh data (train+val+test) secara kronologis
    X_train, y_train = load_features(coin, "train")
    X_val,   y_val   = load_features(coin, "val")
    X_test,  y_test  = load_features(coin, "test")

    # Gabungkan menjadi satu timeline
    X_all = pd.concat([X_train, X_val, X_test], ignore_index=True)
    y_all = pd.concat([y_train, y_val, y_test], ignore_index=True)

    n_total = len(X_all)
    test_size = n_total // (n_splits + 1)  # Ukuran test per fold

    print(f"\n  🔄 Walk-Forward Validation: {n_splits} folds")
    print(f"     Total samples: {n_total:,}")
    print(f"     Test size per fold: ~{test_size:,}")

    fold_results = []

    for fold in range(n_splits):
        # Expanding window: train selalu mulai dari 0
        train_end = WF_MIN_TRAIN_SIZE + (fold * test_size)
        test_start = train_end
        test_end = min(test_start + test_size, n_total)

        if train_end >= n_total or test_start >= n_total:
            break

        X_tr = X_all.iloc[:train_end]
        y_tr = y_all.iloc[:train_end]
        X_te = X_all.iloc[test_start:test_end]
        y_te = y_all.iloc[test_start:test_end]

        if len(X_te) < 50:
            continue

        # Hitung SPW untuk fold ini
        n_buy_fold = (y_tr == 1).sum()
        n_hold_fold = (y_tr == 0).sum()
        spw_fold = n_hold_fold / n_buy_fold if n_buy_fold > 0 else spw

        fold_params = params.copy()
        fold_params["scale_pos_weight"] = spw_fold

        model = XGBClassifier(**fold_params)
        model.fit(X_tr, y_tr, verbose=False)

        y_pred  = model.predict(X_te)
        y_proba = model.predict_proba(X_te)[:, 1]

        fold_results.append({
            "fold":      fold + 1,
            "train_size": len(X_tr),
            "test_size":  len(X_te),
            "accuracy":   round(accuracy_score(y_te, y_pred), 4),
            "precision":  round(precision_score(y_te, y_pred, pos_label=1, zero_division=0), 4),
            "recall":     round(recall_score(y_te, y_pred, pos_label=1, zero_division=0), 4),
            "f1":         round(f1_score(y_te, y_pred, pos_label=1, zero_division=0), 4),
            "roc_auc":    round(roc_auc_score(y_te, y_proba), 4) if len(set(y_te)) > 1 else 0.0,
        })

    df_wf = pd.DataFrame(fold_results)

    # Tampilkan hasil
    print(f"\n  {'Fold':<5} {'Train':<7} {'Test':<6} {'Acc':<7} {'Prec':<7} "
          f"{'Recall':<7} {'F1':<7} {'AUC':<7}")
    print(f"  {'─'*56}")
    for _, r in df_wf.iterrows():
        print(f"  {int(r['fold']):<5} {int(r['train_size']):<7,} {int(r['test_size']):<6,} "
              f"{r['accuracy']:<7.4f} {r['precision']:<7.4f} {r['recall']:<7.4f} "
              f"{r['f1']:<7.4f} {r['roc_auc']:<7.4f}")

    # Rata-rata
    avg = df_wf[["accuracy", "precision", "recall", "f1", "roc_auc"]].mean()
    std = df_wf[["accuracy", "precision", "recall", "f1", "roc_auc"]].std()
    print(f"  {'─'*56}")
    print(f"  {'AVG':<5} {'':7} {'':6} "
          f"{avg['accuracy']:<7.4f} {avg['precision']:<7.4f} {avg['recall']:<7.4f} "
          f"{avg['f1']:<7.4f} {avg['roc_auc']:<7.4f}")
    print(f"  {'STD':<5} {'':7} {'':6} "
          f"{std['accuracy']:<7.4f} {std['precision']:<7.4f} {std['recall']:<7.4f} "
          f"{std['f1']:<7.4f} {std['roc_auc']:<7.4f}")

    # Peringatan jika std tinggi → model tidak stabil
    if std["f1"] > 0.10:
        print("\n  ⚠  F1 StdDev > 0.10 → Model kurang stabil antar periode.")
        print("     Pertimbangkan: tambah data, kurangi fitur, atau retune.")
    else:
        print(f"\n  ✅ Walk-Forward stabil (F1 StdDev = {std['f1']:.4f})")

    return df_wf


# ============================================================================
# STEP 7 — VISUALISASI
# ============================================================================

def plot_training_results(
    coin:       str,
    val_metrics: dict,
    test_metrics: dict,
    importance_df: pd.DataFrame,
    out_dir:    Path,
):
    """
    Buat chart rangkuman training:
    1. Confusion matrix heatmap (val + test)
    2. Feature importance bar chart
    3. Metrics comparison bar chart
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  ⚠  matplotlib tidak tersedia, skip visualisasi.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{coin}/USDT — Entry Model Training Report", fontsize=14, fontweight="bold")

    # --- Panel 1: Confusion Matrix (Test) ---
    ax = axes[0]
    cm = np.array(test_metrics["confusion_matrix"])
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["HOLD", "BUY"])
    ax.set_yticklabels(["HOLD", "BUY"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix (Test Set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center",
                    fontsize=16, fontweight="bold",
                    color="white" if cm[i][j] > cm.max() / 2 else "black")

    # --- Panel 2: Feature Importance (Top 10) ---
    ax = axes[1]
    if importance_df is not None:
        top_n = importance_df.head(10)
        imp_col = "mean_shap" if "mean_shap" in top_n.columns else "importance"
        bars = ax.barh(
            top_n["feature"][::-1],
            top_n[imp_col][::-1],
            color="#4C72B0",
            edgecolor="white",
        )
        ax.set_xlabel("Mean |SHAP Value|" if "mean_shap" in top_n.columns else "Importance")
        ax.set_title("Top 10 Features")
    else:
        ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=14)
        ax.set_title("Feature Importance")

    # --- Panel 3: Metrics Comparison ---
    ax = axes[2]
    metrics_names = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    val_vals  = [val_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]]
    test_vals = [test_metrics[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]]

    x = np.arange(len(metrics_names))
    width = 0.35
    bars1 = ax.bar(x - width/2, val_vals,  width, label="Val",  color="#4C72B0")
    bars2 = ax.bar(x + width/2, test_vals, width, label="Test", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Metrics: Val vs Test")
    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.3)

    # Tambahkan nilai di atas bar
    for bar_group in [bars1, bars2]:
        for bar in bar_group:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plot_path = out_dir / f"{coin}_training_report.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  📊 Training report chart saved: {plot_path}")


# ============================================================================
# STEP 8 — SAVE MODEL & REPORT
# ============================================================================

def save_model_and_report(
    coin:        str,
    model:       XGBClassifier,
    params:      dict,
    val_metrics: dict,
    test_metrics: dict,
    importance_df: pd.DataFrame | None,
    threshold_df:  pd.DataFrame | None,
    wf_df:         pd.DataFrame | None,
    out_dir:     Path,
):
    """Simpan model (pickle + native XGBoost) dan laporan JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Save model ---
    # Pickle (untuk loading cepat di Python)
    model_pkl = out_dir / f"{coin}_entry_model.pkl"
    with open(model_pkl, "wb") as f:
        pickle.dump(model, f)

    # Native XGBoost JSON (portable, bisa di-load di bahasa lain)
    model_json = out_dir / f"{coin}_entry_model.json"
    model.save_model(str(model_json))

    print(f"\n  💾 Model saved:")
    print(f"     Pickle : {model_pkl}")
    print(f"     JSON   : {model_json}")

    # --- Save report ---
    report = {
        "coin":          coin,
        "timestamp":     datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "features":      get_feature_names(),
        "n_features":    len(get_feature_names()),
        "params":        {k: round(v, 6) if isinstance(v, float) else v
                         for k, v in params.items()},
        "val_metrics":   val_metrics,
        "test_metrics":  test_metrics,
    }

    if importance_df is not None:
        report["feature_importance"] = importance_df.to_dict(orient="records")

    if threshold_df is not None:
        report["threshold_analysis"] = threshold_df.to_dict(orient="records")

    if wf_df is not None:
        report["walk_forward"] = {
            "folds": wf_df.to_dict(orient="records"),
            "mean":  wf_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].mean().to_dict(),
            "std":   wf_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].std().to_dict(),
        }

    report_path = out_dir / f"{coin}_training_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"  📄 Report saved: {report_path}")


# ============================================================================
# STEP 9 — LOAD MODEL (Utility untuk modul lain)
# ============================================================================

def load_entry_model(coin: str) -> XGBClassifier:
    """
    Load trained entry model untuk prediksi.

    Usage:
        from train_entry import load_entry_model
        model = load_entry_model("BTC")
        y_proba = model.predict_proba(X_new)[:, 1]
        signal = "BUY" if y_proba[0] >= 0.5 else "HOLD"
    """
    path = MODEL_DIR / f"{coin.upper()}_entry_model.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {path}\n"
            f"Jalankan `python train_entry.py --coin {coin}` terlebih dahulu."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def load_training_report(coin: str) -> dict:
    """Load laporan training untuk analisis."""
    path = MODEL_DIR / f"{coin.upper()}_training_report.json"
    if not path.exists():
        raise FileNotFoundError(f"Report tidak ditemukan: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# PIPELINE UTAMA — PER KOIN
# ============================================================================

def train_single_coin(
    coin:          str,
    tune:          bool = False,
    n_trials:      int  = 50,
    do_shap:       bool = True,
    do_wf:         bool = False,
    custom_params: dict = None,
) -> dict:
    """
    Full training pipeline untuk satu koin.

    Returns:
        dict dengan model, metrics, dan artifacts
    """
    print(f"\n{'═'*65}")
    print(f"  🚀 TRAINING: {coin}/USDT — Entry Signal Model (XGBoost)")
    print(f"{'═'*65}")

    # --- Load data ---
    print("\n  📂 Loading preprocessed features...")
    data = load_coin_data(coin)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val,   y_val   = data["X_val"],   data["y_val"]
    X_test,  y_test  = data["X_test"],  data["y_test"]

    print(f"     Train : {len(X_train):>6,} rows ({(y_train==1).sum():,} BUY, {(y_train==0).sum():,} HOLD)")
    print(f"     Val   : {len(X_val):>6,} rows ({(y_val==1).sum():,} BUY, {(y_val==0).sum():,} HOLD)")
    print(f"     Test  : {len(X_test):>6,} rows ({(y_test==1).sum():,} BUY, {(y_test==0).sum():,} HOLD)")
    print(f"     Features: {X_train.shape[1]} → {list(X_train.columns)}")

    # --- Scale pos weight ---
    spw = compute_scale_pos_weight(y_train)
    print(f"\n  ⚖  scale_pos_weight = {spw} (HOLD/BUY ratio)")

    # --- Determine parameters ---
    if custom_params:
        params = custom_params.copy()
        print(f"\n  📋 Using custom parameters")
    elif tune:
        params = run_optuna_tuning(X_train, y_train, X_val, y_val, spw, n_trials, coin)
    else:
        params = DEFAULT_PARAMS.copy()
        print(f"\n  📋 Using default parameters (run with --tune for optimization)")

    # --- Train ---
    print(f"\n  🏋️ Training XGBoost Classifier...")
    model = train_model(X_train, y_train, X_val, y_val, params, spw)

    # --- Evaluate ---
    val_metrics  = evaluate_model(model, X_val,  y_val,  "Validation")
    test_metrics = evaluate_model(model, X_test, y_test, "Test")

    # --- Threshold analysis ---
    threshold_df = evaluate_thresholds(model, X_val, y_val)

    # --- Overfitting check ---
    train_metrics = evaluate_model(model, X_train, y_train, "Train (overfit check)")
    _overfitting_check(train_metrics, val_metrics, test_metrics)

    # --- SHAP ---
    importance_df = None
    if do_shap:
        out_dir = REPORT_DIR / coin
        out_dir.mkdir(parents=True, exist_ok=True)
        importance_df = run_shap_analysis(model, X_val, coin, out_dir)

    # --- Walk-Forward ---
    wf_df = None
    if do_wf:
        wf_df = walk_forward_validation(coin, params, spw)

    # --- Visualize ---
    report_dir = REPORT_DIR / coin
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_training_results(coin, val_metrics, test_metrics, importance_df, report_dir)

    # --- Save ---
    save_model_and_report(
        coin, model, params,
        val_metrics, test_metrics,
        importance_df, threshold_df, wf_df,
        MODEL_DIR,
    )

    return {
        "coin":         coin,
        "model":        model,
        "params":       params,
        "val_metrics":  val_metrics,
        "test_metrics": test_metrics,
        "importance":   importance_df,
        "wf_results":   wf_df,
    }


def _overfitting_check(train_m: dict, val_m: dict, test_m: dict):
    """
    Periksa tanda-tanda overfitting:
    - Gap besar antara train dan val/test metrics
    - Val sangat berbeda dari test (distribution shift)
    """
    print(f"\n  🔍 Overfitting Check:")

    train_f1 = train_m["f1"]
    val_f1   = val_m["f1"]
    test_f1  = test_m["f1"]

    gap_train_val  = train_f1 - val_f1
    gap_train_test = train_f1 - test_f1
    gap_val_test   = abs(val_f1 - test_f1)

    print(f"     Train F1: {train_f1:.4f}")
    print(f"     Val   F1: {val_f1:.4f}  (gap from train: {gap_train_val:+.4f})")
    print(f"     Test  F1: {test_f1:.4f}  (gap from train: {gap_train_test:+.4f})")

    if gap_train_val > 0.15:
        print(f"  ⚠  WARNING: Train-Val gap > 0.15 → kemungkinan OVERFITTING!")
        print(f"     → Pertimbangkan: kurangi max_depth, tambah regularization, atau kurangi fitur.")
    elif gap_train_val > 0.08:
        print(f"  ⚡ CAUTION: Train-Val gap cukup besar ({gap_train_val:.4f})")
        print(f"     → Monitor, mungkin perlu sedikit tuning.")
    else:
        print(f"  ✅ Train-Val gap kecil ({gap_train_val:.4f}) — model tidak overfitting.")

    if gap_val_test > 0.10:
        print(f"  ⚠  Val-Test gap > 0.10 → kemungkinan DISTRIBUTION SHIFT!")
        print(f"     → Market regime mungkin berubah di test period.")


# ============================================================================
# PIPELINE UTAMA — COMBINED MODEL
# ============================================================================

def train_combined_model(
    coins:    list  = None,
    tune:     bool  = False,
    n_trials: int   = 50,
    do_shap:  bool  = True,
) -> dict:
    """
    Train satu model universal dari gabungan semua koin.

    Pro:
    - Lebih banyak data training → generalisasi lebih baik
    - Satu model untuk semua koin → lebih sederhana

    Kontra:
    - Asumsi bahwa semua koin punya pola serupa
    - Koin dengan karakter unik mungkin tidak tertangkap
    """
    coins = coins or COINS

    print(f"\n{'═'*65}")
    print(f"  🚀 TRAINING: COMBINED MODEL — {', '.join(coins)}")
    print(f"{'═'*65}")

    # Gabungkan semua data
    all_X_train, all_y_train = [], []
    all_X_val,   all_y_val   = [], []
    all_X_test,  all_y_test  = [], []

    for coin in coins:
        try:
            data = load_coin_data(coin)
            all_X_train.append(data["X_train"])
            all_y_train.append(data["y_train"])
            all_X_val.append(data["X_val"])
            all_y_val.append(data["y_val"])
            all_X_test.append(data["X_test"])
            all_y_test.append(data["y_test"])
            print(f"  ✓ {coin}: {len(data['X_train'])} train, "
                  f"{len(data['X_val'])} val, {len(data['X_test'])} test")
        except FileNotFoundError as e:
            print(f"  ✗ {coin}: {e}")

    X_train = pd.concat(all_X_train, ignore_index=True)
    y_train = pd.concat(all_y_train, ignore_index=True)
    X_val   = pd.concat(all_X_val,   ignore_index=True)
    y_val   = pd.concat(all_y_val,   ignore_index=True)
    X_test  = pd.concat(all_X_test,  ignore_index=True)
    y_test  = pd.concat(all_y_test,  ignore_index=True)

    print(f"\n  📊 Combined dataset:")
    print(f"     Train: {len(X_train):,} rows | Val: {len(X_val):,} | Test: {len(X_test):,}")

    spw = compute_scale_pos_weight(y_train)
    print(f"  ⚖  scale_pos_weight = {spw}")

    # Parameters
    if tune:
        params = run_optuna_tuning(X_train, y_train, X_val, y_val, spw, n_trials, "COMBINED")
    else:
        params = DEFAULT_PARAMS.copy()

    # Train
    print(f"\n  🏋️ Training combined XGBoost...")
    model = train_model(X_train, y_train, X_val, y_val, params, spw)

    # Evaluate
    val_metrics  = evaluate_model(model, X_val,  y_val,  "Validation (Combined)")
    test_metrics = evaluate_model(model, X_test, y_test, "Test (Combined)")
    threshold_df = evaluate_thresholds(model, X_val, y_val)

    # Per-coin breakdown
    print(f"\n  📊 Per-Coin Test Breakdown:")
    print(f"  {'Coin':<6} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'AUC':<8}")
    print(f"  {'─'*46}")
    for coin, x_te, y_te in zip(coins, all_X_test, all_y_test):
        y_pred  = model.predict(x_te)
        y_proba = model.predict_proba(x_te)[:, 1]
        print(f"  {coin:<6} {accuracy_score(y_te, y_pred):<8.4f} "
              f"{precision_score(y_te, y_pred, pos_label=1, zero_division=0):<8.4f} "
              f"{recall_score(y_te, y_pred, pos_label=1, zero_division=0):<8.4f} "
              f"{f1_score(y_te, y_pred, pos_label=1, zero_division=0):<8.4f} "
              f"{roc_auc_score(y_te, y_proba):<8.4f}")

    # SHAP
    importance_df = None
    if do_shap:
        out_dir = REPORT_DIR / "COMBINED"
        out_dir.mkdir(parents=True, exist_ok=True)
        importance_df = run_shap_analysis(model, X_val, "COMBINED", out_dir)

    # Visualize
    report_dir = REPORT_DIR / "COMBINED"
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_training_results("COMBINED", val_metrics, test_metrics, importance_df, report_dir)

    # Save
    save_model_and_report(
        "COMBINED", model, params,
        val_metrics, test_metrics,
        importance_df, threshold_df, None,
        MODEL_DIR,
    )

    return {
        "model":        model,
        "val_metrics":  val_metrics,
        "test_metrics": test_metrics,
    }


# ============================================================================
# RINGKASAN AKHIR
# ============================================================================

def print_final_summary(results: list):
    """Cetak tabel ringkasan semua koin yang sudah di-train."""
    print(f"\n\n{'═'*70}")
    print("TRAINING SUMMARY — ALL COINS")
    print(f"{'═'*70}")
    print(f"{'Coin':<6} {'Val F1':<8} {'Val Prec':<9} {'Val Rec':<8} "
          f"{'Test F1':<8} {'Test Prec':<9} {'Test Rec':<8} {'AUC':<6}")
    print(f"{'─'*70}")

    for r in results:
        vm = r["val_metrics"]
        tm = r["test_metrics"]
        print(
            f"{r['coin']:<6} {vm['f1']:<8.4f} {vm['precision']:<9.4f} {vm['recall']:<8.4f} "
            f"{tm['f1']:<8.4f} {tm['precision']:<9.4f} {tm['recall']:<8.4f} {tm['roc_auc']:<6.4f}"
        )

    print(f"{'═'*70}")

    # Interpretasi
    avg_test_f1 = np.mean([r["test_metrics"]["f1"] for r in results])
    print(f"\n  📊 Average Test F1: {avg_test_f1:.4f}")

    if avg_test_f1 >= 0.55:
        print("  ✅ Model menunjukkan sinyal prediktif yang layak.")
        print("     → Lanjutkan ke backtest.py untuk validasi dengan simulasi trading.")
    elif avg_test_f1 >= 0.45:
        print("  ⚡ Model menunjukkan sinyal marginal.")
        print("     → Pertimbangkan: lebih banyak data, feature engineering, atau tuning.")
    else:
        print("  ⚠  Model belum menunjukkan sinyal yang cukup kuat.")
        print("     → Investigasi: cek data quality, coba fitur berbeda, atau model lain.")

    print(f"\n  📁 Models saved to: {MODEL_DIR.absolute()}/")
    print(f"  📊 Reports saved to: {REPORT_DIR.absolute()}/")
    print(f"\n  Next step:")
    print(f"     python backtest.py         # Simulasi trading offline")
    print(f"     python backtest.py --coin BTC --capital 1000")


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Crypto AI — Train XGBoost Entry Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python train_entry.py                     # Train semua koin, default params
  python train_entry.py --coin BTC          # Train satu koin saja
  python train_entry.py --tune              # Optuna hyperparameter tuning
  python train_entry.py --tune --trials 100 # 100 trials Optuna
  python train_entry.py --combined          # Model gabungan semua koin
  python train_entry.py --walk-forward      # Walk-Forward Validation
  python train_entry.py --no-shap           # Skip SHAP (lebih cepat)
        """,
    )
    parser.add_argument(
        "--coin", type=str,
        help="Train satu koin saja (misal: BTC). Default: semua koin.",
    )
    parser.add_argument(
        "--tune", action="store_true",
        help="Aktifkan Optuna Bayesian hyperparameter tuning.",
    )
    parser.add_argument(
        "--trials", type=int, default=50,
        help="Jumlah trials Optuna (default: 50).",
    )
    parser.add_argument(
        "--combined", action="store_true",
        help="Train satu model gabungan dari semua koin.",
    )
    parser.add_argument(
        "--walk-forward", action="store_true",
        help="Jalankan Walk-Forward Validation setelah training.",
    )
    parser.add_argument(
        "--no-shap", action="store_true",
        help="Skip SHAP analysis (lebih cepat, tapi tanpa feature explainability).",
    )
    args = parser.parse_args()

    print("=" * 65)
    print("CRYPTO AI — ENTRY SIGNAL TRAINING")
    print("=" * 65)
    print(f"  Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Mode      : {'Combined' if args.combined else 'Per-Coin'}")
    print(f"  Tuning    : {'Optuna (' + str(args.trials) + ' trials)' if args.tune else 'Default params'}")
    print(f"  SHAP      : {'Disabled' if args.no_shap else 'Enabled'}")
    print(f"  Walk-Fwd  : {'Enabled' if args.walk_forward else 'Disabled'}")
    print(f"  Features  : {len(get_feature_names())} fitur dari features.py")
    print("=" * 65)

    if args.combined:
        target_coins = [args.coin.upper()] if args.coin else None
        train_combined_model(
            coins=target_coins,
            tune=args.tune,
            n_trials=args.trials,
            do_shap=not args.no_shap,
        )
    else:
        target_coins = [args.coin.upper()] if args.coin else COINS
        all_results = []

        for coin in target_coins:
            try:
                result = train_single_coin(
                    coin=coin,
                    tune=args.tune,
                    n_trials=args.trials,
                    do_shap=not args.no_shap,
                    do_wf=args.walk_forward,
                )
                all_results.append(result)
            except FileNotFoundError as e:
                print(f"\n  ✗ {coin}: {e}")
                print(f"    Jalankan `python features.py --coin {coin}` terlebih dahulu.")
            except Exception as e:
                print(f"\n  ✗ {coin}: Error — {e}")
                import traceback
                traceback.print_exc()

        if all_results:
            print_final_summary(all_results)

    print("\n✅ Training pipeline selesai!")
