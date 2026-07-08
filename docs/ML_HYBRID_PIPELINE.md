# Machine Learning & Hybrid Backtesting Pipeline

This document outlines the Machine Learning training pipeline for Entry Signals and the Hybrid Backtesting engine for the Crypto Algorithmic Trading (ACT) project. 

---

## 1. ML Entry Model Training (`src/ml/train_entry.py`)

The ML training module is responsible for building an **XGBoost Classifier** serving as the **Layer 2 (Entry Signal Model)**. Its primary goal is to evaluate if the current market condition is suitable for a `BUY` action.

### Architecture
The training pipeline supports two modes:
1. **Per-Coin Model (Default)**: Trains one model per coin, optimized and evaluated independently. Ideal if each coin exhibits unique characteristics.
2. **Combined Model (`--combined`)**: Trains a single universal model using combined data from all coins. Provides more training data but assumes homogeneity across assets.

### Core Pipeline Process
1. **Data Loading**: Loads pre-processed feature and label data (train, val, test splits) from parquet files.
2. **Class Imbalance Handling**: Computes the `scale_pos_weight` (ratio of `HOLD` to `BUY` labels) to ensure the model does not become biased toward the majority class (`HOLD`).
3. **Hyperparameter Tuning (Optuna)**: Uses Bayesian optimization (Optuna) to maximize the F1-Score on the validation set. It focuses on finding the best balance of precision and recall.
4. **Training**: Trains the XGBoost Classifier with aggressive regularization (e.g., shallow `max_depth`, strong `reg_alpha`/`reg_lambda`) and **early stopping** to prevent overfitting on small datasets. 
5. **Evaluation**: Evaluates the model on validation and test sets, generating metrics such as Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrices across various probability thresholds.
6. **Feature Importance (SHAP)**: Employs SHapley Additive exPlanations (SHAP) to interpret the model and rank feature contributions based on mean absolute SHAP values.
7. **Walk-Forward Validation**: Simulates real-world chronological data availability by utilizing an expanding window to train on past data and test on future data across multiple folds.
8. **Export**: Saves the trained models in Pickle and JSON formats alongside comprehensive performance reports.

### Important Functions
- `compute_scale_pos_weight(y_train)`: Calculates the weight ratio between negative and positive samples to balance the XGBoost loss function.
- `run_optuna_tuning(...)`: Executes Optuna trials to find optimal hyperparameter configurations.
- `train_model(...)`: Fits the XGBoost model utilizing early stopping rounds.
- `run_shap_analysis(...)`: Analyzes feature importance visually and quantitatively using SHAP.
- `walk_forward_validation(...)`: Runs chronological cross-validation to test model stability over time.

### Usage Commands
```bash
# Train all coins with default anti-overfitting parameters
python train_entry.py                     

# Train a specific coin model
python train_entry.py --coin BTC          

# Enable Optuna tuning with 100 trials
python train_entry.py --tune --trials 100 

# Train a combined (universal) model for all coins
python train_entry.py --combined          

# Run Walk-Forward Validation
python train_entry.py --walk-forward      
```

---

## 2. Hybrid Backtester (`src/hybrid/backtest.py`)

The hybrid backtester simulates an offline trading environment combining **XGBoost Machine Learning predictions** (which incorporate Deep Learning Vision features) with **Static Risk Management** rules.

### Concept & Simulation Logic
Unlike the complex, ATR-driven adaptive backtester in the `src/ml` directory, the hybrid backtester uses a static Risk/Reward methodology to quickly assess the pure predictive power of the ML model combined with simple limits. 

1. **Inference**: Loads the trained `_entry_model.pkl` and infer prediction probabilities (`predict_proba`) over the test dataset (representing the future).
2. **Entry Condition**: Iterates chronologically through the 4H test metadata. If the probability is greater than or equal to the defined `threshold` (e.g., `0.55`) and there are no active positions, a trade is entered at the 4H close price.
3. **Exit Simulation (1H granularity)**: 
   - Upon entry, the system scans future 1H (`df_1h`) candle data starting from the closure of the entry candle.
   - **Stop Loss (SL)**: Triggers if the 1H candle's `low` touches the static SL price (`entry_price * (1 - sl_pct)`).
   - **Take Profit (TP)**: Triggers if the 1H candle's `high` touches the static TP price (`entry_price * (1 + tp_pct)`).
4. **Metrics tracking**: Records Win Rate, Total Return (Gross), and Expected Value (EV) per trade.

### Important Functions
- `run_hybrid_backtest(coin, threshold, sl_pct, tp_pct)`: The main execution function that orchestrates data loading, bulk probability inference, chronological loop iteration, and status tracking.
- `simulate_trade(entry_price, df_future_1h, sl_pct, tp_pct)`: Evaluates a single trade's outcome using future 1-Hour candles. It scans the `low` and `high` of the candles to determine if the fixed Stop-Loss or Take-Profit is hit first.

### Usage Commands
```bash
# Run hybrid backtest on BTC with default static Risk/Reward (SL: 2%, TP: 4%, Threshold: 0.55)
python backtest.py --coin BTC

# Run with custom threshold and Risk/Reward parameters
python backtest.py --coin ETH --threshold 0.65 --sl 0.03 --tp 0.06
```
