import sys
import io
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)

from labeling import load_labeled_data
from dl_train import train_dl_model
from dl_backtest import predict_dl

def run_dl_pipeline(coin: str, epochs: int = 10, batch_size: int = 256):
    print(f"\n{'='*60}")
    print(f"DEEP LEARNING LSTM PIPELINE - {coin}/USDT")
    print(f"{'='*60}")
    
    # 1. Load data
    print(f"  📂 Loading labeled raw OHLCV data for {coin}...")
    df = load_labeled_data(coin, "4h")
    
    # Rename 'label' to 'target' for our DL pipeline
    df = df.rename(columns={'label': 'target'})
    
    print(f"  📊 Loaded {len(df):,} rows.")
    
    # Optional chronological split for final eval
    # We will let train_dl_model do the internal split (80/20 default)
    # and then evaluate the model on the last 20% manually to see real metrics
    train_split = 0.8
    train_size = int(len(df) * train_split)
    test_df = df.iloc[train_size:].copy().reset_index(drop=True)
    
    # 2. Train model
    print(f"\n  🏋️ Training LSTM Model ({epochs} epochs)...")
    model_path = Path("models") / f"{coin}_lstm_model.pth"
    model_path.parent.mkdir(exist_ok=True, parents=True)
    
    saved_path = train_dl_model(
        df, 
        epochs=epochs, 
        batch_size=batch_size, 
        lr=1e-3, 
        model_save_path=str(model_path)
    )
    print(f"  💾 Model saved to: {saved_path}")
    
    # 3. Evaluate on test set
    print(f"\n  🔍 Running Inference on Test Set ({len(test_df)} rows)...")
    probs = predict_dl(test_df, saved_path, window_size=60)
    
    # The first 59 rows won't have predictions. We mask them out.
    valid_mask = probs > 0  # probs are >0 if calculated, or we just drop first 59
    # Safer: ignore first 59
    preds_mask = np.zeros(len(probs), dtype=bool)
    preds_mask[59:] = True
    
    y_true = test_df['target'].values[preds_mask]
    y_prob = probs[preds_mask]
    y_pred = (y_prob >= 0.5).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    try:
        auc = roc_auc_score(y_true, y_prob)
    except:
        auc = 0.0
        
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n  {'─'*55}")
    print(f"  📊 Test Set Evaluation (threshold=0.5)")
    print(f"  {'─'*55}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                HOLD    BUY")
    print(f"  Actual HOLD  {cm[0][0]:>5}  {cm[0][1]:>5}" if len(cm)>0 else "N/A")
    if len(cm) > 1:
        print(f"  Actual BUY   {cm[1][0]:>5}  {cm[1][1]:>5}")
    print(f"  {'─'*55}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", default="ETH", help="Coin to train")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs")
    args = parser.parse_args()
    
    run_dl_pipeline(args.coin, epochs=args.epochs)
