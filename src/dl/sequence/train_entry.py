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

from src.core.labeling import load_labeled_data
from src.dl.sequence.train import train_dl_model
# from src.dl.sequence.backtest import predict_dl

def run_dl_pipeline(coin: str, test_coin: str = None, epochs: int = 10, batch_size: int = 256):
    print(f"\n{'='*60}")
    print(f"DEEP LEARNING LSTM PIPELINE - TRAIN: {coin} | TEST: {test_coin or coin}")
    print(f"{'='*60}")
    
    # 1. Load data
    if coin.upper() == "ALL":
        train_coins = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE"]
        print(f"  📂 Loading and combining data for ALL coins: {', '.join(train_coins)}...")
        df_list = []
        for c in train_coins:
            try:
                temp_df = load_labeled_data(c, "4h")
                temp_df = temp_df.rename(columns={'label': 'target'})
                df_list.append(temp_df)
            except Exception as e:
                pass
        df = pd.concat(df_list, ignore_index=True)
    else:
        print(f"  📂 Loading labeled raw OHLCV data for {coin}...")
        df = load_labeled_data(coin, "4h")
        df = df.rename(columns={'label': 'target'})
        
    print(f"  📊 Loaded {len(df):,} rows for training.")
    
    train_split = 0.8
    train_size = int(len(df) * train_split)
    
    if test_coin:
        print(f"  📂 Loading data for TEST coin: {test_coin}...")
        df_test_raw = load_labeled_data(test_coin, "4h")
        test_df = df_test_raw.rename(columns={'label': 'target'})
        # We test on the same chronological period (the last 20% chunk in time)
        # Assuming all coins have roughly same length, or we just take last 20%
        test_size = int(len(test_df) * train_split)
        test_df = test_df.iloc[test_size:].copy().reset_index(drop=True)
        print(f"  📊 Loaded {len(test_df):,} rows for testing (unseen coin).")
    else:
        test_df = df.iloc[train_size:].copy().reset_index(drop=True)
    
    # 2. Train model
    print(f"\n  🏋️ Training LSTM Model ({epochs} epochs)...")
    model_path = Path("models/dl/sequence") / f"{coin}_lstm_model.pth"
    model_path.parent.mkdir(exist_ok=True, parents=True)
    
    saved_path = train_dl_model(
        df, 
        epochs=epochs, 
        batch_size=batch_size, 
        lr=1e-3, 
        model_save_path=str(model_path)
    )
    print(f"  💾 Model saved to: {saved_path}")
    
    # Inference has been removed. Use feature_extractor.py and hybrid_backtest.py instead.

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", default="ETH", help="Coin to train")
    parser.add_argument("--test-coin", default=None, help="Coin to test on (unseen)")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs")
    args = parser.parse_args()
    
    run_dl_pipeline(args.coin, test_coin=args.test_coin, epochs=args.epochs)
