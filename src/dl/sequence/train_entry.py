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
from src.dl.sequence.backtest import predict_dl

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
    
    preds_mask = np.zeros(len(probs), dtype=bool)
    preds_mask[59:] = True
    
    y_true = test_df['target'].values[preds_mask]
    y_prob = probs[preds_mask]
    entry_prices = test_df['close'].values[preds_mask]
    exit_prices = test_df['actual_exit_price'].values[preds_mask]
    
    print(f"\n  📈 THRESHOLD ANALYSIS FOR MAXIMUM PROFIT")
    print(f"  {'Thresh':<8} {'Trades':<8} {'Win Rate':<10} {'F1':<8} {'Net Profit':<12}")
    print(f"  {'─'*55}")
    
    best_profit = -float('inf')
    best_thresh = 0.5
    
    thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        
        trade_count = 0
        win_count = 0
        fixed_bet = 100.0
        total_profit = 0.0
        
        for i in range(len(y_pred)):
            if y_pred[i] == 1:
                trade_count += 1
                entry = entry_prices[i]
                exit_p = exit_prices[i]
                ret_net = (exit_p / entry) - 1.0 - 0.002
                pnl = fixed_bet * ret_net
                total_profit += pnl
                if pnl > 0: win_count += 1
                
        f1 = f1_score(y_true, y_pred, zero_division=0)
        win_rate = (win_count / trade_count * 100) if trade_count > 0 else 0
        
        print(f"  {t:<8.2f} {trade_count:<8} {win_rate:>5.1f}%     {f1:<8.4f} ${total_profit:<10.2f}")
        
        if total_profit > best_profit and trade_count > 5:
            best_profit = total_profit
            best_thresh = t
            
    print(f"  {'─'*55}")
    print(f"  🏆 BEST THRESHOLD: {best_thresh} -> Profit: ${best_profit:.2f}")
    
    if best_profit > 0:
        print(f"  ✅ ABSOLUTE PROFIT ACHIEVED WITH THRESHOLD {best_thresh}!")
    else:
        print(f"  ❌ FAILED TO ACHIEVE PROFIT AT ANY THRESHOLD.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", default="ETH", help="Coin to train")
    parser.add_argument("--test-coin", default=None, help="Coin to test on (unseen)")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs")
    args = parser.parse_args()
    
    run_dl_pipeline(args.coin, test_coin=args.test_coin, epochs=args.epochs)
