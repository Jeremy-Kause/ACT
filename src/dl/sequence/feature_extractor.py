import torch
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

from src.core.get_data import load_coin_data
from src.dl.sequence.model import CryptoLSTM

def extract_lstm_scores():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("==================================================")
    print("MENG-EKSTRAK SKOR DL SEQUENCE (LSTM META-FEATURE)")
    print("==================================================")
    print(f"Device: {device}")
    
    model_path = Path("models/dl/sequence/ALL_lstm_model.pth")
    if not model_path.exists():
        print(f"Model LSTM tidak ditemukan di {model_path}!")
        return
        
    model = CryptoLSTM().to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    
    coins = ["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE"]
    window_size = 60
    
    results = []
    
    for coin in coins:
        print(f"Memproses {coin}...")
        df = load_coin_data(coin, "4h")
        df = df.sort_values("open_time").reset_index(drop=True)
        
        from src.dl.sequence.data import CryptoSequenceDataset
        from torch.utils.data import DataLoader
        
        times = df['open_time'].values
        
        dataset = CryptoSequenceDataset(df, window_size=window_size)
        loader = DataLoader(dataset, batch_size=256, shuffle=False)
        
        all_probs = []
        with torch.no_grad():
            for x_batch, _ in tqdm(loader, desc=f"Ext {coin}"):
                x_batch = x_batch.to(device)
                logits = model(x_batch)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                all_probs.extend(probs)
                
        # The dataset prediction for index i maps to timestamp idx + window_size - 1
        start_idx = window_size - 1
        for i, prob in enumerate(all_probs):
            results.append({
                "coin": coin,
                "open_time": times[start_idx + i],
                "lstm_score": prob
            })
            
    out_df = pd.DataFrame(results)
    out_path = Path("data/dl/sequence/lstm_scores.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    
    print(f"\nEkstraksi LSTM selesai! Disimpan ke {out_path}")

if __name__ == "__main__":
    extract_lstm_scores()
