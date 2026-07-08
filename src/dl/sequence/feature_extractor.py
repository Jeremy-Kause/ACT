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
        
        features = df[['open', 'high', 'low', 'close', 'volume']].values
        times = df['open_time'].values
        
        # We need window_size candles to make 1 prediction.
        # The prediction for index i (where i >= 59) uses data from i-59 to i.
        
        for i in tqdm(range(window_size - 1, len(df)), desc=f"Ext {coin}"):
            window = features[i - window_size + 1 : i + 1].copy()
            
            # Normalize OHLC relative to first candle's close
            base_price = window[0, 3] if window[0, 3] != 0 else 1.0
            window[:, :4] = window[:, :4] / base_price
            
            # Normalize volume
            base_volume = window[0, 4] if window[0, 4] != 0 else 1.0
            window[:, 4] = window[:, 4] / base_volume
            
            x_tensor = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
            
            with torch.no_grad():
                logits = model(x_tensor)
                prob = torch.sigmoid(logits).item()
                
            results.append({
                "coin": coin,
                "open_time": times[i],
                "lstm_score": prob
            })
            
    out_df = pd.DataFrame(results)
    out_path = Path("data/dl/sequence/lstm_scores.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    
    print(f"\nEkstraksi LSTM selesai! Disimpan ke {out_path}")

if __name__ == "__main__":
    extract_lstm_scores()
