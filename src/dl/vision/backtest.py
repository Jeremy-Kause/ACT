import os
import torch
import torch.nn as nn
from torchvision import models, transforms
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from PIL import Image
import io
from tqdm import tqdm

# --- 1. Fungsi Generator Gambar (In-Memory) ---
def plot_candlestick(ax, df_window):
    opens, closes = df_window['open'].values, df_window['close'].values
    highs, lows = df_window['high'].values, df_window['low'].values
    x = np.arange(len(df_window))
    
    up = closes >= opens
    down = ~up
    
    # Wicks
    lines = [[(i, lows[i]), (i, highs[i])] for i in range(len(x))]
    lc = LineCollection(lines, colors=['#2ca02c' if u else '#d62728' for u in up], linewidths=1)
    ax.add_collection(lc)
    
    # Bodies
    heights = np.maximum(np.abs(closes - opens), 0.0001)
    ax.bar(x[up], heights[up], bottom=opens[up], color='#2ca02c', width=0.8, edgecolor='none')
    ax.bar(x[down], heights[down], bottom=closes[down], color='#d62728', width=0.8, edgecolor='none')
    
    # Bollinger Bands
    if 'close' in df_window:
        close_series = df_window['close']
        ma20 = close_series.rolling(20, min_periods=1).mean().values
        std20 = close_series.rolling(20, min_periods=1).std().fillna(0).values
        ax.plot(x, ma20 + (std20 * 2), color='cyan', linewidth=0.5, alpha=0.5)
        ax.plot(x, ma20 - (std20 * 2), color='cyan', linewidth=0.5, alpha=0.5)
        
    ax.axhline(y=np.max(highs), color='white', linestyle='--', linewidth=0.5, alpha=0.5)
    ax.axhline(y=np.min(lows), color='white', linestyle='--', linewidth=0.5, alpha=0.5)
    
    ax.set_xlim(-1, len(x))
    margin = (np.max(highs) - np.min(lows)) * 0.05
    ax.set_ylim(np.min(lows) - margin, np.max(highs) + margin)
    ax.axis('off')
    ax.set_facecolor('black')

def generate_mtf_tensor(df_1d, df_4h, df_1h, transform):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(3.2, 3.2), dpi=100)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05)
    fig.patch.set_facecolor('black')
    
    if len(df_1d) > 0: plot_candlestick(ax1, df_1d)
    else: ax1.axis('off'); ax1.set_facecolor('black')
        
    if len(df_4h) > 0: plot_candlestick(ax2, df_4h)
    else: ax2.axis('off'); ax2.set_facecolor('black')
        
    if len(df_1h) > 0: plot_candlestick(ax3, df_1h)
    else: ax3.axis('off'); ax3.set_facecolor('black')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', facecolor=fig.get_facecolor(), edgecolor='none', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    
    img = Image.open(buf).convert('RGB')
    tensor = transform(img).unsqueeze(0)
    return tensor

# --- 2. Simulasi Trading Exit ---
def simulate_trade(entry_price, df_future_1h, sl_pct=0.02, tp_pct=0.04):
    """
    Simulasi trade ke masa depan menggunakan data 1H.
    Mengembalikan: (profit_pct, exit_time)
    """
    sl_price = entry_price * (1 - sl_pct)
    tp_price = entry_price * (1 + tp_pct)
    
    for idx, row in df_future_1h.iterrows():
        # Cek stop loss (kena shadow/low)
        if row['low'] <= sl_price:
            return -sl_pct, idx
        # Cek take profit (kena shadow/high)
        if row['high'] >= tp_price:
            return tp_pct, idx
            
    # Jika sampai akhir data belum kena SL/TP, tutup di harga penutupan terakhir
    if len(df_future_1h) > 0:
        last_price = df_future_1h.iloc[-1]['close']
        profit_pct = (last_price - entry_price) / entry_price
        return profit_pct, df_future_1h.index[-1]
        
    return 0, None

# --- 3. Main Backtester ---
def run_backtest(coin="BTC", threshold=0.85):
    print(f"--- Memulai Backtest CNN Vision MTF pada {coin} ---")
    print(f"Menggunakan Threshold Confidence: {threshold}")
    
    # Setup Model
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    
    model_path = 'models/dl/vision/best_mtf_vision_model.pth'
    if not os.path.exists(model_path):
        print(f"ERROR: Model tidak ditemukan di {model_path}!")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load Data (Hanya ambil data Test Set: anggaplah dari Maret 2026 ke atas)
    print("Membaca data historis...")
    df_1d = pd.read_csv(f"data/raw/{coin}_1d.csv", parse_dates=['open_time']).set_index('open_time')
    df_4h = pd.read_csv(f"data/raw/{coin}_4h.csv", parse_dates=['open_time']).set_index('open_time')
    df_1h = pd.read_csv(f"data/raw/{coin}_1h.csv", parse_dates=['open_time']).set_index('open_time')
    
    # Tentukan test period
    start_test_date = pd.to_datetime("2026-03-01", utc=True)
    df_4h_test = df_4h[df_4h.index >= start_test_date]
    
    if len(df_4h_test) == 0:
        print("Data test set kosong!")
        return
        
    print(f"Total langkah waktu (4H candles): {len(df_4h_test)}")
    
    # Metrik
    total_trades = 0
    winning_trades = 0
    losing_trades = 0
    total_profit_pct = 0.0
    balance = 1000.0  # Modal awal $1000
    
    window_size = 60
    in_trade = False
    
    for current_time, row in tqdm(df_4h_test.iterrows(), total=len(df_4h_test)):
        if in_trade:
            continue # Kita abaikan sinyal jika sedang punya posisi terbuka
            
        # Ambil historical window
        w_1d = df_1d.loc[:current_time].tail(window_size)
        w_4h = df_4h.loc[:current_time].tail(window_size)
        w_1h = df_1h.loc[:current_time].tail(window_size)
        
        if len(w_4h) < window_size:
            continue
            
        # Generate gambar di RAM dan ubah ke Tensor
        tensor_img = generate_mtf_tensor(w_1d, w_4h, w_1h, transform)
        tensor_img = tensor_img.to(device)
        
        # Prediksi
        with torch.no_grad():
            output = model(tensor_img).squeeze()
            prob = torch.sigmoid(output).item()
            
        if prob >= threshold:
            # Sinyal BUY
            entry_price = row['close']
            
            # Simulasi ke depan dengan data 1H
            df_future_1h = df_1h.loc[current_time:]
            # Kita buang candle 1h yang pertama karena itu waktu open posisi
            if len(df_future_1h) > 1:
                df_future_1h = df_future_1h.iloc[1:]
                
                # Risk/Reward 1:2 (SL 2%, TP 4%) untuk profitabilitas absolut
                trade_profit, _ = simulate_trade(entry_price, df_future_1h, sl_pct=0.02, tp_pct=0.04)
                
                total_trades += 1
                if trade_profit > 0:
                    winning_trades += 1
                else:
                    losing_trades += 1
                    
                total_profit_pct += trade_profit
                
                # Compound balance
                balance = balance * (1 + trade_profit)

    print("\n" + "="*50)
    print("HASIL BACKTEST VISION CNN")
    print("="*50)
    print(f"Coin            : {coin}")
    print(f"Total Trades    : {total_trades}")
    if total_trades > 0:
        win_rate = (winning_trades / total_trades) * 100
        print(f"Win Rate        : {win_rate:.2f}% ({winning_trades} W / {losing_trades} L)")
        print(f"Total Return    : {total_profit_pct * 100:.2f}%")
        print(f"Saldo Akhir     : ${balance:.2f} (Modal Awal: $1000)")
    else:
        print("Tidak ada satupun sinyal Buy yang dipicu. (Threshold mungkin terlalu tinggi)")
    print("="*50)

if __name__ == "__main__":
    # Kamu bisa mengganti threshold atau koin di sini
    run_backtest(coin="BTC", threshold=0.85)
