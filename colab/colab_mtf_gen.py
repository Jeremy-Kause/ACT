import os
import sys
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from pathlib import Path
from tqdm import tqdm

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

def generate_mtf_image(df_1d, df_4h, df_1h, save_path):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(3.2, 3.2), dpi=100)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05)
    fig.patch.set_facecolor('black')
    
    # Top: 1D (Macro)
    if len(df_1d) > 0: plot_candlestick(ax1, df_1d)
    else: ax1.axis('off'); ax1.set_facecolor('black')
        
    # Mid: 4H (Setup)
    if len(df_4h) > 0: plot_candlestick(ax2, df_4h)
    else: ax2.axis('off'); ax2.set_facecolor('black')
        
    # Bot: 1H (Trigger)
    if len(df_1h) > 0: plot_candlestick(ax3, df_1h)
    else: ax3.axis('off'); ax3.set_facecolor('black')
    
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor='none', pad_inches=0)
    plt.close(fig)

def create_mtf_dataset(coins=["BTC", "ETH", "BNB", "SOL", "XRP", "ADA", "DOGE"], window_size=60):
    print("="*60)
    print(f"MTF SPATIAL VISION GENERATOR (1D, 4H, 1H)")
    print("="*60)
    
    base_dir = Path("dataset_mtf")
    for phase in ['train', 'test']:
        for label in ['1_buy', '0_hold']:
            (base_dir / phase / label).mkdir(parents=True, exist_ok=True)
            
    total_images = 0
    for coin in coins:
        print(f"\n▶ Processing {coin}...")
        
        # Load raw data and convert open_time to datetime index for easy alignment
        try:
            raw_dir = "raw" if os.path.exists("raw") else "data/raw"
            labeled_dir = "labeled" if os.path.exists("labeled") else "data/labeled"
            
            df_1d = pd.read_csv(f"{raw_dir}/{coin}_1d.csv", parse_dates=['open_time']).set_index('open_time')
            df_4h = pd.read_csv(f"{raw_dir}/{coin}_4h.csv", parse_dates=['open_time']).set_index('open_time')
            df_1h = pd.read_csv(f"{raw_dir}/{coin}_1h.csv", parse_dates=['open_time']).set_index('open_time')
            df_label = pd.read_csv(f"{labeled_dir}/{coin}_4h_labeled.csv", parse_dates=['open_time'])
        except FileNotFoundError:
            print(f"⚠ Missing data for {coin}. Skipping.")
            continue
            
        df_label = df_label.dropna(subset=['label']).reset_index(drop=True)
        split_idx = int(len(df_label) * 0.8)
        
        for i in tqdm(range(len(df_label)), desc=f"{coin} MTF"):
            row = df_label.iloc[i]
            target_time = row['open_time']
            label = int(row['label'])
            
            # Extract historical windows ending at target_time
            w_1d = df_1d.loc[:target_time].tail(window_size)
            w_4h = df_4h.loc[:target_time].tail(window_size)
            w_1h = df_1h.loc[:target_time].tail(window_size)
            
            # Skip if we don't have enough history
            if len(w_4h) < window_size:
                continue
                
            is_train = i < split_idx
            save_dir = base_dir / ('train' if is_train else 'test') / ('1_buy' if label == 1 else '0_hold')
            timestamp = target_time.strftime("%Y%m%d_%H%M")
            filename = save_dir / f"{coin}_{timestamp}.png"
            
            generate_mtf_image(w_1d, w_4h, w_1h, filename)
            total_images += 1
            
    print(f"\n✅ Finished generating {total_images} MTF images into {base_dir.absolute()}")

if __name__ == "__main__":
    create_mtf_dataset()
