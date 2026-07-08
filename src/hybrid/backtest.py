import os
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm

def simulate_trade(entry_price, df_future_1h, sl_pct, tp_pct):
    """
    Simulasi trade ke masa depan menggunakan data 1H.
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
            
    # Jika sampai akhir belum exit
    if len(df_future_1h) > 0:
        last_price = df_future_1h.iloc[-1]['close']
        profit_pct = (last_price - entry_price) / entry_price
        return profit_pct, df_future_1h.index[-1]
        
    return 0, None

def run_hybrid_backtest(coin="BTC", threshold=0.70, sl_pct=0.02, tp_pct=0.04):
    print("="*60)
    print(f"ðŸš€ MEMULAI HYBRID BACKTEST (ML + DL) PADA {coin}")
    print(f"   Threshold : {threshold}")
    print(f"   Risk      : -{sl_pct*100:.1f}%")
    print(f"   Reward    : +{tp_pct*100:.1f}%")
    print("="*60)

    # 1. Load Model XGBoost
    model_path = f"models/ml/{coin}_entry_model.pkl"
    if not os.path.exists(model_path):
        print(f"âŒ Error: Model {model_path} tidak ditemukan!")
        return

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # 2. Load Pre-processed Features & Meta (Hanya Data Masa Depan / Test Set)
    print("ðŸ“‚ Membaca data historis Test Set (Masa Depan)...")
    X_test = pd.read_parquet(f"data/ml/features/{coin}_X_test.parquet")
    meta_test = pd.read_parquet(f"data/ml/features/{coin}_meta_test.parquet")
    
    # 3. Load Raw Data untuk Simulasi Exit (Harga Asli)
    df_4h = pd.read_csv(f"data/raw/{coin}_4h.csv", parse_dates=['open_time'])
    df_4h['open_time'] = pd.to_datetime(df_4h['open_time'], utc=True)
    df_4h = df_4h.set_index('open_time')
    
    df_1h = pd.read_csv(f"data/raw/{coin}_1h.csv", parse_dates=['open_time'])
    df_1h['open_time'] = pd.to_datetime(df_1h['open_time'], utc=True)
    df_1h = df_1h.set_index('open_time')

    # Prediksi Semua sekaligus (sangat cepat karena XGBoost)
    print("🧠 Melakukan inferensi Hybrid (XGBoost + DL Vision)...")
    y_proba = model.predict_proba(X_test)[:, 1]
    print(f"Max Proba di Test Set: {np.max(y_proba):.4f}")
    
    # Inisialisasi Metrik
    total_trades = 0
    winning_trades = 0
    losing_trades = 0
    total_profit_pct = 0.0
    balance = 1000.0  # Modal Awal
    
    in_trade = False
    exit_time = None
    
    # Loop secara kronologis
    for i in tqdm(range(len(meta_test)), desc="Simulating Time"):
        current_time = meta_test.iloc[i]['open_time']
        # Pastikan current_time UTC
        if current_time.tzinfo is None:
            current_time = current_time.tz_localize('UTC')
            
        prob = y_proba[i]
        
        # Jika sedang ada posisi, tunggu sampai posisi ditutup (jangan buka dobel)
        if in_trade and exit_time is not None and current_time <= exit_time:
            continue
            
        if prob >= threshold:
            try:
                # Karena df_4h sudah tz_localize('UTC'), kita bisa langsung pakai current_time
                entry_price = df_4h.loc[current_time]['close']
            except KeyError as e:
                # Coba cara fallback naive
                print(f"KeyError: {e} di {current_time}")
                continue
                
            # Simulasi Exit dengan data 1H (dimulai setelah candle 4H close)
            # Karena 4H close di current_time + 4 jam, exit mulai dicek dari situ
            exit_start_time = current_time + pd.Timedelta(hours=4)
            df_future_1h = df_1h.loc[exit_start_time:]
            if len(df_future_1h) > 1:
                df_future_1h = df_future_1h.iloc[1:] # Buang candle pertama karena kita masuk saat candle close
                
                trade_profit, trade_exit_time = simulate_trade(entry_price, df_future_1h, sl_pct, tp_pct)
                
                # Update Status
                in_trade = True
                exit_time = trade_exit_time if trade_exit_time is not None else current_time
                
                total_trades += 1
                if trade_profit > 0:
                    winning_trades += 1
                else:
                    losing_trades += 1
                    
                total_profit_pct += trade_profit
                balance = balance * (1 + trade_profit)

    # Cetak Hasil
    print("\n" + "="*50)
    print("ðŸ“ˆ HASIL AKHIR BACKTEST HYBRID ML+DL")
    print("="*50)
    print(f"Total Transaksi : {total_trades}")
    if total_trades > 0:
        win_rate = (winning_trades / total_trades) * 100
        print(f"Win Rate        : {win_rate:.2f}% ({winning_trades} Menang / {losing_trades} Kalah)")
        print(f"Total Return    : {total_profit_pct * 100:.2f}% Gross")
        print(f"Saldo Akhir     : ${balance:.2f} (Modal Awal: $1000)")
        
        # Expected Value
        ev = (win_rate/100 * tp_pct) - ((1 - win_rate/100) * sl_pct)
        print(f"Expected Value  : +{ev*100:.2f}% Net Profit per Trade")
    else:
        print("Tidak ada transaksi yang dieksekusi. Coba turunkan threshold.")
    print("="*50)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--coin", type=str, default="BTC")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--sl", type=float, default=0.02)
    parser.add_argument("--tp", type=float, default=0.04)
    args = parser.parse_args()
    run_hybrid_backtest(args.coin, threshold=args.threshold, sl_pct=args.sl, tp_pct=args.tp)
