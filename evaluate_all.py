import pandas as pd
import numpy as np
import pickle
import os

def simulate_trade(entry_price, df_future_1h, sl_pct, tp_pct):
    sl_price = entry_price * (1 - sl_pct)
    tp_price = entry_price * (1 + tp_pct)
    for idx, row in df_future_1h.iterrows():
        if row['low'] <= sl_price: return -sl_pct, idx
        if row['high'] >= tp_price: return tp_pct, idx
    if len(df_future_1h) > 0:
        return (df_future_1h.iloc[-1]['close'] - entry_price) / entry_price, df_future_1h.index[-1]
    return 0, None

def evaluate_coin(coin, model, threshold=0.55, sl=0.02, tp=0.03):
    X_test = pd.read_parquet(f'data/ml/features/{coin}_X_test.parquet')
    meta_test = pd.read_parquet(f'data/ml/features/{coin}_meta_test.parquet')
    df_4h = pd.read_csv(f'data/raw/{coin}_4h.csv', parse_dates=['open_time']).set_index('open_time')
    df_1h = pd.read_csv(f'data/raw/{coin}_1h.csv', parse_dates=['open_time']).set_index('open_time')
    
    y_proba = model.predict_proba(X_test)[:, 1]
    
    total_trades = 0
    wins = 0
    loss = 0
    profit = 0.0
    
    in_trade = False
    exit_time = None
    
    for i in range(len(meta_test)):
        current_time = meta_test.iloc[i]['open_time']
        if current_time.tzinfo is None: current_time = current_time.tz_localize('UTC')
        
        if in_trade and exit_time is not None and current_time <= exit_time: continue
        
        if y_proba[i] >= threshold:
            try: entry_price = df_4h.loc[current_time]['close']
            except: continue
            
            exit_start_time = current_time + pd.Timedelta(hours=4)
            df_f = df_1h.loc[exit_start_time:]
            if len(df_f) > 1:
                df_f = df_f.iloc[1:]
                t_prof, t_exit = simulate_trade(entry_price, df_f, sl, tp)
                in_trade = True
                exit_time = t_exit if t_exit is not None else current_time
                total_trades += 1
                if t_prof > 0: wins += 1
                else: loss += 1
                profit += t_prof
                
    wr = (wins / total_trades * 100) if total_trades > 0 else 0
    return total_trades, wins, loss, wr, profit * 100

print('='*70)
print('EVALUASI SMC HYBRID (COMBINED MODEL) PADA SEMUA KOIN - UNSEEN DATA')
print('Threshold: 0.55 | SL: 2% | TP: 3%')
print('='*70)

with open('models/COMBINED_entry_model.pkl', 'rb') as f:
    model = pickle.load(f)

coins = ['BTC', 'ETH', 'BNB', 'SOL', 'XRP', 'ADA', 'DOGE']
results = []
t_trades, t_wins, t_loss, t_profit = 0, 0, 0, 0.0

for c in coins:
    tr, w, l, wr, pr = evaluate_coin(c, model)
    results.append(f'{c:<6} | Trades: {tr:<3} | Win: {w:<3} | Loss: {l:<3} | WR: {wr:>5.1f}% | Profit: {pr:>6.2f}%')
    t_trades += tr
    t_wins += w
    t_loss += l
    t_profit += pr

for r in results: print(r)
print('-'*70)
total_wr = (t_wins / t_trades * 100) if t_trades > 0 else 0
print(f'TOTAL  | Trades: {t_trades:<3} | Win: {t_wins:<3} | Loss: {t_loss:<3} | WR: {total_wr:>5.1f}% | Profit: {t_profit:>6.2f}%')
print('='*70)
