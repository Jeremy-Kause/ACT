import pandas as pd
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
    if hasattr(model, 'feature_names_in_'):
        X_test = X_test[model.feature_names_in_]
        
    meta_test = pd.read_parquet(f'data/ml/features/{coin}_meta_test.parquet')
    df_4h = pd.read_csv(f'data/raw/{coin}_4h.csv', parse_dates=['open_time']).set_index('open_time')
    df_1h = pd.read_csv(f'data/raw/{coin}_1h.csv', parse_dates=['open_time']).set_index('open_time')
    
    y_proba = model.predict_proba(X_test)[:, 1]
    
    total_trades = 0
    wins = 0
    balance = 100.0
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
                balance *= (1 + t_prof)
                
    wr = (wins / total_trades * 100) if total_trades > 0 else 0
    return total_trades, wr, balance

print('='*90)
print('KOMPARASI DOLLAR: INDIVIDUAL vs COMBINED PADA SEMUA KOIN (Modal $100 per koin)')
print('Threshold: 0.55 | SL: 2% | TP: 3% | Compounding Active')
print('='*90)

with open('models/COMBINED_entry_model.pkl', 'rb') as f:
    combined_model = pickle.load(f)

coins = ['BTC', 'ETH', 'BNB', 'SOL', 'XRP', 'ADA', 'DOGE']
results = []

c_t_trades, c_t_balance = 0, 0.0
i_t_trades, i_t_balance = 0, 0.0

print(f"{'Coin':<6} | {'INDIVIDUAL MODEL (End Balance)':<35} | {'COMBINED MODEL (End Balance)':<35}")
print('-'*90)

for c in coins:
    # Run Combined Model
    c_tr, c_wr, c_bal = evaluate_coin(c, combined_model)
    c_t_trades += c_tr
    c_t_balance += c_bal
    
    # Run Individual Model
    model_path = f'models/{c}_entry_model.pkl'
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            indiv_model = pickle.load(f)
        i_tr, i_wr, i_bal = evaluate_coin(c, indiv_model)
        i_t_trades += i_tr
        i_t_balance += i_bal
        
        indiv_str = f"${i_bal:>7.2f} ({i_tr} trades, WR {i_wr:>4.1f}%)"
    else:
        indiv_str = "N/A"
        i_bal = 0
        
    comb_str = f"${c_bal:>7.2f} ({c_tr} trades, WR {c_wr:>4.1f}%)"
    
    # Check which is better
    winner = "â—„ INDIV" if i_bal > c_bal else ("COMB â–º" if c_bal > i_bal else "TIE")
    
    print(f"{c:<6} | {indiv_str:<35} | {comb_str:<35} | {winner}")

print('='*90)
print(f"{'TOTAL':<6} | ${i_t_balance:>7.2f} dari $700 modal                  | ${c_t_balance:>7.2f} dari $700 modal                  |")
print('='*90)


