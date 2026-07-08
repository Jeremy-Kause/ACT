import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

cutoff_date = pd.to_datetime('2026-03-01', utc=True)
COINS = ['BTC', 'BNB', 'SOL', 'XRP', 'ETH', 'ADA', 'DOGE']

def evaluate_predictions(y_true, y_prob, name):
    if len(y_true) == 0:
        return
    y_pred = (y_prob >= 0.50).astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    print(f"{name:<12} Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

# Load all true labels
labels_list = []
for coin in COINS:
    try:
        df = pd.read_csv(f'data/labeled/{coin}_4h_labeled.csv', parse_dates=['open_time'])
        df['open_time'] = pd.to_datetime(df['open_time'], utc=True)
        df['coin'] = coin
        labels_list.append(df[['coin', 'open_time', 'label']])
    except:
        pass
df_true = pd.concat(labels_list, ignore_index=True)
df_true = df_true[df_true['open_time'] >= cutoff_date]

print('='*80)
print('EVALUATION ON UNSEEN TEST SET (>= 2026-03-01) FOR ALL COINS')
print('='*80)

# Evaluate ResNet18
try:
    df_dl = pd.read_csv('data/dl/vision/dl_scores.csv', parse_dates=['open_time'])
    df_dl['open_time'] = pd.to_datetime(df_dl['open_time'], utc=True)
    merged = pd.merge(df_true, df_dl, on=['coin', 'open_time'])
    evaluate_predictions(merged['label'], merged['dl_vision_score'], 'ResNet18')
except Exception as e:
    print('ResNet18: ', e)

# Evaluate LSTM
try:
    df_lstm = pd.read_csv('data/dl/sequence/lstm_scores.csv', parse_dates=['open_time'])
    df_lstm['open_time'] = pd.to_datetime(df_lstm['open_time'], utc=True)
    merged = pd.merge(df_true, df_lstm, on=['coin', 'open_time'])
    evaluate_predictions(merged['label'], merged['lstm_score'], 'LSTM')
except Exception as e:
    print('LSTM: ', e)

