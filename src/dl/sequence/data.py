import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class CryptoSequenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, window_size: int = 60):
        self.window_size = window_size
        
        df = df.copy()
        # Rekayasa Fitur: Log Returns (Stationary)
        # Menghindari masalah skala harga yang berbeda (BTC $60k vs DOGE $0.1)
        df['log_ret'] = np.log(df['close'] / df['close'].shift(1).replace(0, 1e-8))
        df['high_ret'] = np.log(df['high'] / df['close'].shift(1).replace(0, 1e-8))
        df['low_ret'] = np.log(df['low'] / df['close'].shift(1).replace(0, 1e-8))
        df['vol_ret'] = np.log(df['volume'] / df['volume'].shift(1).replace(0, 1e-8))
        
        df = df.fillna(0)
        
        # Clipping & Scaling agar berada di rentang yang ramah untuk tanh/sigmoid di LSTM
        # Maksimal pergerakan 4H yang wajar adalah 20%, jadi kita clip dan scale
        df['log_ret'] = np.clip(df['log_ret'], -0.2, 0.2) * 5.0
        df['high_ret'] = np.clip(df['high_ret'], -0.2, 0.2) * 5.0
        df['low_ret'] = np.clip(df['low_ret'], -0.2, 0.2) * 5.0
        df['vol_ret'] = np.clip(df['vol_ret'], -3.0, 3.0) / 3.0
        
        self.features = df[['log_ret', 'high_ret', 'low_ret', 'vol_ret']].values
        self.targets = df['target'].values if 'target' in df.columns else np.zeros(len(df))
        
    def __len__(self):
        return len(self.features) - self.window_size + 1
        
    def __getitem__(self, idx):
        window = self.features[idx:idx + self.window_size].copy()
        
        target_idx = idx + self.window_size
        target = self.targets[target_idx] if target_idx < len(self.targets) else 0.0
        
        return torch.tensor(window, dtype=torch.float32), torch.tensor([target], dtype=torch.float32)

def create_dl_dataloaders(df, window_size=60, batch_size=32, train_split=0.8):
    dataset = CryptoSequenceDataset(df, window_size)
    train_size = int(len(dataset) * train_split)
    
    indices = list(range(len(dataset)))
    train_ds = torch.utils.data.Subset(dataset, indices[:train_size])
    val_ds = torch.utils.data.Subset(dataset, indices[train_size:])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader
