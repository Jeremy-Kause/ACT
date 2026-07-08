import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class CryptoSequenceDataset(Dataset):
    def __init__(self, df: pd.DataFrame, window_size: int = 60):
        self.window_size = window_size
        self.features = df[['open', 'high', 'low', 'close', 'volume']].values
        self.targets = df['target'].values if 'target' in df.columns else np.zeros(len(df))
        
        # Simple normalization: divide by the first row in the window
        # For a robust approach, log returns could be used. Here we use relative scaling.
        
    def __len__(self):
        return len(self.features) - self.window_size + 1
        
    def __getitem__(self, idx):
        # Extract window
        window = self.features[idx:idx + self.window_size].copy()
        
        # Normalize OHLC (indices 0-3) relative to the first candle's close price (index 3)
        base_price = window[0, 3] if window[0, 3] != 0 else 1.0
        window[:, :4] = window[:, :4] / base_price
        
        # Normalize volume (index 4) separately
        base_volume = window[0, 4] if window[0, 4] != 0 else 1.0
        window[:, 4] = window[:, 4] / base_volume
        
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
