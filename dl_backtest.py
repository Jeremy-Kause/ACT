import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from dl_model import CryptoLSTM
from dl_data import CryptoSequenceDataset

def predict_dl(df: pd.DataFrame, model_path: str, window_size: int = 60) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = CryptoLSTM().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # We need to preserve the length of the original df
    probs = np.zeros(len(df))
    
    if len(df) < window_size:
        return probs
        
    # We can use the Dataset class to handle the sliding window
    # Add dummy target just to satisfy Dataset
    df_temp = df.copy()
    df_temp['target'] = 0.0 
    
    dataset = CryptoSequenceDataset(df_temp, window_size)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    with torch.no_grad():
        idx = window_size - 1
        for X, _ in loader:
            X = X.to(device)
            logit = model(X)
            # Apply sigmoid and flatten to 1D array
            prob = torch.sigmoid(logit).view(-1).cpu().numpy()
            batch_size = len(prob)
            probs[idx:idx + batch_size] = prob
            idx += batch_size
            
    return probs
