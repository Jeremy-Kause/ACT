import torch
import pandas as pd
import numpy as np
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
    
    with torch.no_grad():
        for i in range(len(dataset)):
            X, _ = dataset[i]
            # Add batch dimension
            X = X.unsqueeze(0).to(device)
            logit = model(X)
            # Apply sigmoid to get probability
            prob = torch.sigmoid(logit).item()
            # The prediction corresponds to the end of the window
            probs[i + window_size - 1] = prob
            
    return probs
