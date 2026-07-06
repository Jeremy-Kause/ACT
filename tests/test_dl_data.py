import pandas as pd
import numpy as np
import torch
from dl_data import CryptoSequenceDataset

def test_dataset_shapes():
    # Mock data: 100 rows, 5 features (OHLCV), plus 'target'
    data = np.random.rand(100, 6)
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume', 'target'])
    
    dataset = CryptoSequenceDataset(df, window_size=60)
    assert len(dataset) == 100 - 60 + 1
    
    X, y = dataset[0]
    assert isinstance(X, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert X.shape == (60, 5)  # 60 candles, 5 features
    assert y.shape == (1,)
