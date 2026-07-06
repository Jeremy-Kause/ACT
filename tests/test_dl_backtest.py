import pandas as pd
import numpy as np
import torch
from dl_model import CryptoLSTM
from dl_backtest import predict_dl

def test_dl_inference(tmp_path):
    # Mock data and model
    data = np.random.rand(100, 5)
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume'])
    
    model = CryptoLSTM()
    model_path = tmp_path / "test_inf_model.pth"
    torch.save(model.state_dict(), model_path)
    
    probs = predict_dl(df, str(model_path), window_size=60)
    
    assert len(probs) == len(df)
    # The first 59 rows should be 0.0 (not enough history)
    assert np.all(probs[:59] == 0.0)
    # 60th row should have a probability
    assert 0.0 <= probs[59] <= 1.0
