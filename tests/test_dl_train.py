import pandas as pd
import numpy as np
import os
from dl_train import train_dl_model

def test_training_loop():
    data = np.random.rand(100, 6)
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume', 'target'])
    
    # Train for 1 epoch just to test the loop
    model_path = train_dl_model(df, epochs=1, batch_size=16, model_save_path="test_model.pth")
    assert os.path.exists(model_path)
    os.remove(model_path)
