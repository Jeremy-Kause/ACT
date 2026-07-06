import pandas as pd
import numpy as np
import os
from dl_train import train_dl_model

def test_training_loop(tmp_path):
    data = np.random.rand(100, 6)
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume', 'target'])
    
    # Train for 1 epoch just to test the loop
    model_file = tmp_path / "test_model.pth"
    model_path = train_dl_model(df, epochs=1, batch_size=16, model_save_path=str(model_file))
    assert os.path.exists(model_path)
