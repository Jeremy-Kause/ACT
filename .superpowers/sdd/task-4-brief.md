## Global Constraints

- Must use PyTorch (`torch`, `torch.nn`, `torch.optim`).
- Input sequences must have a fixed window length (e.g., $W=60$).
- Code must be DRY, well-commented, and robust against memory leaks.
- Avoid modifying the existing XGBoost pipeline.

---

### Task 4: Inference / Backtest Integration (`dl_backtest.py`)

**Files:**
- Create: `dl_backtest.py`
- Create: `tests/test_dl_backtest.py`

**Interfaces:**
- Consumes: `CryptoLSTM`, PyTorch weights.
- Produces: `predict_dl(df, model_path)` which outputs a probability array matching the DataFrame index.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dl_backtest.py
import pandas as pd
import numpy as np
import torch
from dl_model import CryptoLSTM
from dl_backtest import predict_dl

def test_dl_inference():
    # Mock data and model
    data = np.random.rand(100, 5)
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume'])
    
    model = CryptoLSTM()
    torch.save(model.state_dict(), "test_inf_model.pth")
    
    probs = predict_dl(df, "test_inf_model.pth", window_size=60)
    
    assert len(probs) == len(df)
    # The first 59 rows should be 0.0 (not enough history)
    assert np.all(probs[:59] == 0.0)
    # 60th row should have a probability
    assert 0.0 <= probs[60] <= 1.0
    
    import os
    os.remove("test_inf_model.pth")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dl_backtest.py -v`
Expected: FAIL with "No module named 'dl_backtest'"

- [ ] **Step 3: Write minimal implementation**

```python
# dl_backtest.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dl_backtest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dl_backtest.py tests/test_dl_backtest.py
git commit -m "feat: add inference engine for LSTM backtesting"
```
