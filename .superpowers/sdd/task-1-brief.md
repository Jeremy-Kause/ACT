## Global Constraints

- Must use PyTorch (`torch`, `torch.nn`, `torch.optim`).
- Input sequences must have a fixed window length (e.g., $W=60$).
- Code must be DRY, well-commented, and robust against memory leaks.
- Avoid modifying the existing XGBoost pipeline.

---

### Task 1: Dataset and DataLoader (`dl_data.py`)

**Files:**
- Create: `dl_data.py`
- Create: `tests/test_dl_data.py`

**Interfaces:**
- Produces: `CryptoSequenceDataset(torch.utils.data.Dataset)` and `create_dl_dataloaders(df, window_size, batch_size)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dl_data.py
import pandas as pd
import numpy as np
import torch
from dl_data import CryptoSequenceDataset

def test_dataset_shapes():
    # Mock data: 100 rows, 5 features (OHLCV), plus 'target'
    data = np.random.rand(100, 6)
    df = pd.DataFrame(data, columns=['open', 'high', 'low', 'close', 'volume', 'target'])
    
    dataset = CryptoSequenceDataset(df, window_size=60)
    assert len(dataset) == 100 - 60
    
    X, y = dataset[0]
    assert isinstance(X, torch.Tensor)
    assert isinstance(y, torch.Tensor)
    assert X.shape == (60, 5)  # 60 candles, 5 features
    assert y.shape == (1,)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dl_data.py -v`
Expected: FAIL with "No module named 'dl_data'"

- [ ] **Step 3: Write minimal implementation**

```python
# dl_data.py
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
        return len(self.features) - self.window_size
        
    def __getitem__(self, idx):
        # Extract window
        window = self.features[idx:idx + self.window_size].copy()
        
        # Normalize window relative to its first candle's close price (index 3)
        base_price = window[0, 3] if window[0, 3] != 0 else 1.0
        window = window / base_price
        
        target = self.targets[idx + self.window_size - 1]
        
        return torch.tensor(window, dtype=torch.float32), torch.tensor([target], dtype=torch.float32)

def create_dl_dataloaders(df, window_size=60, batch_size=32, train_split=0.8):
    dataset = CryptoSequenceDataset(df, window_size)
    train_size = int(len(dataset) * train_split)
    val_size = len(dataset) - train_size
    
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dl_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dl_data.py tests/test_dl_data.py
git commit -m "feat: add PyTorch dataset for sequence modeling"
```
