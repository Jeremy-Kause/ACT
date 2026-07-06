# Deep Learning Sequence Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a PyTorch LSTM pipeline (Dataset, Model, Training loop, Backtest integration) that uses sequential OHLCV data to predict trading entries.

**Architecture:** A multi-layer LSTM model that processes a rolling window of past candle data (OHLCV) normalized as percentage changes. The output is a binary probability generated through a dense layer with sigmoid activation.

**Tech Stack:** Python, PyTorch, Pandas, Numpy, Pytest.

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

---

### Task 2: LSTM Model Architecture (`dl_model.py`)

**Files:**
- Create: `dl_model.py`
- Create: `tests/test_dl_model.py`

**Interfaces:**
- Consumes: Output shapes from `CryptoSequenceDataset` (Batch, 60, 5).
- Produces: `CryptoLSTM(nn.Module)` which outputs (Batch, 1).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dl_model.py
import torch
from dl_model import CryptoLSTM

def test_model_forward():
    model = CryptoLSTM(input_size=5, hidden_size=64, num_layers=2)
    # Batch of 32, Sequence of 60, 5 features
    mock_input = torch.rand(32, 60, 5)
    
    output = model(mock_input)
    assert output.shape == (32, 1)
    # Output should be raw logits (no sigmoid) since we use BCEWithLogitsLoss
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dl_model.py -v`
Expected: FAIL with "No module named 'dl_model'"

- [ ] **Step 3: Write minimal implementation**

```python
# dl_model.py
import torch
import torch.nn as nn

class CryptoLSTM(nn.Module):
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, dropout=0.2):
        super(CryptoLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # batch_first=True means input shape is (batch, seq, feature)
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_size)
        out, (h_n, c_n) = self.lstm(x)
        
        # Take the output of the last time step
        out = out[:, -1, :] 
        
        out = self.fc1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.fc2(out) # Returns logits
        return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dl_model.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dl_model.py tests/test_dl_model.py
git commit -m "feat: add LSTM model architecture"
```

---

### Task 3: Training Loop (`dl_train.py`)

**Files:**
- Create: `dl_train.py`
- Create: `tests/test_dl_train.py`

**Interfaces:**
- Consumes: `CryptoSequenceDataset`, `CryptoLSTM`
- Produces: `train_dl_model(df, ...)` function that trains and saves `.pth`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_dl_train.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dl_train.py -v`
Expected: FAIL with "No module named 'dl_train'"

- [ ] **Step 3: Write minimal implementation**

```python
# dl_train.py
import torch
import torch.nn as nn
import torch.optim as optim
from dl_data import create_dl_dataloaders
from dl_model import CryptoLSTM

def train_dl_model(df, epochs=10, batch_size=32, lr=1e-3, model_save_path="models/lstm_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_loader, val_loader = create_dl_dataloaders(df, batch_size=batch_size)
    
    model = CryptoLSTM().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
                
        val_loss /= len(val_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Create dir if not exists
            import os
            os.makedirs(os.path.dirname(model_save_path) if os.path.dirname(model_save_path) else '.', exist_ok=True)
            torch.save(model.state_dict(), model_save_path)
            
    return model_save_path
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_dl_train.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add dl_train.py tests/test_dl_train.py
git commit -m "feat: add training loop for LSTM model"
```

---

### Task 4: Inference / Backtest Integration (`dl_backtest.py`)

**Files:**
- Create: `dl_backtest.py`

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
