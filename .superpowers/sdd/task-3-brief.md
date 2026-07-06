## Global Constraints

- Must use PyTorch (`torch`, `torch.nn`, `torch.optim`).
- Input sequences must have a fixed window length (e.g., $W=60$).
- Code must be DRY, well-commented, and robust against memory leaks.
- Avoid modifying the existing XGBoost pipeline.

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
