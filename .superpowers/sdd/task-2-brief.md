## Global Constraints

- Must use PyTorch (`torch`, `torch.nn`, `torch.optim`).
- Input sequences must have a fixed window length (e.g., $W=60$).
- Code must be DRY, well-commented, and robust against memory leaks.
- Avoid modifying the existing XGBoost pipeline.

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
