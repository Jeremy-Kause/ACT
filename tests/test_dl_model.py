import torch
from dl_model import CryptoLSTM

def test_model_forward():
    model = CryptoLSTM(input_size=5, hidden_size=64, num_layers=2)
    # Batch of 32, Sequence of 60, 5 features
    mock_input = torch.rand(32, 60, 5)
    
    output = model(mock_input)
    assert output.shape == (32, 1)
    # Output should be raw logits (no sigmoid) since we use BCEWithLogitsLoss
