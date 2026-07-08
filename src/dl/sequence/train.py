import torch
import torch.nn as nn
import torch.optim as optim
from src.dl.sequence.data import create_dl_dataloaders
from src.dl.sequence.model import CryptoLSTM

def train_dl_model(df, epochs=10, batch_size=32, lr=1e-3, model_save_path="models/lstm_model.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_loader, val_loader = create_dl_dataloaders(df, batch_size=batch_size)
    
    # Calculate pos_weight from training set to handle class imbalance
    # Subset dataset indices
    indices = train_loader.dataset.indices
    train_targets = train_loader.dataset.dataset.targets[indices]
    num_pos = (train_targets == 1).sum()
    num_neg = (train_targets == 0).sum()
    
    spw = num_neg / num_pos if num_pos > 0 else 1.0
    pos_weight = torch.tensor([spw], dtype=torch.float32).to(device)
    print(f"  ⚖️ scale_pos_weight (pos_weight): {spw:.4f}")
    
    model = CryptoLSTM().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
                
        val_loss /= len(val_loader) if len(val_loader) > 0 else 1
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Create dir if not exists
            import os
            os.makedirs(os.path.dirname(model_save_path) if os.path.dirname(model_save_path) else '.', exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'input_size': 5, 'hidden_size': 64, 'num_layers': 2}, model_save_path)
            
    return model_save_path
