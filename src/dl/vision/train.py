import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
import copy
from sklearn.metrics import f1_score, precision_score, recall_score
import numpy as np
from pathlib import Path

def train_mtf_vision():
    print("="*60)
    print("DEEP LEARNING MTF VISION PIPELINE - LOCAL TRAINING")
    print("="*60)
    
    dataset_dir = 'data/dataset_mtf'
    if not os.path.exists(dataset_dir):
        print(f"❌ Error: {dataset_dir} not found. Run dl_vision_data_gen.py first.")
        return

    # 1. Persiapan Data
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    print(f"📂 Loading images from {dataset_dir}...")
    image_datasets = {x: datasets.ImageFolder(os.path.join(dataset_dir, x), data_transforms[x]) for x in ['train', 'test']}

    class_counts = [0, 0]
    for _, label in image_datasets['train'].samples:
        class_counts[label] += 1
        
    print(f"  Train : {len(image_datasets['train'])} images ({class_counts[1]} BUY, {class_counts[0]} HOLD)")
    print(f"  Test  : {len(image_datasets['test'])} images")

    class_weights = [1.0 / count for count in class_counts]
    sample_weights = [class_weights[label] for _, label in image_datasets['train'].samples]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=64, sampler=sampler, num_workers=0),
        'test': DataLoader(image_datasets['test'], batch_size=64, shuffle=False, num_workers=0)
    }

    # 2. Arsitektur ResNet18
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n🚀 Mulai Pelatihan 3-Timeframe di: {device}")

    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 1)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=1e-4)

    # 3. Looping Pelatihan (15 Epochs)
    num_epochs = 15
    best_model_wts = copy.deepcopy(model.state_dict())
    best_loss = float('inf')

    for epoch in range(num_epochs):
        print(f'\nEpoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'test']:
            if phase == 'train': model.train()
            else: model.eval()

            running_loss = 0.0
            
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device).float()
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs).squeeze()
                    loss = criterion(outputs, labels)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f}')

            if phase == 'test' and epoch_loss < best_loss:
                best_loss = epoch_loss
                best_model_wts = copy.deepcopy(model.state_dict())

    # 4. Threshold Scanning (Evaluasi Mandiri)
    print("\n🔍 MELAKUKAN EVALUASI THRESHOLD PADA TEST SET...")
    model.load_state_dict(best_model_wts)
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs = inputs.to(device)
            outputs = model(inputs).squeeze()
            probs = torch.sigmoid(outputs).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    print(f"\n{'Thresh':<8} {'Precision':<10} {'Recall':<8} {'F1 Score':<10}")
    print('-' * 40)
    for t in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]:
        preds = (all_probs >= t).astype(int)
        prec = precision_score(all_labels, preds, zero_division=0)
        rec = recall_score(all_labels, preds, zero_division=0)
        f1 = f1_score(all_labels, preds, zero_division=0)
        print(f"{t:<8.2f} {prec:<10.4f} {rec:<8.4f} {f1:<10.4f}")

    # 5. Simpan Model Terbaik
    Path("models").mkdir(exist_ok=True)
    model_path = 'models/dl/vision/best_mtf_vision_model.pth'
    torch.save(model.state_dict(), model_path)
    print(f"\n✅ Pelatihan selesai! Model terbaik disimpan di '{model_path}'.")

if __name__ == "__main__":
    train_mtf_vision()
