import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from pathlib import Path
from tqdm import tqdm

class MTFImageDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = []
        for phase in ['train', 'test']:
            phase_dir = os.path.join(root_dir, phase)
            if not os.path.exists(phase_dir): continue
            for label_dir in ['0_hold', '1_buy']:
                d = os.path.join(phase_dir, label_dir)
                if not os.path.exists(d): continue
                for f in os.listdir(d):
                    if f.endswith('.png'):
                        self.image_paths.append(os.path.join(d, f))
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
            
        # Parse filename e.g. BTC_20230501_1200.png
        basename = os.path.basename(path).replace('.png', '')
        parts = basename.split('_')
        coin = parts[0]
        # handle time part: 20230501_1200 -> 2023-05-01 12:00:00
        time_str = f"{parts[1][:4]}-{parts[1][4:6]}-{parts[1][6:8]} {parts[2][:2]}:{parts[2][2:]}:00"
        
        return img, coin, time_str

def extract_features():
    print("="*50)
    print("MENG-EKSTRAK SKOR DL (VISION META-FEATURE)")
    print("="*50)
    
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    model_path = 'models/dl/vision/best_mtf_vision_model.pth'
    if not os.path.exists(model_path):
        print(f"Error: {model_path} tidak ditemukan.")
        return
        
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval()
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = MTFImageDataset('data/dataset_mtf', transform=transform)
    # Gunakan batch_size besar untuk percepat inference di CPU
    dataloader = DataLoader(dataset, batch_size=128, shuffle=False, num_workers=0)
    
    print(f"Total gambar yang akan diproses: {len(dataset)}")
    
    results = []
    
    with torch.no_grad():
        for imgs, coins, times in tqdm(dataloader, desc="Extracting"):
            imgs = imgs.to(device)
            outputs = model(imgs).squeeze()
            
            # Pastikan outputs punya dimensi yang benar walau batch size 1
            if outputs.dim() == 0:
                outputs = outputs.unsqueeze(0)
                
            probs = torch.sigmoid(outputs).cpu().numpy()
            
            for i in range(len(coins)):
                results.append({
                    'coin': coins[i],
                    'open_time': times[i],
                    'dl_vision_score': float(probs[i])
                })
                
    df = pd.DataFrame(results)
    df['open_time'] = pd.to_datetime(df['open_time'], utc=True)
    
    out_dir = Path("data/ml/features")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "dl_scores.csv"
    
    df.to_csv(out_path, index=False)
    print(f"\n✅ Ekstraksi selesai! Disimpan ke {out_path}")
    print(df.head())

if __name__ == "__main__":
    extract_features()
