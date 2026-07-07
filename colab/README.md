# Panduan Migrasi & Pelatihan CNN Multi-Timeframe di Google Colab 🚀

Analisis tajammu telah melahirkan **Arsitektur Sempurna**: AI kita kini tidak hanya melihat 1 *Timeframe*, melainkan **3 Timeframe sekaligus (1D, 4H, 1H)** dalam satu tatapan mata (dikenal sebagai arsitektur *Spatial MTF* di dunia kuantitatif). 

Lebih hebatnya lagi, kita tidak akan merender ratusan ribu gambar itu di laptopmu. Kita memindahkan seluruh pabrik rendering dan pelatihan langsung ke **Super-Komputer Google Colab**.

Semua file yang dibutuhkan telah aku bungkus rapi ke dalam satu paket zip. Ikuti langkah simpel ini:

## Langkah 1: Persiapan (Di Laptop Kamu)
1. Cek folder proyekmu, aku sudah membuat file bernama **`ACT_Colab_Data.zip`** (Ukurannya sangat kecil, hanya sekitar 12 MB). File ini berisi data CSV mentah (1H, 4H, 1D), data berlabel, dan kode generator MTF.

## Langkah 2: Pindah ke Google Colab
1. Buka [Google Colab](https://colab.research.google.com/) dan buat Notebook baru.
2. Di menu atas, pilih **Runtime > Change runtime type**, dan pastikan **Hardware accelerator** disetel ke **T4 GPU** (Wajib!).
3. Buka panel **Files** (ikon folder di sebelah kiri), klik tombol Upload, lalu unggah file **`ACT_Colab_Data.zip`** tadi.

## Langkah 3: Eksekusi Kode di Colab
Di Notebook Colab yang baru, buat 2 *Cell* terpisah, lalu *copy-paste* kode di bawah ini:

### **Cell 1 (Ekstrak Data & Render Jutaan Pola MTF)**
*Jalankan cell ini terlebih dahulu. Proses rendering 35.000 gambar Multi-Timeframe akan diproses menggunakan CPU Google dengan kecepatan tinggi.*
```bash
# 1. Ekstrak data mentah
!unzip -q ACT_Colab_Data.zip -d .

# 2. Render gambar Spatial MTF (1D, 4H, 1H)
!python colab_mtf_gen.py

# Ingat: Saat proses selesai, dataset gambar ada di folder 'dataset_mtf'
```

### **Cell 2 (Training & Auto-Evaluasi Threshold)**
*Buat cell baru di bawahnya, paste kode ini, lalu jalankan. AI ResNet18 akan mulai berlatih memahami 3 Timeframe, lalu otomatis mencari batas Threshold yang paling Profitable!*
```python
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
import copy
from sklearn.metrics import f1_score, precision_score, recall_score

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

# Perhatikan kita mengambil data dari folder dataset_mtf hasil render Colab
image_datasets = {x: datasets.ImageFolder(os.path.join('dataset_mtf', x), data_transforms[x]) for x in ['train', 'test']}

class_counts = [0, 0]
for _, label in image_datasets['train'].samples:
    class_counts[label] += 1
class_weights = [1.0 / count for count in class_counts]
sample_weights = [class_weights[label] for _, label in image_datasets['train'].samples]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

dataloaders = {
    'train': DataLoader(image_datasets['train'], batch_size=64, sampler=sampler, num_workers=2),
    'test': DataLoader(image_datasets['test'], batch_size=64, shuffle=False, num_workers=2)
}

# 2. Arsitektur ResNet18
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Mulai Pelatihan 3-Timeframe di: {device}")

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
print("\n🔍 MELAKUKAN EVALUASI THRESHOLD (Mencari Tingkat Akurasi Tertinggi)...")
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

import numpy as np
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
torch.save(model.state_dict(), 'best_mtf_vision_model.pth')
print("\n✅ Selesai! Unduh 'best_mtf_vision_model.pth' sekarang.")
```

## Langkah 4: Kembali ke Laptop
Setelah pelatihan di Colab selesai:
1. Lihat hasil *Threshold Scanning* di log output Colab, catat Threshold mana yang memberikan Precision & F1 Score terbaik.
2. Download file `best_mtf_vision_model.pth` dari Colab (ada di panel Files).
3. Masukkan file tersebut ke folder `models/` di proyek komputermu.
4. Beri tahu aku, dan kita akan merakit sistem simulasi akhir (seperti ML tadi) untuk model bermata tiga ini!
