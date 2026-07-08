# Deep Learning Vision Architecture

This document outlines the Deep Learning Vision pipeline for the Crypto Algorithmic Trading project. The core concept of this pipeline is to transform tabular financial candlestick data into images and use Convolutional Neural Networks (CNNs) to extract visual patterns and predict market movements.

## Table of Contents
1. [Overview](#overview)
2. [Data Generation: Multi-Timeframe (MTF) Images](#data-generation-multi-timeframe-mtf-images)
3. [Model Architecture & Training](#model-architecture--training)
4. [Feature Extraction (Meta-Features)](#feature-extraction-meta-features)
5. [Backtesting System](#backtesting-system)

---

## Overview

The DL Vision pipeline consists of four main scripts located in `src/dl/vision/`:
- **`data_gen.py`**: Converts raw candlestick CSVs into Multi-Timeframe (MTF) images.
- **`train.py`**: Trains a ResNet18 model to classify the generated images.
- **`feature_extractor.py`**: Extracts the model's confidence scores (`dl_vision_score`) across the dataset to serve as meta-features for downstream machine learning models.
- **`backtest.py`**: Simulates historical trading performance based on the model's visual predictions.

---

## Data Generation: Multi-Timeframe (MTF) Images
**Script**: `data_gen.py`

To allow the CNN to understand market context, we generate 3-channel (RGB) images that stack three different timeframes vertically. This provides the model with a Macro, Setup, and Trigger perspective in a single spatial view.

### Image Structure
Each image is generated using `matplotlib` with a black background (`3.2 x 3.2` inches, 100 DPI) and is divided into three rows:
1. **Top Row (Macro)**: 1-Day (1D) timeframe.
2. **Middle Row (Setup)**: 4-Hour (4H) timeframe.
3. **Bottom Row (Trigger)**: 1-Hour (1H) timeframe.

### Visual Elements
Each timeframe subplot includes the following drawn elements:
- **Candlesticks**: Green bodies/wicks for bullish candles, red for bearish.
- **Bollinger Bands**: 20-period Moving Average with Upper and Lower bands (2 standard deviations), drawn in semi-transparent cyan.
- **Support/Resistance Indicators**: Dashed white horizontal lines marking the maximum high and minimum low within the visible 60-candle window.

```python
def generate_mtf_image(df_1d, df_4h, df_1h, save_path):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(3.2, 3.2), dpi=100)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, hspace=0.05)
    fig.patch.set_facecolor('black')
    
    # Top: 1D (Macro)
    if len(df_1d) > 0: plot_candlestick(ax1, df_1d)
    else: ax1.axis('off'); ax1.set_facecolor('black')
        
    # Mid: 4H (Setup)
    if len(df_4h) > 0: plot_candlestick(ax2, df_4h)
    else: ax2.axis('off'); ax2.set_facecolor('black')
        
    # Bot: 1H (Trigger)
    if len(df_1h) > 0: plot_candlestick(ax3, df_1h)
    else: ax3.axis('off'); ax3.set_facecolor('black')
    
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor='none', pad_inches=0)
    plt.close(fig)
```

The dataset is saved to `data/dataset_mtf/`, split into `train/` and `test/` folders, and organized by labels (`1_buy` and `0_hold`).

---

## Model Architecture & Training
**Script**: `train.py`

We utilize a pre-trained **ResNet18** model from `torchvision`, adapted for binary classification.

### Training Configuration
- **Input Processing**: Images are resized to `224x224` and normalized using standard ImageNet mean/std values (`[0.485, 0.456, 0.406]`, `[0.229, 0.224, 0.225]`).
- **Architecture Mod**: The final fully connected layer is replaced to output a single logit: `model.fc = nn.Linear(num_ftrs, 1)`.
- **Loss & Optimizer**: Binary Cross Entropy with Logits (`BCEWithLogitsLoss`) optimized via `AdamW` (`lr=0.0001`, `weight_decay=1e-4`).
- **Class Imbalance**: Handled dynamically using PyTorch's `WeightedRandomSampler` to ensure the model doesn't bias towards the majority `0_hold` class.
- **Epochs**: Trains for 15 epochs, saving the weights with the lowest test loss to `models/dl/vision/best_mtf_vision_model.pth`.

After training, the script automatically performs a threshold scan (from 0.5 to 0.9) to report Precision, Recall, and F1 Score for different confidence levels.

---

## Feature Extraction (Meta-Features)
**Script**: `feature_extractor.py`

Instead of solely using the CNN for trading, we extract its output probabilities to be used as tabular features (`dl_vision_score`) for downstream ensemble or ML models (e.g., XGBoost/LightGBM).

The script parses the timestamps from the filenames, runs batch inference, applies a Sigmoid activation, and maps each `dl_vision_score` (between 0.0 and 1.0) to its corresponding Coin and `open_time`.

The resulting dataframe is saved to `data/ml/features/dl_scores.csv`.

```python
# Extraction core logic
outputs = model(imgs).squeeze()
probs = torch.sigmoid(outputs).cpu().numpy()

for i in range(len(coins)):
    results.append({
        'coin': coins[i],
        'open_time': times[i],
        'dl_vision_score': float(probs[i])
    })
```

---

## Backtesting System
**Script**: `backtest.py`

This script evaluates the standalone performance of the Vision model on historical out-of-sample data (e.g., `2026-03-01` onwards). 

### In-Memory Generation
To simulate real-time performance without relying on pre-saved files on disk, it uses an in-memory buffer (`io.BytesIO()`) to generate the MTF image tensors directly from rolling window CSV data.

### Trading Logic
- Evaluates the `dl_vision_score` for each 4H step. If the probability exceeds a set `threshold` (e.g., `0.85`), a `BUY` signal is triggered.
- **Simulation**: Fast-forwards into the 1H future data to check for exit conditions.
- **Risk Management**: Enforces a strict 1:2 Risk/Reward Ratio:
  - Stop Loss (SL): 2% below entry price.
  - Take Profit (TP): 4% above entry price.

The script tracks and outputs the Total Trades, Win Rate, Total Return (%), and the final equity balance (starting from $1000).
