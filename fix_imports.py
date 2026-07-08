import os
import re
from pathlib import Path

def replace_in_file(filepath, replacements):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
    new_content = content
    for old, new in replacements:
        new_content = re.sub(old, new, new_content)
        
    if new_content != content:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"Updated {filepath}")

# Path mapping for data/models/reports
path_replacements = [
    (r'data/features/dl_scores\.csv', r'data/dl/vision/dl_scores.csv'),
    (r'data/features/lstm_scores\.csv', r'data/dl/sequence/lstm_scores.csv'),
    (r'data/features', r'data/ml/features'),
    (r'data\\features', r'data\\ml\\features'),
    (r'models/([^/]+)_entry_model', r'models/ml/\1_entry_model'),
    (r'models\\([^\\]+)_entry_model', r'models\\ml\\\1_entry_model'),
    (r'models/([^/]+)_exit_model', r'models/ml/\1_exit_model'),
    (r'models\\([^\\]+)_exit_model', r'models\\ml\\\1_exit_model'),
    (r'models/([^/]+)_lstm_model\.pth', r'models/dl/sequence/\1_lstm_model.pth'),
    (r'models\\([^\\]+)_lstm_model\.pth', r'models\\dl\\sequence\\\1_lstm_model.pth'),
    (r'models/best_mtf_vision_model\.pth', r'models/dl/vision/best_mtf_vision_model.pth'),
    (r'models\\best_mtf_vision_model\.pth', r'models\\dl\\vision\\best_mtf_vision_model.pth'),
    (r'reports/training', r'reports/ml/training'),
    (r'reports\\training', r'reports\\ml\\training'),
    (r'reports/training_exit', r'reports/ml/training_exit'),
    (r'reports\\training_exit', r'reports\\ml\\training_exit'),
]

# Import mapping
import_replacements = [
    # Core
    (r'from get_data import', r'from src.core.get_data import'),
    (r'from labeling import', r'from src.core.labeling import'),
    (r'from indicators import', r'from src.core.indicators import'),
    (r'from features import', r'from src.core.features import'),
    
    # ML
    (r'from train_entry import', r'from src.ml.train_entry import'),
    (r'from train_exit import', r'from src.ml.train_exit import'),
    
    # DL Vision
    (r'from dl_vision_data_gen import', r'from src.dl.vision.data_gen import'),
    (r'from dl_vision_backtest import', r'from src.dl.vision.backtest import'),
    
    # DL Sequence
    (r'from lstm_data import', r'from src.dl.sequence.data import'),
    (r'from dl_data import', r'from src.dl.sequence.data import'),
    (r'from lstm_model import', r'from src.dl.sequence.model import'),
    (r'from dl_model import', r'from src.dl.sequence.model import'),
    (r'from lstm_train import', r'from src.dl.sequence.train import'),
    (r'from dl_train import', r'from src.dl.sequence.train import'),
    (r'from dl_backtest import', r'from src.dl.sequence.backtest import'),
]

for py_file in Path("src").rglob("*.py"):
    replace_in_file(py_file, path_replacements + import_replacements)
    
print("Refactoring complete.")
