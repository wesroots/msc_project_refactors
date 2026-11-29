from pathlib import Path

import numpy as np

# Global seed
RANDOM_SEED = 42

# Bitmap data classes
CLASSES = [
    "airplane", "apple", "bicycle",
    "car", "cat", "clock",
    "dog", "fish", "house", "tree"
]

# Bitmap data URL
DATA_BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"

# ----- Directories -----
# Parents
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
# Children
BITMAPS_DIR = DATA_DIR / "bitmaps"
BMC_DIR = DATA_DIR /  "ckpts"
TRAIN_RESULTS_DIR = DATA_DIR / "training_results"