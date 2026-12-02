"""Paths and shared constants. Importing this first keeps all caches on D:."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FER_DIR = DATA_DIR / "fer2013"
RUNS_DIR = ROOT / "runs"          # checkpoints + per-model predictions
REPORTS_DIR = ROOT / "reports"    # tables and figures
CACHE_DIR = ROOT / ".cache"       # pretrained weights (timm / HF hub / torch hub)

# Keep downloaded weights inside the project (on D:), never in C:\Users\...\.cache
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(CACHE_DIR / "torch"))

# FER-2013 label order (as stored in the dataset)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(EMOTIONS)

FER_SIZE = 48      # native FER-2013 resolution
INPUT_SIZE = 112   # what the networks see (FER faces are upscaled 48 -> 112)

# ImageNet normalisation (all backbones are ImageNet-pretrained)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

for d in (RUNS_DIR, REPORTS_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
