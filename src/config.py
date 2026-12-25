"""Shared settings for the ASL alphabet project (single place to change paths / seeds)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

KAGGLE_DIR = ROOT / "Dataset" / "asl_dataset"      # Kaggle ayuraj/asl-dataset (a-z folders)
WEBCAM_DIR = ROOT / "my_data"                      # our own webcam images (a-z folders)
YOLO_WEIGHTS = ROOT / "runs" / "alphabets" / "weights" / "best.pt"   # first (informal) YOLO model

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
for _d in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(exist_ok=True)

# 24 static letters. J and Z need motion, so they are out of scope (see Assignment 3).
LETTERS = list("abcdefghiklmnopqrstuvwxy")

SEED = 42
IMG_EXT = (".jpg", ".jpeg", ".png")

# Split settings
TEST_HAND = "hand5"        # Kaggle hand kept aside as the static test set (a "new person")
SESSION_GAP_MS = 3000      # a gap bigger than this between webcam images = a new capture session

# MediaPipe extraction
PAD_FRACS = (0.30, 0.60, 1.00)   # black borders tried in turn: big close-up hands need more empty space around them
