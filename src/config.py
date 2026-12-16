import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("CRACK_DATA", ROOT / "data"))
EXTERNAL_DIR = Path(os.environ.get("CRACK_EXT", ROOT / "data_external"))
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "crack_resnet18.pkl"

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 64
VALID_PCT = 0.2
EPOCHS = 3
NUM_WORKERS = 0 if os.name == "nt" else 4

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)