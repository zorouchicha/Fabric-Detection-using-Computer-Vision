from pathlib import Path

# Main project folder
ROOT_DIR = Path(__file__).resolve().parent.parent

# Dataset folders
RAW_DIR = ROOT_DIR / "data" / "raw" / "mendeley_fabric_dataset"
DATASET_DIR = ROOT_DIR / "data" / "fabric_360"
SPLITS_DIR = DATASET_DIR / "splits"
SAMPLE_IMAGES_DIR = ROOT_DIR / "sample_images"

# Output folders
OUTPUT_DIR = ROOT_DIR / "outputs"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
RUNTIME_DIR = OUTPUT_DIR / "runtime"
EXPERIMENT_DIR = OUTPUT_DIR / "experiments"

# Model folders
MODEL_DIR = ROOT_DIR / "models"
YOLO_MODEL_DIR = MODEL_DIR / "yolo"
RTDETR_MODEL_DIR = MODEL_DIR / "rtdetr"

# Dataset settings (6 actual fabric defect classes; excludes unused Roboflow supercategory 'Whole-45qW')
CLASS_NAMES = [
    "Broken_button",
    "Button_hike",
    "Color_defect",
    "Foreign_yarn",
    "Hole",
    "Sewing_error",
]

NUM_CLASSES = len(CLASS_NAMES)
TARGET_IMAGES = 300
IMAGE_SIZE = 416
SEED = 42
PHASH_MAX_DISTANCE = 6

# Training settings
YOLO_WEIGHTS = "yolo11n.pt"
RTDETR_WEIGHTS = "rtdetr-l.pt"

YOLO_EPOCHS = 25
RTDETR_EPOCHS = 5

YOLO_BATCH = 8
RTDETR_BATCH = 4

YOLO_LR0 = 0.001
RTDETR_LR0 = 0.0001
PATIENCE = 10

WORKERS = 2
DEVICE = 0

# Evaluation and inference
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50

# Create output directories
FOLDERS = [
    DATASET_DIR,
    SPLITS_DIR,
    SAMPLE_IMAGES_DIR,
    EVALUATION_DIR,
    PREDICTION_DIR,
    RUNTIME_DIR,
    EXPERIMENT_DIR,
    YOLO_MODEL_DIR,
    RTDETR_MODEL_DIR,
]

for folder in FOLDERS:
    folder.mkdir(parents=True, exist_ok=True)
