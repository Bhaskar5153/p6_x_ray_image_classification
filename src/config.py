from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# print(ROOT)

DATA = ROOT / "data" / "xray_dataset_covid19"
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "x_ray_image_classifiction_model.keras"

HISTORY_PATH = ARTIFACTS / "history.json"

IMAGE_SIZE = (128, 128)

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
BATCH_SIZE = 16
VALIDATION_SIZE = 0.2
EPOCHS = 50

SEED = 42
PATIENCE = 5
THRESHOLD = 0.5

CHANNEL = 1
LEARNING_RATE = 0.001

