from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.parent
LOGS_DIR = ROOT_DIR / "logs"
DATA_DIR = ROOT_DIR / "data"
MODEL_SAVE_DIR = ROOT_DIR / "model_weights"

SELF_ATTENTION_MODEL_SAVE_PATH = MODEL_SAVE_DIR / "self_attention_model.pth"
BEST_SELF_ATTENTION_MODEL_SAVE_PATH = MODEL_SAVE_DIR / "best_self_attention_model.pth"

# Data Parameters
MAX_VOCAB_SIZE = 10000
BATCH_SIZE = 8
NUM_CLASSES = 2
MAX_SEQ_LEN = 300

# Train parameters
NUM_EPOCHS = 20
BATCH_SIZE = 64

CLASS_MAP = {
    "positive": 1,
    "negative": 0,
}
