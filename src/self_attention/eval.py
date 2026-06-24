import torch
from pathlib import Path
from torch.utils.data import DataLoader

from self_attention.load_data import load_model_metadata
from self_attention.config import (
    LOGS_DIR,
    BEST_SELF_ATTENTION_MODEL_SAVE_PATH,
)
from self_attention.utils.logger import setup_logger
from self_attention.load_data import make_dataloaders

logger = setup_logger(LOGS_DIR / Path(__file__).stem, mode="a")


def evaluate_model(model_path: Path, loader: DataLoader, device: torch.device):
    """Evaluates the model on the provided DataLoader and returns accuracy."""
    model, _unused_vocab, _unused_max_doc_length = load_model_metadata(
        model_path, "self_attention"
    )
    model.eval()

    total_correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            pred_class = torch.argmax(model(inputs), dim=1)

            total_correct_predictions += (pred_class == labels).sum().item()
            total_samples += labels.size(0)

    accuracy = total_correct_predictions / total_samples
    logger.info(f"Evaluation Accuracy: {accuracy:.2f}")

    return accuracy


if __name__ == "__main__":
    _, _, test_loader, _unused_vocab, _unused_max_doc_length = make_dataloaders()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accuracy = evaluate_model(
        Path(BEST_SELF_ATTENTION_MODEL_SAVE_PATH), test_loader, device
    )
