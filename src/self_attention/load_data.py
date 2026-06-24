import pandas as pd
from pathlib import Path
import torch

from self_attention.config import DATA_DIR, NUM_CLASSES
from self_attention.data_handling.preprocessing import preprocess_data
from self_attention.data_handling.build_dataloader import prepare_data
from self_attention.data_handling.data_split import split_data
from self_attention.models.self_attention_model import SelfAttentionModel


def make_dataloaders():
    """Loads the Dataset, splits it into train/val/test sets, and prepares DataLoader objects for each."""
    df = pd.read_csv(DATA_DIR / "IMDB_dataset.csv")

    preprocessed_df, _unused_report = preprocess_data(df)

    train_df, val_df, test_df = split_data(df=preprocessed_df, stratify_col="sentiment")

    train_dataloader, vocabulary, max_doc_length = prepare_data(
        df=train_df, name="train"
    )
    val_dataloader, _unused_vocab, _unused_max_doc_length = prepare_data(
        df=val_df, vocab=vocabulary, doc_length=max_doc_length, name="validation"
    )
    test_dataloader, _unused_vocab, _unused_max_doc_length = prepare_data(
        df=test_df, vocab=vocabulary, doc_length=max_doc_length, name="test"
    )

    return train_dataloader, val_dataloader, test_dataloader, vocabulary, max_doc_length


def load_model_metadata(path: Path, name: str = "model"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_state = torch.load(path, map_location=device)
    vocab = model_state["vocab"]
    max_doc_length = model_state["max_doc_length"]

    if name == "self_attention":
        model = SelfAttentionModel(
            vocab_size=len(vocab),
        )
        model.load_state_dict(model_state["model_state_dict"])
        model.to(device)
    else:
        raise ValueError(f"Unknown model name '{name}' provided for loading.")

    return model, vocab, max_doc_length
