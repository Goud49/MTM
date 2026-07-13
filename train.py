"""
train.py — EmojiSense AI
Full training pipeline with background-thread support and live JSON progress.
"""

import os
import json
import time
import threading
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.callbacks import (
    Callback,
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
)

from preprocessing import (
    preprocess_dataframe,
    build_tokenizer,
    texts_to_padded_sequences,
    encode_labels,
    save_tokenizer,
    save_label_encoder,
)
from model import build_lstm_model

# ─────────────────────────────────────────────────────────────
# Global configuration (mutable so the Streamlit UI can tweak it)
# ─────────────────────────────────────────────────────────────
CONFIG: dict = {
    "MAX_LEN": 50,
    "VOCAB_SIZE": 10_000,
    "EMBEDDING_DIM": 128,
    "LSTM_UNITS": 128,
    "BATCH_SIZE": 64,
    "EPOCHS": 30,
    "DROPOUT_RATE": 0.3,
    "LEARNING_RATE": 1e-3,
    "VALIDATION_SPLIT": 0.2,
    # Paths
    "DATASET_PATH": "dataset/Train.csv",
    "MODEL_PATH": "models/emoji_model.keras",
    "TOKENIZER_PATH": "models/tokenizer.pkl",
    "LE_PATH": "models/label_encoder.pkl",
    "PROGRESS_FILE": "models/training_progress.json",
    "STATS_FILE": "models/dataset_stats.json",
}


# ─────────────────────────────────────────────────────────────
# Custom Keras callback — writes epoch metrics to a JSON file
# so the Streamlit UI can poll it for live progress.
# ─────────────────────────────────────────────────────────────
class ProgressCallback(Callback):
    def __init__(self, progress_file: str, total_epochs: int):
        super().__init__()
        self.progress_file = progress_file
        self.total_epochs = total_epochs
        self.start_time = time.time()
        self.history: dict = {
            "accuracy": [],
            "val_accuracy": [],
            "loss": [],
            "val_loss": [],
        }

    def _write(self, epoch: int, logs: dict, status: str = "training") -> None:
        payload = {
            "status": status,
            "epoch": epoch,
            "total_epochs": self.total_epochs,
            "accuracy": float(logs.get("accuracy", 0.0)),
            "val_accuracy": float(logs.get("val_accuracy", 0.0)),
            "loss": float(logs.get("loss", 0.0)),
            "val_loss": float(logs.get("val_loss", 0.0)),
            "elapsed_seconds": time.time() - self.start_time,
            "history": self.history,
        }
        os.makedirs(os.path.dirname(self.progress_file), exist_ok=True)
        with open(self.progress_file, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    def on_epoch_end(self, epoch: int, logs=None) -> None:
        logs = logs or {}
        self.history["accuracy"].append(float(logs.get("accuracy", 0.0)))
        self.history["val_accuracy"].append(float(logs.get("val_accuracy", 0.0)))
        self.history["loss"].append(float(logs.get("loss", 0.0)))
        self.history["val_loss"].append(float(logs.get("val_loss", 0.0)))
        self._write(epoch + 1, logs, status="training")

    def on_train_end(self, logs=None) -> None:
        logs = logs or {}
        # Re-read file to keep all previous fields, then update status
        try:
            with open(self.progress_file, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            data = {}
        data["status"] = "done"
        with open(self.progress_file, "w", encoding="utf-8") as fh:
            json.dump(data, fh)


# ─────────────────────────────────────────────────────────────
# Dataset statistics helper
# ─────────────────────────────────────────────────────────────
def _save_dataset_stats(df: pd.DataFrame, tokenizer, num_classes: int) -> None:
    """Compute and persist dataset_stats.json for the Dashboard page."""
    word_counts = df["TEXT"].apply(lambda x: len(str(x).split()))
    label_dist = df["Label"].value_counts().to_dict()
    stats = {
        "total_samples": int(len(df)),
        "num_classes": int(num_classes),
        "vocabulary_size": int(min(len(tokenizer.word_index), CONFIG["VOCAB_SIZE"])),
        "avg_word_count": float(round(word_counts.mean(), 2)),
        "max_word_count": int(word_counts.max()),
        "min_word_count": int(word_counts.min()),
        "label_distribution": {str(k): int(v) for k, v in label_dist.items()},
    }
    with open(CONFIG["STATS_FILE"], "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)


# ─────────────────────────────────────────────────────────────
# Core training function
# ─────────────────────────────────────────────────────────────
def train_model() -> tuple:
    """
    Full end-to-end training pipeline.

    Steps:
      1. Initialize progress file (status=loading)
      2. Load & preprocess Train.csv
      3. Build & save Tokenizer
      4. Encode & save LabelEncoder
      5. Save dataset stats
      6. Build LSTM model
      7. Train with ProgressCallback + Keras callbacks
      8. Model is saved by ModelCheckpoint (best val_accuracy)

    Returns:
        (history, model, tokenizer, label_encoder)
    """
    os.makedirs("models", exist_ok=True)

    # ── 1. Initialise progress ────────────────────────────────
    with open(CONFIG["PROGRESS_FILE"], "w", encoding="utf-8") as fh:
        json.dump(
            {"status": "loading", "epoch": 0, "total_epochs": CONFIG["EPOCHS"]},
            fh,
        )

    # ── 2. Load dataset ───────────────────────────────────────
    raw = pd.read_csv(CONFIG["DATASET_PATH"], index_col=0)
    raw.columns = [c.strip() for c in raw.columns]
    # Expect columns TEXT, Label after header normalisation
    if "TEXT" not in raw.columns or "Label" not in raw.columns:
        raw.columns = ["TEXT", "Label"]

    df = preprocess_dataframe(raw, text_col="TEXT", label_col="Label")

    texts = df["TEXT"].tolist()
    labels = df["Label"].tolist()

    # ── 3. Tokenizer ──────────────────────────────────────────
    tokenizer = build_tokenizer(texts, num_words=CONFIG["VOCAB_SIZE"])
    save_tokenizer(tokenizer, CONFIG["TOKENIZER_PATH"])

    # ── 4. Label encoder ─────────────────────────────────────
    labels_enc, le = encode_labels(labels)
    save_label_encoder(le, CONFIG["LE_PATH"])
    num_classes = int(len(le.classes_))

    # ── 5. Dataset stats ──────────────────────────────────────
    _save_dataset_stats(df, tokenizer, num_classes)

    # ── 6. Sequences ──────────────────────────────────────────
    X = texts_to_padded_sequences(tokenizer, texts, max_len=CONFIG["MAX_LEN"])
    y = labels_enc

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=CONFIG["VALIDATION_SPLIT"],
        random_state=42,
        stratify=y,
    )

    # ── 7. Model ──────────────────────────────────────────────
    model = build_lstm_model(
        vocab_size=CONFIG["VOCAB_SIZE"] + 1,
        embedding_dim=CONFIG["EMBEDDING_DIM"],
        max_len=CONFIG["MAX_LEN"],
        num_classes=num_classes,
        lstm_units=CONFIG["LSTM_UNITS"],
        dropout_rate=CONFIG["DROPOUT_RATE"],
        learning_rate=CONFIG["LEARNING_RATE"],
    )

    callbacks = [
        ProgressCallback(CONFIG["PROGRESS_FILE"], CONFIG["EPOCHS"]),
        EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=0,
        ),
        ModelCheckpoint(
            CONFIG["MODEL_PATH"],
            monitor="val_accuracy",
            save_best_only=True,
            verbose=0,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            patience=3,
            factor=0.5,
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    # ── 8. Fit ────────────────────────────────────────────────
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=CONFIG["EPOCHS"],
        batch_size=CONFIG["BATCH_SIZE"],
        callbacks=callbacks,
        verbose=0,
    )

    return history, model, tokenizer, le


# ─────────────────────────────────────────────────────────────
# Background-thread wrapper
# ─────────────────────────────────────────────────────────────
def train_in_background() -> threading.Thread:
    """
    Spawn a daemon thread that runs train_model().
    Progress is streamed to CONFIG['PROGRESS_FILE'] every epoch.
    Returns the Thread object (already started).
    """

    def _run():
        try:
            train_model()
        except Exception as exc:
            # Write error status so the UI can surface it
            try:
                with open(CONFIG["PROGRESS_FILE"], "w", encoding="utf-8") as fh:
                    json.dump({"status": "error", "error": str(exc)}, fh)
            except Exception:
                pass

    t = threading.Thread(target=_run, daemon=True, name="EmojiSense-Trainer")
    t.start()
    return t


# ─────────────────────────────────────────────────────────────
# CLI entry-point
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting EmojiSense AI training…")
    history, model, tok, le = train_model()
    final_acc = max(history.history.get("val_accuracy", [0])) * 100
    print(f"Training complete. Best val accuracy: {final_acc:.2f}%")
