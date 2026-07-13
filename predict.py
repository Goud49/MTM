"""
predict.py — EmojiSense AI
Single-text and batch inference utilities.
"""

import time
import numpy as np
import pandas as pd

from preprocessing import clean_text, load_tokenizer, load_label_encoder, texts_to_padded_sequences
from model import load_saved_model

MAX_LEN = 50
MODEL_PATH = "models/emoji_model.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"
LE_PATH = "models/label_encoder.pkl"


# ─────────────────────────────────────────────────────────────
# Artifact loader
# ─────────────────────────────────────────────────────────────

def load_all_artifacts():
    """
    Load model, tokenizer, and label encoder from disk.
    Returns (model, tokenizer, label_encoder).
    """
    model = load_saved_model(MODEL_PATH)
    tokenizer = load_tokenizer(TOKENIZER_PATH)
    le = load_label_encoder(LE_PATH)
    return model, tokenizer, le


# ─────────────────────────────────────────────────────────────
# Single prediction
# ─────────────────────────────────────────────────────────────

def predict_emoji(
    text: str,
    model,
    tokenizer,
    le,
    mapping_df: pd.DataFrame,
    top_k: int = 5,
) -> tuple:
    """
    Predict top-K emojis for a single text string.

    Args:
        text:        Raw user input.
        model:       Loaded Keras model.
        tokenizer:   Fitted Keras Tokenizer.
        le:          Fitted sklearn LabelEncoder.
        mapping_df:  DataFrame with columns ['emoticons', 'number'].
        top_k:       How many top predictions to return.

    Returns:
        (predictions, elapsed_ms)
        predictions: list of dicts with keys:
            rank, label, emoji, confidence (%), probability (0-1)
        elapsed_ms: float — inference time in milliseconds.
    """
    start = time.perf_counter()

    cleaned = clean_text(text)
    if not cleaned.strip():
        return [], 0.0

    seq = texts_to_padded_sequences(tokenizer, [cleaned], max_len=MAX_LEN)
    probs = model.predict(seq, verbose=0)[0]          # shape: (num_classes,)

    top_indices = np.argsort(probs)[::-1][:top_k]

    predictions = []
    for rank, idx in enumerate(top_indices, start=1):
        label = int(le.inverse_transform([idx])[0])

        row = mapping_df[mapping_df["number"] == label]
        emoji_char = row["emoticons"].values[0] if not row.empty else "❓"

        predictions.append(
            {
                "rank": rank,
                "label": label,
                "emoji": emoji_char,
                "confidence": float(probs[idx]) * 100,
                "probability": float(probs[idx]),
            }
        )

    elapsed_ms = (time.perf_counter() - start) * 1_000
    return predictions, elapsed_ms


# ─────────────────────────────────────────────────────────────
# Batch prediction
# ─────────────────────────────────────────────────────────────

def predict_batch(
    texts: list,
    model,
    tokenizer,
    le,
    mapping_df: pd.DataFrame,
) -> list:
    """
    Top-1 prediction for each text in a list.
    Returns list of dicts with keys: text, emoji, label, confidence.
    """
    results = []
    for text in texts:
        preds, _ = predict_emoji(text, model, tokenizer, le, mapping_df, top_k=1)
        if preds:
            results.append(
                {
                    "text": text,
                    "emoji": preds[0]["emoji"],
                    "label": preds[0]["label"],
                    "confidence": preds[0]["confidence"],
                }
            )
        else:
            results.append({"text": text, "emoji": "❓", "label": -1, "confidence": 0.0})
    return results
