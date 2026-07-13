"""
model.py — EmojiSense AI
Defines and builds the Bidirectional LSTM model architecture.
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.models import load_model as _keras_load
from tensorflow.keras.layers import (
    Embedding,
    Bidirectional,
    LSTM,
    Dense,
    Dropout,
    SpatialDropout1D,
    BatchNormalization,
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2


def build_lstm_model(
    vocab_size: int,
    embedding_dim: int = 128,
    max_len: int = 50,
    num_classes: int = 20,
    lstm_units: int = 128,
    dropout_rate: float = 0.3,
    learning_rate: float = 1e-3,
) -> Sequential:
    """
    Architecture:
        Embedding → SpatialDropout1D →
        BiLSTM(lstm_units)   → Dropout →
        BiLSTM(lstm_units/2) → Dropout →
        Dense(128, relu) → BatchNorm → Dropout →
        Dense(64,  relu) → Dropout →
        Dense(num_classes, softmax)

    Compiled with Adam + sparse_categorical_crossentropy.
    """
    model = Sequential(
        [
            # ── Embedding ──────────────────────────────────
            Embedding(
                input_dim=vocab_size,
                output_dim=embedding_dim,
                input_length=max_len,
            ),
            SpatialDropout1D(0.2),
            # ── Recurrent layers ──────────────────────────
            Bidirectional(LSTM(lstm_units, return_sequences=True)),
            Dropout(dropout_rate),
            Bidirectional(LSTM(lstm_units // 2, return_sequences=False)),
            Dropout(dropout_rate),
            # ── Feed-forward head ─────────────────────────
            Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
            BatchNormalization(),
            Dropout(dropout_rate),
            Dense(64, activation="relu"),
            Dropout(dropout_rate * 0.7),
            # ── Output ────────────────────────────────────
            Dense(num_classes, activation="softmax"),
        ],
        name="EmojiSense_BiLSTM",
    )

    model.compile(
        optimizer=Adam(learning_rate=learning_rate, clipnorm=1.0),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def load_saved_model(path: str) -> Sequential:
    """Load a previously saved .keras model from disk."""
    return _keras_load(path)


def get_model_summary(model: Sequential) -> str:
    """Return model.summary() as a string."""
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines)
