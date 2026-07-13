"""
preprocessing.py — EmojiSense AI
Text cleaning, tokenization, padding, and label encoding utilities.
"""

import re
import string
import pickle
import numpy as np
import pandas as pd
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder

# Lazy-load NLTK stopwords
_STOP_WORDS = None


def _get_stopwords():
    global _STOP_WORDS
    if _STOP_WORDS is None:
        try:
            import nltk
            try:
                nltk.data.find("corpora/stopwords")
            except LookupError:
                nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            _STOP_WORDS = set(stopwords.words("english"))
        except Exception:
            _STOP_WORDS = set()
    return _STOP_WORDS


# ─────────────────────────────────────────────────────────────
# Text Cleaning
# ─────────────────────────────────────────────────────────────

def clean_text(text: str, remove_stopwords: bool = False) -> str:
    """
    Clean a raw tweet/text:
      - cast to str
      - lowercase
      - remove URLs
      - remove @mentions and #hashtags
      - remove punctuation
      - collapse whitespace
      - optionally remove NLTK stopwords
    """
    if not isinstance(text, str):
        text = str(text)

    # Lowercase
    text = text.lower()

    # Remove URLs (http/https/www)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove @mentions and #hashtags
    text = re.sub(r"@\w+|#\w+", "", text)

    # Remove ellipsis placeholder used in tweet truncation
    text = re.sub(r"…", " ", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Optionally remove stopwords
    if remove_stopwords:
        sw = _get_stopwords()
        text = " ".join(w for w in text.split() if w not in sw)

    return text


def preprocess_dataframe(
    df: pd.DataFrame,
    text_col: str = "TEXT",
    label_col: str = "Label",
    remove_stopwords: bool = False,
) -> pd.DataFrame:
    """
    Apply clean_text to a dataframe and drop empty/null rows.
    Returns a copy with cleaned text and valid labels.
    """
    df = df.copy()
    df[text_col] = df[text_col].astype(str).apply(
        lambda x: clean_text(x, remove_stopwords)
    )
    df = df.dropna(subset=[text_col, label_col])
    df = df[df[text_col].str.strip() != ""]
    df[label_col] = pd.to_numeric(df[label_col], errors="coerce")
    df = df.dropna(subset=[label_col])
    df[label_col] = df[label_col].astype(int)
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────
# Tokenizer
# ─────────────────────────────────────────────────────────────

def build_tokenizer(texts: list, num_words: int = 10_000) -> Tokenizer:
    """Fit a Keras Tokenizer on a list of cleaned texts."""
    tok = Tokenizer(num_words=num_words, oov_token="<OOV>", lower=True)
    tok.fit_on_texts(texts)
    return tok


def texts_to_padded_sequences(
    tokenizer: Tokenizer, texts: list, max_len: int = 50
) -> np.ndarray:
    """Convert list of texts → padded int sequences (shape: [N, max_len])."""
    seqs = tokenizer.texts_to_sequences(texts)
    return pad_sequences(seqs, maxlen=max_len, padding="post", truncating="post")


# ─────────────────────────────────────────────────────────────
# Label Encoding
# ─────────────────────────────────────────────────────────────

def encode_labels(labels, le: LabelEncoder = None):
    """
    Encode integer/string labels with sklearn LabelEncoder.
    Returns (encoded_array, fitted_le).
    If le is provided, transforms using existing encoder (inference).
    """
    if le is None:
        le = LabelEncoder()
        encoded = le.fit_transform(labels)
    else:
        encoded = le.transform(labels)
    return np.array(encoded, dtype=np.int32), le


# ─────────────────────────────────────────────────────────────
# Persistence helpers
# ─────────────────────────────────────────────────────────────

def save_tokenizer(tokenizer: Tokenizer, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_tokenizer(path: str) -> Tokenizer:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_label_encoder(le: LabelEncoder, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(le, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_label_encoder(path: str) -> LabelEncoder:
    with open(path, "rb") as f:
        return pickle.load(f)
