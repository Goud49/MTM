"""
utils.py — EmojiSense AI
File-existence checks, data loaders, stats readers, and formatting helpers.
"""

import os
import json
import time
import pandas as pd

# ── Artifact paths ────────────────────────────────────────────
MODEL_PATH = "models/emoji_model.keras"
TOKENIZER_PATH = "models/tokenizer.pkl"
LE_PATH = "models/label_encoder.pkl"
PROGRESS_FILE = "models/training_progress.json"
STATS_FILE = "models/dataset_stats.json"


# ── Existence checks ──────────────────────────────────────────

def model_exists() -> bool:
    """True only when all three artifact files are present on disk."""
    return all(
        os.path.exists(p) for p in [MODEL_PATH, TOKENIZER_PATH, LE_PATH]
    )


# ── CSV loaders ───────────────────────────────────────────────

def load_mapping(path: str = "dataset/Mapping.csv") -> pd.DataFrame:
    """
    Load Mapping.csv.
    Expected columns after load: emoticons, number.
    """
    df = pd.read_csv(path, index_col=0)
    if "number" in df.columns:
        df["number"] = pd.to_numeric(df["number"], errors="coerce").astype("Int64")
    return df.reset_index(drop=True)


def load_train_data(path: str = "dataset/Train.csv") -> pd.DataFrame:
    """
    Load Train.csv.
    File has header: ,TEXT,Label
    Returns DataFrame with columns [TEXT, Label].
    """
    df = pd.read_csv(path, index_col=0)
    # Normalise column names to uppercase
    df.columns = [c.strip() for c in df.columns]
    if "TEXT" not in df.columns:
        # Fallback: assume second col is text, third is label
        df.columns = ["TEXT", "Label"]
    df = df[["TEXT", "Label"]].copy()
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce")
    df = df.dropna(subset=["TEXT", "Label"])
    df["Label"] = df["Label"].astype(int)
    df["TEXT"] = df["TEXT"].astype(str)
    return df.reset_index(drop=True)


def load_test_data(path: str = "dataset/Test.csv") -> pd.DataFrame:
    """
    Load Test.csv.
    File has header: ,id,TEXT  (no Label column).
    Returns DataFrame with columns [id, TEXT].
    """
    df = pd.read_csv(path, index_col=0)
    df.columns = [c.strip() for c in df.columns]
    if "TEXT" not in df.columns:
        cols = list(df.columns)
        df.columns = ["id", "TEXT"] if len(cols) == 2 else cols
    df["TEXT"] = df["TEXT"].astype(str)
    return df.reset_index(drop=True)


# ── Progress / stats readers ──────────────────────────────────

def get_training_progress() -> dict:
    """Read training_progress.json; return default idle dict on error."""
    if not os.path.exists(PROGRESS_FILE):
        return {"status": "idle", "epoch": 0, "total_epochs": 30}
    try:
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception:
        return {"status": "idle", "epoch": 0, "total_epochs": 30}


def get_dataset_stats() -> dict:
    """Read dataset_stats.json; return empty dict on error."""
    if not os.path.exists(STATS_FILE):
        return {}
    try:
        with open(STATS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


# ── Model helpers ─────────────────────────────────────────────

def get_model_size() -> str:
    """Return human-readable file size of the saved .keras model."""
    if not os.path.exists(MODEL_PATH):
        return "N/A"
    size = os.path.getsize(MODEL_PATH)
    if size >= 1_048_576:
        return f"{size / 1_048_576:.1f} MB"
    if size >= 1_024:
        return f"{size / 1_024:.1f} KB"
    return f"{size} B"


def get_model_modified_time() -> str:
    """Return human-readable last-modified time of saved model."""
    if not os.path.exists(MODEL_PATH):
        return "N/A"
    ts = os.path.getmtime(MODEL_PATH)
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


# ── Formatting helpers ────────────────────────────────────────

def format_number(n) -> str:
    """Format large ints with K/M suffixes."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return "—"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)
