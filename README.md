# EmojiSense AI 🤖

> A production-ready **Streamlit** web application for **emoji prediction** using a **Bidirectional LSTM** neural network trained on 140K+ real-world social media tweets.

---

## ✨ Features

| Page | Description |
|------|-------------|
| 🏠 Home | Hero section, model architecture overview, stat cards |
| 🤖 Predict Emoji | Text input → top-K emoji predictions with probability bar chart |
| 📊 Dashboard | Interactive KPI cards, class distribution charts, histograms |
| 📂 Dataset Explorer | Search/filter tweets, word cloud, emoji gallery, test data |
| 📈 Model Performance | Accuracy & loss curves, training history table, download |
| 🧠 Train Model | Configure hyperparameters, live epoch progress, auto-refresh charts |
| ⚙ Settings | Persistent model & training defaults, system info |
| ℹ About | Architecture overview, how-it-works pipeline |

---

## 🚀 Quick Start

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### 2 — Ensure dataset files exist

```
dataset/
├── Train.csv      # columns: index, TEXT, Label
├── Test.csv       # columns: index, id, TEXT
└── Mapping.csv    # columns: emoticons, number
```

### 3 — Run the app

```bash
streamlit run app.py
```

The app **automatically** checks whether `models/emoji_model.keras` exists:
- ✅ **Found** → loads it instantly and shows **"Model Ready"**
- ❌ **Missing** → go to **🧠 Train Model** → click **Start Training**

---

## 🧠 Model Architecture

```
Input (text)
    ↓
Tokenizer  (vocab = 10,001, max_len = 50)
    ↓
Embedding  (128-dim)
    ↓
SpatialDropout1D (0.2)
    ↓
Bidirectional LSTM (128 units)
    ↓
Dropout (0.3)
    ↓
Bidirectional LSTM (64 units)
    ↓
Dropout (0.3)
    ↓
Dense (128, ReLU) + L2 regularisation
    ↓
Batch Normalisation
    ↓
Dropout (0.3)
    ↓
Dense (64, ReLU)
    ↓
Dropout (0.2)
    ↓
Dense (20, Softmax)   ← output probabilities for 20 emojis
```

**Optimizer**: Adam (lr = 1e-3, clipnorm = 1.0)  
**Loss**: Sparse Categorical Cross-Entropy  
**Callbacks**: EarlyStopping (patience=5), ModelCheckpoint, ReduceLROnPlateau

---

## 📁 Project Structure

```
EmojiSenseAI/
├── app.py              ← Streamlit entry point  (8 pages)
├── preprocessing.py    ← Text cleaning, tokenisation, padding
├── model.py            ← BiLSTM architecture definition
├── train.py            ← Training pipeline + background thread
├── predict.py          ← Inference utilities
├── utils.py            ← File helpers, stats, formatters
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── Train.csv       ← 140K labelled tweets
│   ├── Test.csv        ← 52K unlabelled tweets
│   └── Mapping.csv     ← label → emoji mapping
│
├── models/             ← auto-created on first train
│   ├── emoji_model.keras
│   ├── tokenizer.pkl
│   ├── label_encoder.pkl
│   ├── training_progress.json
│   └── dataset_stats.json
│
└── assets/
    └── styles.css      ← Supplementary CSS animations
```

---

## 🔧 Preprocessing Pipeline

1. Cast to string, **lowercase**
2. Remove **URLs** (`http://`, `https://`, `www.`)
3. Remove **@mentions** and **#hashtags**
4. Remove tweet **ellipsis** (`…`)
5. Strip **punctuation**
6. Collapse **whitespace**
7. **Tokenise** → Keras `Tokenizer(num_words=10_000)`
8. **Pad sequences** to length 50 (`post` padding + truncation)
9. **Encode labels** with `sklearn.LabelEncoder`
10. **Stratified train/val split** (80/20)

---

## 📊 Emoji Classes (20)

| Label | Emoji | Label | Emoji | Label | Emoji | Label | Emoji |
|-------|-------|-------|-------|-------|-------|-------|-------|
| 0 | 😜 | 5 | 🎄 | 10 | 😁 | 15 | 💕 |
| 1 | 📸 | 6 | 📷 | 11 | 🇺🇸 | 16 | 😎 |
| 2 | 😍 | 7 | 🔥 | 12 | ☀ | 17 | 😊 |
| 3 | 😂 | 8 | 😘 | 13 | ✨ | 18 | 💜 |
| 4 | 😉 | 9 | ❤ | 14 | 💙 | 19 | 💯 |

---

## ⚙️ Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `VOCAB_SIZE` | 10,000 | Tokenizer vocabulary |
| `MAX_LEN` | 50 | Padded sequence length |
| `EMBEDDING_DIM` | 128 | Word embedding dimensions |
| `LSTM_UNITS` | 128 | Units in first BiLSTM layer |
| `DROPOUT_RATE` | 0.3 | Dropout probability |
| `BATCH_SIZE` | 64 | Training batch size |
| `EPOCHS` | 30 | Max training epochs |

All values are adjustable from the **🧠 Train Model** page.

---

## 📦 Requirements

```
streamlit>=1.35.0
tensorflow>=2.13.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
plotly>=5.15.0
matplotlib>=3.7.0
wordcloud>=1.9.0
Pillow>=10.0.0
nltk>=3.8.0
```

---

## 🎨 UI Design

- **Dark mode** — deep navy (`#06060f`) base
- **Glassmorphism** cards with backdrop blur
- **Gradient text** — indigo → violet → pink
- **Apple-style** rounded cards with top-border accent on hover
- **Plotly** dark-theme interactive charts
- **Framer-like** CSS animations (fade-in, emoji pop, float)
- **Inter** typeface (Google Fonts)

---

## 🔁 Training Flow

```
User clicks "Start Training"
        ↓
Background thread spawned (daemon=True)
        ↓
train_model() runs:
  Load Train.csv → preprocess → tokenise → encode labels
  Build BiLSTM → fit with callbacks
  ProgressCallback writes models/training_progress.json every epoch
        ↓
Streamlit polls training_progress.json every 3 seconds (st.rerun)
        ↓
Live accuracy + loss charts update automatically
        ↓
Training done → model saved as models/emoji_model.keras
        ↓
App detects model exists → loads it → "Model Ready" status
```

---

*EmojiSense AI — Production-ready emoji prediction powered by deep learning.*
