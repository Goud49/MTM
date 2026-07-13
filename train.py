# train.py — Fine-tune Helsinki-NLP/opus-mt-en-hi on hin.txt
# Saves fine-tuned model to ./translator_model/
# Dependencies: pip install transformers datasets sentencepiece sacremoses torch accelerate pandas
# Run: python train.py

import os
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_NAME  = "Helsinki-NLP/opus-mt-en-hi"
OUTPUT_DIR  = "./translator_model"
MAX_LEN     = 64
EPOCHS      = 3
BATCH_SIZE  = 8
LR          = 2e-5

# ─── 1. Load Dataset ──────────────────────────────────────────────────────────
print("Loading dataset...")
english, hindi = [], []

with open("hin.txt", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        english.append(parts[0])
        hindi.append(parts[1])

print(f"  Loaded {len(english):,} sentence pairs")

df = pd.DataFrame({
    "translation": [{"en": e, "hi": h} for e, h in zip(english, hindi)]
})

dataset = Dataset.from_pandas(df)

# ─── 2. Load Tokenizer & Model ────────────────────────────────────────────────
print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model     = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ─── 3. Preprocess ────────────────────────────────────────────────────────────
def preprocess(examples):
    inputs  = [item["en"] for item in examples["translation"]]
    targets = [item["hi"] for item in examples["translation"]]

    model_inputs = tokenizer(
        inputs, max_length=MAX_LEN, truncation=True, padding="max_length"
    )
    labels = tokenizer(
        text_target=targets, max_length=MAX_LEN, truncation=True, padding="max_length"
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

print("Tokenizing dataset...")
tokenized = dataset.map(preprocess, batched=True, remove_columns=dataset.column_names)

# ─── 4. Train / Val Split ─────────────────────────────────────────────────────
split          = tokenized.train_test_split(test_size=0.1, seed=42)
train_dataset  = split["train"]
valid_dataset  = split["test"]

# ─── 5. Trainer ───────────────────────────────────────────────────────────────
data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

training_args = Seq2SeqTrainingArguments(
    output_dir               = OUTPUT_DIR,
    evaluation_strategy      = "epoch",
    save_strategy            = "epoch",
    learning_rate            = LR,
    per_device_train_batch_size = BATCH_SIZE,
    per_device_eval_batch_size  = BATCH_SIZE,
    num_train_epochs         = EPOCHS,
    weight_decay             = 0.01,
    logging_steps            = 100,
    predict_with_generate    = True,
    save_total_limit         = 2,
    load_best_model_at_end   = True,
    fp16                     = False,
)

trainer = Seq2SeqTrainer(
    model         = model,
    args          = training_args,
    train_dataset = train_dataset,
    eval_dataset  = valid_dataset,
    tokenizer     = tokenizer,
    data_collator = data_collator,
)

# ─── 6. Train & Save ──────────────────────────────────────────────────────────
print("\nTraining started...\n")
trainer.train()
print("\nTraining complete.\n")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"\nModel saved to {OUTPUT_DIR}/")
