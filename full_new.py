"""
full_new.py - CPU-friendly Mental Health Classifier (robust TrainingArguments)
Author: Arnav (patched)
Notes:
 - Uses a public model by default ("roberta-base") to avoid gated-repo errors.
 - TrainingArguments are created by filtering kwargs to match the installed transformers version.
 - CPU-only (CUDA_VISIBLE_DEVICES="").
 - No 'global' misuse; column autodetection uses local variables.
 - Saves model, tokenizer, label mapping, and training metadata.
"""

import os
import re
import json
import random
import inspect
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# ---------------- CONFIG ----------------
CSV_PATH = r"C:\Users\arnav\OneDrive\Desktop\Transformer Health\Combined Data.csv"
DEFAULT_TEXT_COL = "statement"
DEFAULT_LABEL_COL = "status"

# Use a public model by default to avoid gated repo issues.
# If you have authenticated access to a gated model, replace with that name and authenticate.
MODEL_NAME = "roberta-base"

MODEL_SAVE_PATH = "saved_model/mental_health_roberta_cpu"
SEED = 42
EPOCHS = 2            # Increase if training on GPU later
BATCH_SIZE = 8
MAX_LEN = 128
VALID_FRAC = 0.2
# ----------------------------------------

# Force CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
DEVICE = "cpu"

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

set_seed()

# ---------------- utilities ----------------
def get_stopwords():
    try:
        import nltk
        from nltk.corpus import stopwords
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))
    except Exception:
        # lightweight fallback
        return set([
            "a","an","the","and","or","if","is","it","this","that","to","i","you",
            "of","for","in","on","my","me","we","they","them","be","are","was","were"
        ])

STOPWORDS = get_stopwords()

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return " ".join(tokens)

def balance_classes_undersample(df, label_col, seed=SEED):
    counts = df[label_col].value_counts()
    min_count = int(counts.min())
    parts = []
    for lbl in counts.index:
        part = df[df[label_col] == lbl].sample(n=min_count, random_state=seed)
        parts.append(part)
    balanced = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return balanced

def load_tokenizer_and_model_or_raise(model_name, num_labels, use_auth_token=None):
    try:
        print(f"Loading tokenizer and model: {model_name}")
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, use_auth_token=use_auth_token)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, use_auth_token=use_auth_token)
        print(f"✅ Successfully loaded {model_name}")
        return tokenizer, model
    except Exception as e:
        raise RuntimeError(f"Failed to load model '{model_name}': {e}")

# ---------------- main ----------------
def main():
    Path(MODEL_SAVE_PATH).mkdir(parents=True, exist_ok=True)
    print(f"Device: {DEVICE}")
    print("Loading CSV:", CSV_PATH)
    df = pd.read_csv(CSV_PATH, encoding="utf-8", engine="python")
    print("Initial shape:", df.shape)
    print("Columns:", df.columns.tolist())

    # local column names (avoid global modifications)
    text_col = DEFAULT_TEXT_COL if DEFAULT_TEXT_COL in df.columns else None
    label_col = DEFAULT_LABEL_COL if DEFAULT_LABEL_COL in df.columns else None

    # try common alternatives
    if text_col is None:
        for cand in ["text", "statement", "body", "content"]:
            if cand in df.columns:
                text_col = cand
                print(f"Using text column: '{text_col}'")
                break
    if label_col is None:
        for cand in ["label", "status", "target", "category"]:
            if cand in df.columns:
                label_col = cand
                print(f"Using label column: '{label_col}'")
                break

    if text_col is None or label_col is None:
        raise KeyError(f"Could not find text or label columns. CSV columns: {df.columns.tolist()}")

    # restrict to necessary columns and drop missing labels/text
    df = df[[text_col, label_col]].dropna(subset=[text_col, label_col]).reset_index(drop=True)

    # clean text
    df["clean_text"] = df[text_col].apply(clean_text)
    print("Sample cleaned text (first 5):")
    for i, s in enumerate(df["clean_text"].head(5).tolist(), 1):
        print(f"{i}. {s[:200]}")

    # encode labels
    le = LabelEncoder()
    df["label_encoded"] = le.fit_transform(df[label_col].astype(str))
    num_labels = len(le.classes_)
    print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
    # save mapping
    with open(os.path.join(MODEL_SAVE_PATH, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({str(k): int(v) for k, v in zip(le.classes_, le.transform(le.classes_))}, f, ensure_ascii=False, indent=2)

    # balance dataset
    df_bal = balance_classes_undersample(df, "label_encoded")
    print("Balanced dataset shape:", df_bal.shape)

    # split train/val
    df_bal = df_bal.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_val = int(len(df_bal) * VALID_FRAC)
    val_df = df_bal.iloc[:n_val]
    train_df = df_bal.iloc[n_val:]
    print(f"Train size: {len(train_df)} | Val size: {len(val_df)}")

    # load tokenizer & model (public MODEL_NAME by default)
    # If you need to use an authenticated/gated model, set use_auth_token to a valid token or login with `huggingface-cli login`.
    tokenizer, model = load_tokenizer_and_model_or_raise(MODEL_NAME, num_labels=num_labels)

    # prepare datasets
    train_ds = Dataset.from_pandas(train_df[["clean_text", "label_encoded"]].rename(columns={"label_encoded": "labels"}))
    val_ds = Dataset.from_pandas(val_df[["clean_text", "label_encoded"]].rename(columns={"label_encoded": "labels"}))

    def tokenize_fn(batch):
        return tokenizer(batch["clean_text"], truncation=True, padding="max_length", max_length=MAX_LEN)

    train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["clean_text"])
    val_ds = val_ds.map(tokenize_fn, batched=True, remove_columns=["clean_text"])

    train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    val_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])

    # ---------------- Robust TrainingArguments creation ----------------
    base_training_kwargs = {
        "output_dir": "results",
        "evaluation_strategy": "epoch",  # modern
        "save_strategy": "epoch",        # modern
        "learning_rate": 2e-5,
        "per_device_train_batch_size": BATCH_SIZE,
        "per_device_eval_batch_size": BATCH_SIZE,
        "num_train_epochs": EPOCHS,
        "weight_decay": 0.01,
        "report_to": "none",
        "logging_dir": "logs",
        "logging_steps": 20,
        "seed": SEED,
        "fp16": False,
        "no_cuda": True,  # older flag; will be filtered out if unsupported
    }

    # Filter kwargs to only those accepted by installed transformers TrainingArguments
    sig = inspect.signature(TrainingArguments.__init__)
    accepted_params = set(sig.parameters.keys())
    accepted_params.discard("self")
    filtered_kwargs = {k: v for k, v in base_training_kwargs.items() if k in accepted_params}

    training_args = TrainingArguments(**filtered_kwargs)
    print("TrainingArguments created with keys:", sorted(filtered_kwargs.keys()))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    print("\nStarting training on CPU...")
    trainer.train()

    # save model + tokenizer + meta
    print(f"Saving model to: {MODEL_SAVE_PATH}")
    model.save_pretrained(MODEL_SAVE_PATH)
    tokenizer.save_pretrained(MODEL_SAVE_PATH)

    meta = {
        "model_used": MODEL_NAME,
        "num_labels": num_labels,
        "label_classes": list(le.classes_),
        "seed": SEED,
        "max_len": MAX_LEN,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
    }
    with open(os.path.join(MODEL_SAVE_PATH, "training_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Done. Model, tokenizer, and mappings saved.")

if __name__ == "__main__":
    main()
