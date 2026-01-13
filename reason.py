# train_cause_from_SAD.py
"""
Supervised cause classifier for SAD_v1.xlsx (financial/health/work/relationship/others)

- Reads labeled data from SAD schema ("sentence", "top_label", ...).
- Optional: keep only stressor sentences (is_stressor == 1).
- Maps dataset's rich labels to your 5 target classes.
- Embeddings: sentence-transformers/all-mpnet-base-v2 (great CPU quality/speed tradeoff).
- Classifier: LightGBM (preferred) with class weights; LogisticRegression fallback.
- Saves artifacts.joblib with model, mappings, embedder name.
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
import joblib

# Embeddings
from sentence_transformers import SentenceTransformer

# LightGBM (optional)
try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except Exception:
    LGB_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# ===================== CONFIG =====================
XLSX_PATH = r"C:\Users\arnav\OneDrive\Desktop\Transformer Health\SAD_v1.xlsx"
TEXT_COL = "sentence"           # SAD schema
LABEL_COL = "top_label"         # SAD schema (final majority label)
FILTER_STRESSORS = True         # keep only is_stressor == 1
STRESSOR_COL = "is_stressor"

# Map SAD labels -> your 5 classes
TARGET_LABELS = ["financial", "health", "work", "relationship", "others"]

SAD_TO_TARGET: Dict[str, str] = {
    # exact strings as appear in SAD "top_label"
    "Financial Problem": "financial",
    "Health, Fatigue, or Physical Pain": "health",
    "Work": "work",
    "Social Relationships": "relationship",
    "Family Issues": "relationship",
    "School": "work",                      # treat school as work/academics
    "Emotional Turmoil": "others",
    "Everyday Decision Making": "others",
    "Other": "others",
}

# Training
RANDOM_STATE = 42
TEST_SIZE = 0.2
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

# Output
OUTPUT_DIR = Path("cause_from_SAD_outputs"); OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PATH = OUTPUT_DIR / "artifacts.joblib"
PREDS_PATH = OUTPUT_DIR / "val_predictions.csv"

# ===================== Utils =====================
def clean_text(s: str) -> str:
    if pd.isna(s): return ""
    s = str(s).strip()
    s = re.sub(r"http\S+|www\S+|https\S+", " ", s)
    s = re.sub(r"[\r\n]+", " ", s)
    s = re.sub(r"[^0-9A-Za-z\u00C0-\u024F\u1E00-\u1EFF\s]", " ", s)  # keep letters incl. accented
    s = re.sub(r"\s+", " ", s).strip()
    return s

def map_label(lbl: str) -> str:
    if pd.isna(lbl): return None
    lbl = str(lbl).strip()
    return SAD_TO_TARGET.get(lbl)

def embed_texts(texts: List[str], model_name: str = EMBED_MODEL) -> np.ndarray:
    embedder = SentenceTransformer(model_name)
    X = embedder.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    return X

# ===================== Main =====================
def main():
    logging.info("Loading Excel: %s", XLSX_PATH)
    df = pd.read_excel(XLSX_PATH, engine="openpyxl")  # sheet auto-detect

    if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
        raise KeyError(f"Expected columns '{TEXT_COL}' and '{LABEL_COL}'. Found: {df.columns.tolist()}")

    if FILTER_STRESSORS and STRESSOR_COL in df.columns:
        before = len(df)
        df = df[df[STRESSOR_COL] == 1].copy()
        logging.info("Filtered stressors: %d -> %d", before, len(df))

    # Map labels to 5-class target
    df["target"] = df[LABEL_COL].map(map_label)
    drop_before = len(df)
    df = df[~df["target"].isna()].copy()
    logging.info("Dropped rows with unmapped labels: %d -> %d", drop_before, len(df))

    # Clean text
    df["text_clean"] = df[TEXT_COL].astype(str).map(clean_text)
    # Drop empties
    df = df[df["text_clean"].str.len() > 0].copy()

    # Optional: deduplicate
    df = df.drop_duplicates(subset=["text_clean", "target"]).reset_index(drop=True)

    # Stats
    logging.info("Class counts (raw): %s", df["target"].value_counts().to_dict())

    # Label encoding to indices (fixed order TARGET_LABELS)
    label2idx = {l: i for i, l in enumerate(TARGET_LABELS)}
    idx2label = {i: l for l, i in label2idx.items()}

    y = df["target"].map(label2idx).astype(int).values
    X_text = df["text_clean"].tolist()

    # Stratified split
    X_train_text, X_val_text, y_train, y_val = train_test_split(
        X_text, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    logging.info("Train/Val split: %d / %d", len(X_train_text), len(X_val_text))

    # Embeddings
    logging.info("Encoding embeddings with %s ...", EMBED_MODEL)
    X_all = embed_texts(X_train_text + X_val_text, EMBED_MODEL)
    X_train = X_all[:len(X_train_text)]
    X_val   = X_all[len(X_train_text):]

    # Class weights (inverse frequency)
    counts = np.bincount(y_train, minlength=len(TARGET_LABELS))
    inv_freq = {c: (1.0 / max(counts[c], 1)) for c in range(len(TARGET_LABELS))}
    weights_train = np.array([inv_freq[int(c)] for c in y_train], dtype=np.float32)

    # Train
    if LGB_AVAILABLE:
        logging.info("Training LightGBM (weighted multiclass)...")
        dtrain = lgb.Dataset(X_train, label=y_train, weight=weights_train)
        dval   = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        params = {
            "objective": "multiclass",
            "num_class": len(TARGET_LABELS),
            "metric": "multi_logloss",
            "verbosity": -1,
            "seed": RANDOM_STATE,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "feature_pre_filter": False,
            "bagging_fraction": 0.9,
            "bagging_freq": 1,
            "feature_fraction": 0.9,
            "min_data_in_leaf": 20,
        }
        booster = lgb.train(
            params, dtrain,
            valid_sets=[dval],
            early_stopping_rounds=100,
            num_boost_round=2000,
            verbose_eval=100
        )
        model = booster
        clf_type = "lightgbm"
        val_probs = model.predict(X_val)
        y_pred = np.argmax(val_probs, axis=1)
    else:
        logging.info("LightGBM not found; training LogisticRegression (balanced).")
        clf = LogisticRegression(
            max_iter=3000, multi_class="multinomial", class_weight="balanced",
            random_state=RANDOM_STATE
        )
        clf.fit(X_train, y_train)
        model = clf
        clf_type = "logreg"
        y_pred = clf.predict(X_val)

    # Metrics
    acc = accuracy_score(y_val, y_pred)
    logging.info("Validation accuracy: %.4f", acc)
    logging.info(
        "Classification report:\n%s",
        classification_report(y_val, y_pred, target_names=[idx2label[i] for i in sorted(idx2label)])
    )

    # Save predictions (debug)
    pd.DataFrame({
        "text": X_val_text,
        "true": [idx2label[int(i)] for i in y_val],
        "pred": [idx2label[int(i)] for i in y_pred],
    }).to_csv(PREDS_PATH, index=False, encoding="utf-8")
    logging.info("Saved validation predictions to: %s", PREDS_PATH)

    # Save artifacts
    artifacts = {
        "model": model,
        "clf_type": clf_type,
        "label2idx": label2idx,
        "idx2label": idx2label,
        "embed_model": EMBED_MODEL,
        "dataset": "SAD_v1.xlsx",
        "mapping": SAD_TO_TARGET,
        "filter_stressors": FILTER_STRESSORS,
    }
    joblib.dump(artifacts, ARTIFACT_PATH)
    logging.info("Saved artifacts to: %s", ARTIFACT_PATH)

    print("\n✅ DONE")
    print(f"Artifacts: {ARTIFACT_PATH}")
    print(f"Val accuracy: {acc:.4f}")

# ============== Quick predict helper (for your Streamlit) ==============
def load_artifacts(path=str(ARTIFACT_PATH)):
    obj = joblib.load(path)
    embedder = SentenceTransformer(obj["embed_model"])
    return obj, embedder

def predict_texts(texts: List[str], obj=None, embedder=None):
    if obj is None or embedder is None:
        obj, embedder = load_artifacts()
    model = obj["model"]; clf_type = obj["clf_type"]; idx2label = obj["idx2label"]

    def _clean(s): 
        return clean_text(s)

    X = embedder.encode([_clean(t) for t in texts], convert_to_numpy=True, show_progress_bar=False)
    if clf_type == "lightgbm":
        probs = model.predict(X)
        idx = np.argmax(probs, axis=1)
    else:
        idx = model.predict(X)
    return [idx2label[int(i)] for i in idx]

if __name__ == "__main__":
    main()
