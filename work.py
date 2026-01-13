# app.py
"""
🧠 Mental Health & Depression Reason Detector (Final Wired Version)

What this does:
- Cause/Reason classifier (financial / health / work / relationship / others) using your artifacts.joblib
- Transformer mental-health classifier (stress / depression / anxiety / bipolar / personality) using your saved RoBERTa
- Emergency/urgency detection
- Probability bar charts
- Single-text & Batch modes & a simple dashboard
"""

# ====================== Imports ======================
import os
import re
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

# Hugging Face
from transformers import pipeline

# Sentence-Transformers (for cause classifier)
from sentence_transformers import SentenceTransformer

# NLTK (keywords/key sentences)
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
STOP_WORDS = set(stopwords.words('english'))

# ====================== Paths / Config ======================
# 👉 Update these paths for your machine
CAUSE_ARTIFACT_PATH = r"C:\Users\arnav\OneDrive\Desktop\Transformer Health\cause_from_SAD_outputs\artifacts.joblib"
TRANSFORMER_MODEL_DIR = r"C:\Users\arnav\OneDrive\Desktop\Transformer Health\saved_model\mental_health_roberta_cpu"

# For batch mode previews
MAX_TEXT_PREVIEW = 160

# Emergency keywords
EMERGENCY_WORDS = [
    "suicide", "kill myself", "hurt myself", "hurt", "hopeless", "die",
    "panic attack", "end my life", "self-harm", "self harm", "emergency", "overdose"
]

# Map HF raw labels to readable names
MENTAL_HEALTH_LABELS = {
    "LABEL_0": "Stress",
    "LABEL_1": "Depression",
    "LABEL_2": "Bipolar disorder",
    "LABEL_3": "Personality disorder",
    "LABEL_4": "Anxiety"
}

# ====================== Small NLP Helpers ======================
def extract_keywords(text, top_n=6):
    words = [w for w in word_tokenize(text.lower()) if w.isalpha() and w not in STOP_WORDS]
    if not words:
        return []
    freq = pd.Series(words).value_counts()
    return list(freq.index[:top_n])

def extract_key_sentences(text, top_n=2):
    sentences = sent_tokenize(text)
    if len(sentences) <= top_n:
        return sentences
    keywords = extract_keywords(text, top_n=10)
    scores = []
    for s in sentences:
        s_words = [w for w in word_tokenize(s.lower()) if w.isalpha()]
        score = sum([1 for w in s_words if w in keywords])
        scores.append(score)
    top_idx = np.argsort(scores)[-top_n:]
    return [sentences[i] for i in top_idx]

def check_emergency(text):
    t = text.lower()
    return any(k in t for k in EMERGENCY_WORDS)

# ====================== Reason Classifier (NEW, aligned with train_cause_from_SAD.py) ======================
def _clean_text_simple(s: str) -> str:
    if s is None: return ""
    s = str(s).strip()
    s = re.sub(r"http\S+|www\S+|https\S+", " ", s)
    s = re.sub(r"[\r\n]+", " ", s)
    s = re.sub(r"[^0-9A-Za-z\u00C0-\u024F\u1E00-\u1EFF\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _hard_override_label(text: str):
    """Optional keyword nudges for obvious cases; comment out if you don't want rules."""
    t = text.lower()
    if any(w in t for w in ["rent", "money", "salary", "bills", "payment", "loan", "emi", "financial", "credit card", "bank account", "rent due"]):
        return "financial"
    if any(w in t for w in ["girlfriend", "boyfriend", "partner", "ex", "breakup", "heartbroken", "left me", "my partner", "my ex"]):
        return "relationship"
    return None

class CauseClassifier:
    """
    Loads artifacts.joblib produced by train_cause_from_SAD.py and performs cause prediction.

    Expected artifacts keys:
      - 'model'       : LightGBM Booster OR sklearn LogisticRegression
      - 'clf_type'    : 'lightgbm' | 'logreg'
      - 'idx2label'   : {int_idx: "label"} with labels in TARGET_LABELS order
      - 'embed_model' : Sentence-Transformers model name string (e.g., 'sentence-transformers/all-mpnet-base-v2')
    """
    def __init__(self, artifact_path: str):
        self.obj = joblib.load(artifact_path)
        self.model = self.obj["model"]
        self.clf_type = self.obj["clf_type"]
        self.idx2label = self.obj["idx2label"]
        # IMPORTANT: training saved the *name*; we re-instantiate here
        self.embedder = SentenceTransformer(self.obj["embed_model"])

    def predict_proba(self, texts):
        cleaned = [_clean_text_simple(t) for t in texts]
        emb = self.embedder.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
        if self.clf_type == "lightgbm":
            probs = self.model.predict(emb)       # (n, C)
        else:
            probs = self.model.predict_proba(emb) # (n, C)
        return np.array(probs)

    def predict(self, texts):
        """Returns (labels, probs_matrix)"""
        overrides = [_hard_override_label(t) for t in texts]
        need_idx = [i for i, o in enumerate(overrides) if o is None]
        n_classes = len(self.idx2label)
        probs = np.zeros((len(texts), n_classes), dtype=float)

        if need_idx:
            sub = [texts[i] for i in need_idx]
            sub_probs = self.predict_proba(sub)
            for k, i_global in enumerate(need_idx):
                probs[i_global] = sub_probs[k]

        inv = {v: k for k, v in self.idx2label.items()}
        for i, o in enumerate(overrides):
            if o is not None and o in inv:
                oh = np.zeros(n_classes, dtype=float)
                oh[inv[o]] = 1.0
                probs[i] = oh

        pred_idx = probs.argmax(axis=1).tolist()
        labels = [self.idx2label[int(i)] for i in pred_idx]
        return labels, probs

# ====================== Loaders (cached) ======================
@st.cache_resource
def load_reason_classifier():
    if not os.path.exists(CAUSE_ARTIFACT_PATH):
        raise FileNotFoundError(f"Cause artifacts not found at:\n{CAUSE_ARTIFACT_PATH}")
    return CauseClassifier(CAUSE_ARTIFACT_PATH)

@st.cache_resource
def load_transformer_pipeline():
    if not os.path.isdir(TRANSFORMER_MODEL_DIR):
        raise FileNotFoundError(f"Transformer model folder not found:\n{TRANSFORMER_MODEL_DIR}")
    # return_all_scores=True lets us build the probability bar
    return pipeline(
        "text-classification",
        model=TRANSFORMER_MODEL_DIR,
        tokenizer=TRANSFORMER_MODEL_DIR,
        return_all_scores=True
    )

# ====================== UI ======================
st.set_page_config(page_title="Mental Health Detector", page_icon="🧠", layout="wide")
st.markdown("<h1 style='text-align:center; color:#1f77b4;'>🧠 Mental Health & Depression Reason Detector</h1>", unsafe_allow_html=True)
st.markdown("---")

# Load models
try:
    cause_clf = load_reason_classifier()
    transformer_clf = load_transformer_pipeline()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

mode = st.sidebar.radio("Select Mode:", ["Single Text Analysis", "Batch Analysis", "Dashboard"])

# ====================== Single Text Analysis ======================
if mode == "Single Text Analysis":
    st.header("📝 Analyze Single Text")
    user_text = st.text_area("Enter text to analyze:", height=160)

    if st.button("🔍 Analyze"):
        if user_text.strip():
            with st.spinner("Analyzing..."):
                # Emergency
                emergency = check_emergency(user_text)

                # Reason prediction
                reason_labels, reason_probs = cause_clf.predict([user_text])
                reason = reason_labels[0]
                reason_vec = reason_probs[0]
                reason_df = pd.DataFrame({
                    "Reason": [cause_clf.idx2label[i] for i in range(len(cause_clf.idx2label))],
                    "Probability": reason_vec
                })

                # Mental health prediction (Transformer)
                mh_scores = transformer_clf(user_text)[0]  # list of dicts [{'label','score'},...]
                mh_top = max(mh_scores, key=lambda d: d['score'])
                mh_label = MENTAL_HEALTH_LABELS.get(mh_top['label'], mh_top['label'])
                mh_score = mh_top['score']
                mh_prob_df = pd.DataFrame([
                    {"Mental Health": MENTAL_HEALTH_LABELS.get(d["label"], d["label"]),
                     "Probability": d["score"]} for d in mh_scores
                ])

                # Display
                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("🎯 Predicted Reason")
                    st.markdown(
                        f"<div style='background-color:#f0f2f6; padding:1rem; border-radius:0.5rem;'>{reason}</div>",
                        unsafe_allow_html=True
                    )
                    # Keywords & key sentences (optional)
                    kw = extract_keywords(user_text, top_n=6)
                    ks = extract_key_sentences(user_text, top_n=2)
                    st.write("**Keywords:**", ", ".join(kw))
                    st.write("**Key Sentences:**")
                    for s in ks:
                        st.info(s)

                    fig_reason = px.bar(
                        reason_df, x="Reason", y="Probability",
                        color="Probability", color_continuous_scale="Reds",
                        labels={"Probability": "Confidence"}
                    )
                    fig_reason.update_layout(height=320, showlegend=False)
                    st.plotly_chart(fig_reason, use_container_width=True)

                with col2:
                    st.subheader("🧠 Mental Health (Transformer)")
                    st.markdown(
                        f"<div style='background-color:#f0f2f6; padding:1rem; border-radius:0.5rem;'>{mh_label} ({mh_score:.2f})</div>",
                        unsafe_allow_html=True
                    )
                    fig_mh = px.bar(
                        mh_prob_df, x="Mental Health", y="Probability",
                        color="Probability", color_continuous_scale="Blues",
                        labels={"Probability": "Confidence"}
                    )
                    fig_mh.update_layout(height=320, showlegend=False)
                    st.plotly_chart(fig_mh, use_container_width=True)

                # Emergency banner
                if emergency:
                    st.markdown("---")
                    st.markdown("""
                        <div style='
                            background: linear-gradient(135deg, #ff0000 0%, #cc0000 100%);
                            color: white; padding: 2rem; border-radius: 1rem;
                            box-shadow: 0 5px 20px rgba(255,0,0,0.5);
                            animation: pulse 2s infinite; border: 3px solid #ff6666; margin: 2rem 0;
                        '>
                            <style>
                                @keyframes pulse {
                                    0%,100% { box-shadow: 0 5px 20px rgba(255,0,0,0.5); }
                                    50% { box-shadow: 0 5px 30px rgba(255,0,0,0.8); }
                                }
                            </style>
                            <div style='text-align:center;'>
                                <h1 style='margin:0; font-size:3rem;'>🚨</h1>
                                <h2 style='margin:0.5rem 0 1rem 0; font-size:2rem; font-weight:bold;'>EMERGENCY DETECTED!</h2>
                                <p style='margin:0.5rem 0; font-size:1.2rem;'>This text contains urgent/crisis language.</p>
                                <p style='margin:0.5rem 0; font-size:1.1rem;'>⚠️ IMMEDIATE PROFESSIONAL ATTENTION RECOMMENDED ⚠️</p>
                                <div style='margin-top:1.5rem; padding:1rem; background:rgba(255,255,255,0.2); border-radius:0.5rem;'}>
                                    <p style='margin:0 0 0.5rem 0; font-weight:bold;'>CRISIS HELPLINES:</p>
                                    <p style='margin:0.25rem 0;'>📞 National Suicide Prevention(India) : <strong>9152987821</strong></p>
                                    <p style='margin:0.25rem 0;'>💬 Crisis Text Line (US): Text <strong>HOME</strong> to <strong>741741</strong></p>
                                    <p style='margin:0.25rem 0;'>🌐 International: <strong>findahelpline.com</strong></p>
                                </div>
                            </div>
                        </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("Please enter some text to analyze.")

# ====================== Batch Analysis ======================
elif mode == "Batch Analysis":
    st.header("📊 Batch Analysis")
    st.write("Upload a CSV file with a column containing text data.")
    uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("### Preview of uploaded data:")
        st.dataframe(df.head())

        text_column = st.selectbox("Select the text column:", df.columns)

        if st.button("🔍 Analyze Batch"):
            with st.spinner("Processing batch..."):
                rows = []
                for idx, text in enumerate(df[text_column].astype(str)):
                    if not text.strip():
                        continue
                    emergency = check_emergency(text)

                    # Reason
                    r_labels, r_probs = cause_clf.predict([text])
                    reason = r_labels[0]
                    rv = r_probs[0]
                    top_reason_prob = float(rv.max())

                    # Transformer
                    mh_scores = transformer_clf(text)[0]
                    mh_top = max(mh_scores, key=lambda d: d['score'])
                    mh_label = MENTAL_HEALTH_LABELS.get(mh_top['label'], mh_top['label'])
                    mh_score = float(mh_top['score'])

                    rows.append({
                        "Index": idx,
                        "Text": (text[:MAX_TEXT_PREVIEW] + "...") if len(text) > MAX_TEXT_PREVIEW else text,
                        "Reason": reason,
                        "Reason Confidence": f"{top_reason_prob:.2f}",
                        "Mental Health": mh_label,
                        "MH Confidence": f"{mh_score:.2f}",
                        "Emergency": emergency
                    })

                res_df = pd.DataFrame(rows)
                st.write("### Analysis Results")
                st.dataframe(res_df)

                csv = res_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv,
                    file_name="mental_health_analysis_results.csv",
                    mime="text/csv"
                )

                # Summary
                st.write("### Summary Statistics")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Analyzed", len(res_df))
                    st.metric("Emergency Cases", int(res_df["Emergency"].sum()))
                with col2:
                    if not res_df.empty:
                        rc = res_df["Reason"].value_counts()
                        fig_r = px.pie(values=rc.values, names=rc.index, title="Reason Distribution")
                        st.plotly_chart(fig_r, use_container_width=True)
                with col3:
                    if not res_df.empty:
                        mc = res_df["Mental Health"].value_counts()
                        fig_m = px.pie(values=mc.values, names=mc.index, title="Mental Health Distribution")
                        st.plotly_chart(fig_m, use_container_width=True)

# ====================== Dashboard (simple demo) ======================
else:
    st.header("📈 Dashboard Overview")
    st.info("📌 Upload data in Batch Analysis mode to generate meaningful dashboard statistics. Below are sample visuals.")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sample Reason Distribution")
        sample_reasons = pd.DataFrame({
            "Reason": ["Work", "Finance", "Relationship", "Health", "Others"],
            "Count": [45, 30, 25, 15, 10]
        })
        fig1 = px.bar(sample_reasons, x="Reason", y="Count", color="Count", color_continuous_scale="Viridis")
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        st.subheader("Sample Mental Health Distribution")
        sample_mh = pd.DataFrame({
            "Mental Health": ["Depression", "Anxiety", "Stress", "Bipolar disorder", "Personality disorder"],
            "Count": [50, 40, 30, 10, 5]
        })
        fig2 = px.pie(sample_mh, values="Count", names="Mental Health")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Emergency Cases Over Time (Sample)")
    dates = pd.date_range(start="2024-01-01", end="2024-12-31", freq="M")
    emergency_trend = pd.DataFrame({
        "Date": dates,
        "Emergency Cases": np.random.randint(5, 20, len(dates))
    })
    fig3 = px.line(emergency_trend, x="Date", y="Emergency Cases", markers=True, title="Monthly Emergency Cases Trend")
    st.plotly_chart(fig3, use_container_width=True)

# ====================== Sidebar ======================
st.sidebar.markdown("---")
st.sidebar.info("""
**About this app:**
- Detects depression reasons (financial/health/work/relationship/others) using your trained artifacts
- Classifies mental health conditions using your fine-tuned Transformer
- Identifies emergency/urgent cases
- Supports batch processing & a simple dashboard
""")
st.sidebar.warning("""
⚠️ **Disclaimer:**
This tool is for informational purposes only and should not replace professional mental health care.
""")
