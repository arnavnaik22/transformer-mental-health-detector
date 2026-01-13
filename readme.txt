Mental Health and Stress-Cause Detection

This repository contains an end-to-end natural language processing system for analyzing mental health–related text. The system is designed to jointly identify psychological conditions and their underlying stress causes from free-form user input. It integrates transformer-based deep learning models and classical machine learning over semantic embeddings and is deployed through an interactive Streamlit application.

The dual-model architecture separates what mental health condition is expressed from why the distress occurs, enabling structured, interpretable insights and scalable analysis.

System Overview

The system consists of two independently trained models that operate during inference:

Mental Health Classification Model
A fine-tuned RoBERTa transformer that classifies text into mental health categories such as depression, anxiety, stress, bipolar disorder, and personality disorder.

Stress Cause Classification Model
A supervised classifier built on Sentence-Transformer embeddings and a LightGBM backend to identify the primary stressor behind the text, categorizing it as financial, work, health, relationship, or others.

An additional rule-based module flags emergency or crisis-related language to identify high-risk inputs.

Datasets

The models are trained on curated public datasets. These are training artifacts and not included in the deployment, but are referenced here for transparency and reproducibility.

Stress and Cause (SAD) Dataset

Source: Stress Annotated Dataset (SAD)

Repository: https://github.com/PervasiveWellbeingTech/Stress-Annotated-Dataset-SAD

Used for training the stress cause classifier.

Contains human-annotated stressor labels aligned to cause categories.

Reddit Mental Health Data

Source: Kaggle dataset

Link: https://www.kaggle.com/datasets/neelghoshal/reddit-mental-health-data/data

Used for training the transformer-based mental health classifier.

Contains Reddit posts labeled with mental health conditions.

Models Used
Mental Health Classifier

Architecture: roberta-base fine-tuned for classification

Framework: Hugging Face Transformers

Task: Multi-class mental health condition prediction

Deployment: Transformer pipeline (CPU compatible)

Stress Cause Classifier

Embedding Model: sentence-transformers/all-mpnet-base-v2

Classifier: LightGBM or Logistic Regression fallback

Task: Stress cause identification

Training: Semantic embedding + supervised model

Project Structure
├── app.py
├── cause_from_SAD_outputs/
│   └── artifacts.joblib
├── saved_model/
│   └── mental_health_roberta_cpu/
├── requirements.txt
└── README.md


app.py – Main application that loads models, processes input, and presents results.

cause_from_SAD_outputs/artifacts.joblib – Serialized stress cause classifier and embedding config.

saved_model/mental_health_roberta_cpu/ – Fine-tuned RoBERTa model, tokenizer, and metadata.

requirements.txt – Python package dependencies.

Training scripts and raw datasets are intentionally excluded from the deployment repository to maintain a focused and lightweight inference package.

Installation and Usage

Clone the repository:

git clone https://github.com/YOUR_USERNAME/transformer-mental-health-detector.git
cd transformer-mental-health-detector


Install dependencies:

pip install -r requirements.txt


Run the Streamlit application:

streamlit run app.py


The application supports:

Single-text analysis with probability visualization

Batch CSV processing

Emergency and high-risk language detection

Operational Notes

This system is designed for demonstration and research purposes.

It should not be used as a diagnostic or clinical tool.

For large-scale or production deployment, model optimization and backend integration are recommended.

Acknowledgements

Stress Annotated Dataset (SAD) from Pervasive Wellbeing Tech

Reddit Mental Health Data from Kaggle