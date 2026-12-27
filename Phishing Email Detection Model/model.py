"""Scikit-learn training, evaluation, and prediction for Phishing Email Detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MinMaxScaler

from features import EmailFeatureExtractor, analyze_email_features

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "emails.csv"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "phishing_model.joblib"

LABEL_NAMES = {0: "Safe", 1: "Phishing"}


def load_dataset(csv_path: str | Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the labeled phishing/safe email CSV dataset."""
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset CSV must contain 'text' and 'label' columns.")
    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def build_pipeline() -> Pipeline:
    """Build a Scikit-learn Pipeline combining TF-IDF and URL/keyword features."""
    combined_features = FeatureUnion(
        transformer_list=[
            (
                "text_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                ),
            ),
            (
                "email_signals",
                Pipeline(
                    steps=[
                        ("extract", EmailFeatureExtractor()),
                        ("scale", MinMaxScaler()),
                    ]
                ),
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("features", combined_features),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )


def train_and_evaluate(
    csv_path: str | Path = DEFAULT_DATASET_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    save_path: str | Path | None = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Train the phishing classifier and compute accuracy & confusion matrix."""
    df = load_dataset(csv_path)
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Safe", "Phishing"],
        zero_division=0,
    )

    if save_path is not None:
        joblib.dump(pipeline, save_path)

    return {
        "pipeline": pipeline,
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def predict_email(text: str, pipeline: Pipeline) -> dict[str, Any]:
    """Classify a single email as 'Phishing' or 'Safe' with feature diagnostics."""
    pred_id = int(pipeline.predict([text])[0])
    probabilities = pipeline.predict_proba([text])[0]
    confidence = float(probabilities[pred_id])
    features = analyze_email_features(text)

    return {
        "label": LABEL_NAMES[pred_id],
        "label_id": pred_id,
        "confidence": round(confidence, 4),
        "phishing_probability": round(float(probabilities[1]), 4),
        "safe_probability": round(float(probabilities[0]), 4),
        "features": features,
    }
