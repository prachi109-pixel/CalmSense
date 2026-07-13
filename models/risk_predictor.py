"""
Predictive Modeling for Mental Health Risk
--------------------------------------------
Stage 3 of the pipeline: uses a supervised ML model (Random Forest) trained
on wearable/behavioral signals + emotion-derived features to classify a
user's mental health risk level as Low / Moderate / High.

This is intentionally SEPARATE from the PHQ-9/GAD-7 rule-based tests
(utils/diagnosis_tests.py) — those are direct clinical self-report tools,
while this model predicts risk from *indirect* behavioral signals
(sleep, activity, screen time, social interaction, mood-log sentiment),
which is closer to how real wearable-based mental health risk systems work.

Dataset: data/wearable_behavior_dataset.csv is a SYNTHETIC illustrative
dataset (see README for how to plug in real data e.g. DAIC-WOZ / CLPsych
derived features once you have access to those restricted datasets).
"""

import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "wearable_behavior_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "risk_model.pkl")

FEATURES = [
    "sleep_hours", "heart_rate", "steps", "screen_time_hours",
    "social_interaction_score", "negative_emotion_ratio", "text_sentiment_score",
]


def train_and_save_model():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["risk_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Risk Model Validation Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Risk model saved to {MODEL_PATH}")
    return pipeline


def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save_model()
    return joblib.load(MODEL_PATH)


_model = None


def get_model():
    global _model
    if _model is None:
        # Self-healing: retrain automatically if the pickle is missing,
        # corrupted, or incompatible with the locally installed scikit-learn.
        try:
            _model = load_model()
            dummy = pd.DataFrame([[7.0, 75, 6000, 4.0, 5, 0.3, 0.6]], columns=FEATURES)
            _model.predict_proba(dummy)
        except Exception:
            print("risk_model.pkl missing/incompatible — retraining automatically...")
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
            _model = train_and_save_model()
    return _model


def predict_risk(features: dict):
    """
    features must contain keys matching FEATURES:
    sleep_hours, heart_rate, steps, screen_time_hours,
    social_interaction_score, negative_emotion_ratio, text_sentiment_score
    Returns (risk_level, confidence, probability_breakdown)
    """
    model = get_model()
    row = pd.DataFrame([[features[f] for f in FEATURES]], columns=FEATURES)
    probs = model.predict_proba(row)[0]
    classes = model.classes_
    breakdown = dict(zip(classes, [round(p, 3) for p in probs]))
    risk_level = max(breakdown, key=breakdown.get)
    confidence = breakdown[risk_level]
    return risk_level, confidence, breakdown


if __name__ == "__main__":
    train_and_save_model()
