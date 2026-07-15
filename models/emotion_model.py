"""
Emotion Detection Model
------------------------
TF-IDF + Logistic Regression classifier trained on a labeled dataset
of text -> emotion (happy, sad, anxious, angry, stressed, neutral).

Run this file directly once to train and save the model:
    python models/emotion_model.py
"""

import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "emotion_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "emotion_model.pkl")

# Simple lexicon fallback used when the ML model's confidence is low
# (keeps the app robust even on very short / unseen inputs)
LEXICON = {
    "happy": ["happy", "khushi", "great", "excited", "joy", "proud", "smile", "accha", "wonderful"],
    "sad": ["sad", "udaas", "cry", "lonely", "hopeless", "empty", "miss", "akela"],
    "anxious": ["anxious", "nervous", "worry", "tension", "ghabra", "panic", "scared", "dread"],
    "angry": ["angry", "gussa", "furious", "irritat", "frustrat", "mad", "annoy"],
    "stressed": ["stress", "overwhelm", "burnout", "pressure", "exhaust", "deadline", "workload"],
}


def train_and_save_model():
    df = pd.read_csv(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["emotion"], test_size=0.2, random_state=42, stratify=df["emotion"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Validation Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, preds))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
    return pipeline


def load_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save_model()
    return joblib.load(MODEL_PATH)


# Words that flip or cancel a nearby keyword's meaning (negation handling)
NEGATION_WORDS = {"not", "no", "nahi", "nahin", "na", "kam", "khatam", "khatm", "less",
                   "without", "door", "gayab", "ghata", "reduced", "gone"}


def lexicon_boost(text, probs, classes):
    """Nudge predictions using keyword matches — helps on short/Hinglish text.
    Skips the boost if a negation word (not/nahi/kam/khatam/etc.) appears just
    before the keyword, so phrases like 'tension kam hui' (tension reduced)
    don't get boosted toward 'anxious'."""
    words = text.lower().replace(",", " ").replace(".", " ").split()
    scores = dict(zip(classes, probs))

    for emotion, keywords in LEXICON.items():
        if emotion not in scores:
            continue
        for kw in keywords:
            for i, word in enumerate(words):
                if kw in word:
                    window = words[max(0, i - 3):i]
                    if any(neg in window for neg in NEGATION_WORDS):
                        continue  # negated — skip this match
                    scores[emotion] += 0.15
                    break  # only count first clean match per keyword

    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}


_model = None


def get_model():
    global _model
    if _model is None:
        # Self-healing: if the existing pickle is missing, corrupted, or
        # incompatible with the locally installed scikit-learn version
        # (common after copying a .pkl trained on a different machine),
        # retrain fresh automatically instead of crashing the app.
        try:
            _model = load_model()
            _model.predict_proba(["test sentence"])
        except Exception:
            print("emotion_model.pkl missing/incompatible — retraining automatically...")
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
            _model = train_and_save_model()
    return _model


def predict_emotion(text: str):
    model = get_model()
    probs = model.predict_proba([text])[0]
    classes = model.classes_
    adjusted = lexicon_boost(text, probs, classes)
    emotion = max(adjusted, key=adjusted.get)
    confidence = round(adjusted[emotion], 3)
    return emotion, confidence


if __name__ == "__main__":
    train_and_save_model()
