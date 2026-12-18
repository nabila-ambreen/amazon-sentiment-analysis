"""Predict sentiment for new reviews."""

import joblib

from .preprocess import clean_text


def load_model(path: str):
    return joblib.load(path)


def predict_sentiment(model, review: str) -> tuple:
    cleaned = clean_text(review)
    label = int(model.predict([cleaned])[0])
    confidence = float(model.predict_proba([cleaned])[0].max())
    return ("Positive" if label == 1 else "Negative"), confidence