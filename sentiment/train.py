"""Model building and training."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def split_data(df, test_size=0.2, seed=42):
    return train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=test_size, random_state=seed, stratify=df["sentiment"],
    )


def build_models() -> dict:
    def make(clf):
        return Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english")),
            ("clf", clf),
        ])

    return {
        "Logistic Regression": make(LogisticRegression(max_iter=1000)),
        "Naive Bayes": make(MultinomialNB()),
    }


def train_all(models: dict, X_train, y_train) -> dict:
    for model in models.values():
        model.fit(X_train, y_train)
    return models