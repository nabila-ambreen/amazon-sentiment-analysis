"""Model evaluation and plots."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)


def evaluate(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "report": classification_report(
            y_test, pred, target_names=["Negative", "Positive"]
        ),
    }


def plot_confusion(model, X_test, y_test, folder, name):
    os.makedirs(folder, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test,
        display_labels=["Negative", "Positive"], cmap="Blues", ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def plot_comparison(results: dict, folder):
    os.makedirs(folder, exist_ok=True)
    names = list(results)
    acc = [results[n]["accuracy"] for n in names]
    f1 = [results[n]["f1"] for n in names]
    x = range(len(names))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - 0.2 for i in x], acc, width=0.4, label="Accuracy", color="#2563eb")
    ax.bar([i + 0.2 for i in x], f1, width=0.4, label="F1-score", color="#16a34a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "model_comparison.png"), dpi=150)
    plt.close(fig)