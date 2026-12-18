"""Amazon Review Sentiment Analysis - entry point."""

import os

import joblib

from sentiment import evaluate, predict, preprocess, train
from sentiment.generate_data import generate

DATA_FILE = "data/reviews.csv"
MODEL_FILE = "models/sentiment_model.joblib"
OUTPUT_FOLDER = "outputs"

SAMPLE_REVIEWS = [
    "This product is amazing, I love it!",
    "Worst purchase ever, it broke in a day.",
    "Decent quality for the price, works fine.",
    "Terrible service and the item was damaged.",
]


def main() -> None:
    if not os.path.exists(DATA_FILE):
        generate(DATA_FILE)

    df = preprocess.load_and_clean(DATA_FILE)
    print(f"Loaded {len(df)} reviews | Positive: {int(df['sentiment'].sum())} "
          f"| Negative: {int((df['sentiment'] == 0).sum())}")

    X_train, X_test, y_train, y_test = train.split_data(df)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    models = train.train_all(train.build_models(), X_train, y_train)

    results = {}
    for name, model in models.items():
        results[name] = evaluate.evaluate(model, X_test, y_test)
        print(f"{name}: accuracy = {results[name]['accuracy']:.3f}, "
              f"F1 = {results[name]['f1']:.3f}")

    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = models[best_name]
    print(f"\nBest model: {best_name}\n")
    print(results[best_name]["report"])

    os.makedirs("models", exist_ok=True)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    joblib.dump(best_model, MODEL_FILE)
    evaluate.plot_confusion(best_model, X_test, y_test, OUTPUT_FOLDER, best_name)
    evaluate.plot_comparison(results, OUTPUT_FOLDER)

    print("Predictions on new reviews:")
    lines = []
    for review in SAMPLE_REVIEWS:
        label, conf = predict.predict_sentiment(best_model, review)
        line = f'  {label:<8} ({conf:.0%})  "{review}"'
        print(line)
        lines.append(line)

    with open(os.path.join(OUTPUT_FOLDER, "report.txt"), "w", encoding="utf-8") as f:
        f.write(f"Best model: {best_name}\n")
        f.write(f"Accuracy: {results[best_name]['accuracy']:.3f}\n")
        f.write(f"F1-score: {results[best_name]['f1']:.3f}\n\n")
        f.write(results[best_name]["report"] + "\n")
        f.write("Sample predictions:\n" + "\n".join(lines))
    print(f"\nSaved model, charts and report in '{OUTPUT_FOLDER}' and 'models'")


if __name__ == "__main__":
    main()