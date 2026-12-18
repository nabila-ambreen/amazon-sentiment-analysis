import unittest

import pandas as pd

from sentiment import preprocess, train


class TestSentiment(unittest.TestCase):
    def test_clean_text_lowercase_and_symbols(self):
        self.assertEqual(preprocess.clean_text("GREAT Product!!! 10/10"), "great product")

    def test_clean_text_html_and_links(self):
        text = "<br>Nice item http://example.com"
        self.assertEqual(preprocess.clean_text(text), "nice item")

    def test_model_learns_simple_sentiment(self):
        reviews = ["love it great", "excellent good", "wonderful amazing",
                   "terrible bad", "awful worst", "horrible poor"] * 5
        labels = [1, 1, 1, 0, 0, 0] * 5
        df = pd.DataFrame({"clean_review": reviews, "sentiment": labels})
        model = train.build_models()["Logistic Regression"]
        model.fit(df["clean_review"], df["sentiment"])
        self.assertEqual(model.predict(["great amazing"])[0], 1)
        self.assertEqual(model.predict(["terrible awful"])[0], 0)

    def test_split_sizes(self):
        df = pd.DataFrame({"clean_review": ["good", "bad"] * 50,
                           "sentiment": [1, 0] * 50})
        X_train, X_test, _, _ = train.split_data(df, test_size=0.2)
        self.assertEqual(len(X_train), 80)
        self.assertEqual(len(X_test), 20)


if __name__ == "__main__":
    unittest.main()