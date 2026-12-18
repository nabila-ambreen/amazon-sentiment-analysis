# Amazon Product Review Sentiment Analysis

A machine learning pipeline that classifies product reviews as positive or negative using TF-IDF features and Scikit-learn classifiers.

## Features
- Text cleaning (lowercase, HTML/link/symbol removal)
- TF-IDF features with unigrams and bigrams
- Train/test split with stratification
- Compares Logistic Regression and Naive Bayes
- Evaluation with accuracy, F1-score, classification report and confusion matrix
- Saves the best model and predicts sentiment of new reviews
- Unit tests

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Joblib

## Project Structure
```
amazon-sentiment-analysis/
├── sentiment/
│   ├── generate_data.py   # sample dataset generator
│   ├── preprocess.py      # text cleaning and loading
│   ├── train.py           # models and training
│   ├── evaluate.py        # metrics and plots
│   └── predict.py         # inference on new reviews
├── tests/test_sentiment.py
├── outputs/               # charts and report
└── main.py
```

## How to Run
```
git clone https://github.com/nabila-ambreen/amazon-sentiment-analysis.git
cd amazon-sentiment-analysis
pip install -r requirements.txt
python main.py
```
To use a real dataset, save it as `data/reviews.csv` with columns `review` and `sentiment` (1 = positive, 0 = negative).

## Run Tests
```
python -m unittest discover tests
```

## Results
| Model | Accuracy | F1-score |
|-------|----------|----------|
| Logistic Regression | (add) | (add) |
| Naive Bayes | (add) | (add) |

![Model Comparison](outputs/model_comparison.png)
![Confusion Matrix](outputs/confusion_matrix.png)

## Sample Predictions
(paste the prediction lines from your terminal)

## Note
The included dataset is synthetic, generated for demonstration, so scores are higher than on real-world reviews.

## Future Improvements
- Train on a real Amazon reviews dataset
- Add neutral (3-class) sentiment
- Build a simple web app for live predictions

## Author
Nabila Ambreen