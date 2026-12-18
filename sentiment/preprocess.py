"""Text cleaning and data loading."""

import re

import pandas as pd


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)          # remove HTML tags
    text = re.sub(r"http\S+", " ", text)        # remove links
    text = re.sub(r"[^a-z\s]", " ", text)       # keep letters only
    return re.sub(r"\s+", " ", text).strip()    # collapse spaces


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["review", "sentiment"]).drop_duplicates()
    df["clean_review"] = df["review"].apply(clean_text)
    df = df[df["clean_review"].str.len() > 0]
    df["sentiment"] = df["sentiment"].astype(int)
    return df.reset_index(drop=True)