"""Generates a sample Amazon-style review dataset."""

import os

import numpy as np
import pandas as pd

POSITIVE = [
    "Absolutely love this {p}, works perfectly",
    "Great quality {p}, totally worth the price",
    "Excellent {p}, fast delivery and well packed",
    "Very happy with this {p}, highly recommend",
    "Amazing {p}, exceeded my expectations",
    "Good value {p}, does exactly what it should",
    "Fantastic {p}, easy to use and durable",
    "Best {p} I have bought, five stars",
]
NEGATIVE = [
    "Terrible {p}, stopped working after two days",
    "Very poor quality {p}, complete waste of money",
    "Disappointed with this {p}, not as described",
    "Worst {p} ever, broke on the first use",
    "Do not buy this {p}, cheap and flimsy",
    "Awful {p}, late delivery and damaged box",
    "Not worth it, the {p} is slow and unreliable",
    "Bad {p}, returned it immediately",
]
PRODUCTS = ["phone", "charger", "headphones", "laptop bag", "keyboard",
            "mouse", "speaker", "watch", "camera", "tablet"]
EXTRAS = ["", "", "Would buy again.", "Honestly.", "Just my opinion.", "Overall."]


def generate(path: str = "data/reviews.csv", n: int = 1500, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        label = int(rng.integers(0, 2))
        template = rng.choice(POSITIVE if label else NEGATIVE)
        text = template.format(p=rng.choice(PRODUCTS)) + " " + rng.choice(EXTRAS)
        rows.append({"review": text.strip(), "sentiment": label})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Generated {n} sample reviews at {path}")