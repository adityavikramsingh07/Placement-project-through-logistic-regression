"""Predict campus placement from CGPA and IQ with logistic regression."""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data" / "placement.csv"
FEATURES = ["cgpa", "iq"]


def load() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA)
    return df[FEATURES], df["placement"]


def build():
    # The scaler sits inside the pipeline, so it only ever learns from training rows
    return make_pipeline(StandardScaler(), LogisticRegression())


def accuracy(features: list[str] = FEATURES) -> tuple[float, float]:
    """Mean accuracy and spread. One split of 100 rows is too noisy, so this averages 10 folds, 20 times."""
    x, y = load()
    folds = RepeatedStratifiedKFold(n_splits=10, n_repeats=20, random_state=42)
    scores = cross_val_score(build(), x[features], y, cv=folds)
    return float(scores.mean()), float(scores.std())


def train():
    x, y = load()
    return build().fit(x, y)


def chance_of_placement(model, cgpa: float, iq: float) -> float:
    return float(model.predict_proba(pd.DataFrame([[cgpa, iq]], columns=FEATURES))[0, 1])
