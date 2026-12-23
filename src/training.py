from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocessing import build_preprocessor


def build_model():

    return LogisticRegression(
        C=0.1,
        solver="liblinear",
        max_iter=1000,
        random_state=42
    )


def build_training_pipeline():

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", build_model())
    ])