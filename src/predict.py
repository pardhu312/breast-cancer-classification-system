import joblib
import pandas as pd
from pathlib import Path
from .config import EXPECTED_FEATURES
import numpy as np

def validate_prediction_input(X):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("Input dataset cannot be empty.")

    missing_features = set(EXPECTED_FEATURES) - set(X.columns)

    unexpected_features = set(X.columns) - set(EXPECTED_FEATURES)

    if missing_features:
        raise ValueError(
            f"Missing features: {sorted(missing_features)}"
        )

    if unexpected_features:
        raise ValueError(
            f"Unexpected features: {sorted(unexpected_features)}"
        )

    if not X.columns.tolist() == EXPECTED_FEATURES:
        raise ValueError(
            "Feature columns are not in the expected order."
        )

    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
        raise TypeError("All features must contain numeric values.")

    if X.isnull().any().any():
        raise ValueError("Input contains missing values.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Input contains infinite or invalid values.")

    return X


def predict_probabilities(X, calibrated=True):

    X = validate_prediction_input(X)

    model = load_model(calibrated=calibrated)

    probabilities = model.predict_proba(X)

    results = pd.DataFrame({
        "malignant_probability": probabilities[:, 0],
        "benign_probability": probabilities[:, 1]
    })

    return results

def predict_classes(X, threshold=0.25, calibrated=True):

    # Validate threshold
    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    results = predict_probabilities(
        X,
        calibrated=calibrated
    )

    # Malignant = 0, Benign = 1
    results["predicted_class"] = (
        ~(results["malignant_probability"] >= threshold)
    ).astype(int)

    results["predicted_label"] = (
        results["predicted_class"]
        .map({
            0: "Malignant",
            1: "Benign"
        })
    )

    return results


def load_model(calibrated=True):

    models_directory = (
        Path(__file__).resolve().parent.parent / "models"
    )
    if calibrated:
        model_path = models_directory / "calibrated_model.joblib"
    else:
        model_path = models_directory / "logistic_regression.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    return joblib.load(model_path)