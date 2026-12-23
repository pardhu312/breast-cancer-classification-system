import pandas as pd
import pytest

from src.predict import (
    predict_classes,
    validate_prediction_input
)

from src.config import EXPECTED_FEATURES

def test_prediction_threshold_logic(monkeypatch):

    probabilities = pd.DataFrame({
        "malignant_probability": [0.90, 0.20, 0.25],
        "benign_probability": [0.10, 0.80, 0.75]
    })

    monkeypatch.setattr(
        "src.predict.predict_probabilities",
        lambda X, calibrated=True: probabilities
    )

    X = pd.DataFrame({"feature": [1, 2, 3]})

    results = predict_classes(X, threshold=0.25)

    assert results["predicted_class"].tolist() == [0, 1, 0]

    assert results["predicted_label"].tolist() == [
        "Malignant",
        "Benign",
        "Malignant"
    ]

def test_valid_prediction_input():

    X = pd.DataFrame(
        [[1.0] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES
    )

    result = validate_prediction_input(X)

    pd.testing.assert_frame_equal(result, X)    

def test_missing_prediction_features():

    X = pd.DataFrame(
        [[1.0] * (len(EXPECTED_FEATURES) - 1)],
        columns=EXPECTED_FEATURES[:-1]
    )

    with pytest.raises(ValueError, match="Missing features"):
        validate_prediction_input(X)

def test_unexpected_prediction_features():

    X = pd.DataFrame(
        [[1.0] * (len(EXPECTED_FEATURES) + 1)],
        columns=EXPECTED_FEATURES + ["unexpected_feature"]
    )

    with pytest.raises(ValueError, match="Unexpected features"):
        validate_prediction_input(X)


def test_incorrect_prediction_feature_order():

    reversed_features = EXPECTED_FEATURES[::-1]

    X = pd.DataFrame(
        [[1.0] * len(reversed_features)],
        columns=reversed_features
    )

    with pytest.raises(ValueError, match="expected order"):
        validate_prediction_input(X)

def test_non_numeric_prediction_input():

    X = pd.DataFrame(
        [[1.0] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES
    )

    X["mean radius"] = "invalid"

    with pytest.raises(TypeError, match="numeric"):
        validate_prediction_input(X)

def test_missing_prediction_values():

    X = pd.DataFrame(
        [[1.0] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES
    )

    X.loc[0, "mean radius"] = float("nan")

    with pytest.raises(ValueError, match="missing values"):
        validate_prediction_input(X) 

def test_infinite_prediction_values():

    X = pd.DataFrame(
        [[1.0] * len(EXPECTED_FEATURES)],
        columns=EXPECTED_FEATURES
    )

    X.loc[0, "mean radius"] = float("inf")

    with pytest.raises(ValueError, match="infinite"):
        validate_prediction_input(X)   

def test_empty_prediction_input():

    X = pd.DataFrame(columns=EXPECTED_FEATURES)

    with pytest.raises(ValueError, match="cannot be empty"):
        validate_prediction_input(X)        

def test_invalid_prediction_input_type():

    X = [[1.0] * len(EXPECTED_FEATURES)]

    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_prediction_input(X)

        