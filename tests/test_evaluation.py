from pathlib import Path
import pytest
import numpy as np
from sklearn.datasets import make_classification


from src.evaluation import (calculate_accuracy, calculate_precision,
                        calculate_recall, calculate_confusion_matrix,
                        calculate_f1, calculate_roc_auc,
                        calculate_classification_report,calculate_cross_validation,
                        calculate_brier_score,calculate_calibration_curve,
                        evaluate_threshold,tune_threshold,
                        select_best_threshold,generate_oof_probabilities)
from src.training import build_training_pipeline
def test_calculate_accuracy():
    y_true = [0, 1, 1, 0, 1]
    y_pred = [0, 1, 0, 0, 1]

    result = calculate_accuracy(y_true, y_pred)

    assert result == 0.8

def test_calculate_precision():
    y_true = [0, 0, 1, 1, 0]
    y_pred = [0, 1, 0, 1, 0]

    result = calculate_precision(y_true, y_pred)

    assert result == 2 / 3

def test_calculate_recall():
    y_true = [0, 0, 1, 1, 0]
    y_pred = [0, 1, 0, 1, 0]

    result = calculate_recall(y_true, y_pred)

    assert result == 2 / 3


def test_calculate_f1():
    y_true = [0, 0, 1, 1, 0]
    y_pred = [0, 1, 0, 1, 0]

    result = calculate_f1(y_true, y_pred)

    assert result == 2 / 3

def test_calculate_confusion_matrix():
    y_true = [0, 0, 1, 1, 0]
    y_pred = [0, 1, 0, 1, 0]

    result = calculate_confusion_matrix(y_true, y_pred)

    expected = [
        [2, 1],
        [1, 1]
    ]

    assert result.tolist() == expected    

def test_calculate_recall_when_no_positive_predictions():
    y_true = [0, 0, 0, 1, 1]
    y_pred = [1, 1, 1, 1, 1]

    result = calculate_recall(y_true, y_pred)

    assert result == 0.0    


def test_calculate_precision_when_no_positive_predictions():
    y_true = [0, 0, 0, 1, 1]
    y_pred = [1, 1, 1, 1, 1]

    result = calculate_precision(y_true, y_pred)

    assert result == 0.0    

def test_calculate_f1_when_no_positive_predictions():
    y_true = [0, 0, 0, 1, 1]
    y_pred = [1, 1, 1, 1, 1]

    result = calculate_f1(y_true, y_pred)

    assert result == 0.0    

def test_calculate_roc_auc():
    y_true = [0, 0, 1, 1]
    y_prob = [0.9, 0.8, 0.3, 0.2]

    result = calculate_roc_auc(y_true, y_prob)

    assert result == 1.0    

def test_calculate_roc_auc_with_imperfect_predictions():
    y_true = [0, 0, 1, 1]
    y_prob = [0.9, 0.3, 0.8, 0.2]

    result = calculate_roc_auc(y_true, y_prob)

    assert result == 0.75    

def test_calculate_classification_report():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]

    result = calculate_classification_report(y_true, y_pred)

    assert "malignant" in result
    assert "benign" in result
    assert "accuracy" in result
    assert "macro avg" in result
    assert "weighted avg" in result    

def test_calculate_cross_validation():
    X, y = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        random_state=42
    )

    pipeline = build_training_pipeline()

    results = calculate_cross_validation(
        pipeline,
        X,
        y,
        cv=5
    )

    expected_metrics = [
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc"
    ]

    for metric in expected_metrics:
        assert metric in results
        assert len(results[metric]) == 5    

def test_calculate_brier_score():
    y_true = [0, 1, 0, 1]
    y_prob = [0.9, 0.1, 0.8, 0.2]

    result = calculate_brier_score(y_true, y_prob)

    assert np.isclose(result, 0.025)        

def test_calculate_calibration_curve():
    y_true = [0, 1, 0, 1, 0, 1, 0, 1]
    y_prob = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4]

    fraction_of_positives, mean_predicted_value = (
        calculate_calibration_curve(y_true, y_prob, n_bins=5)
    )

    assert len(fraction_of_positives) > 0
    assert len(fraction_of_positives) == len(mean_predicted_value)
    assert len(fraction_of_positives) <= 5

    assert all(0 <= value <= 1 for value in fraction_of_positives)
    assert all(0 <= value <= 1 for value in mean_predicted_value)    

def test_evaluate_threshold():

    y_true = [0, 0, 1, 1]
    y_prob = [0.9, 0.7, 0.3, 0.1]

    result = evaluate_threshold(
        y_true,
        y_prob,
        threshold=0.5
    )

    assert result["recall"] == 1.0
    assert result["precision"] == 1.0
    assert result["f1"] == 1.0    

def test_tune_threshold():

    y_true = [0, 0, 1, 1]
    y_prob = [0.9, 0.7, 0.3, 0.1]

    thresholds = [0.5, 0.8, 0.95]

    results = tune_threshold(
        y_true,
        y_prob,
        thresholds
    )

    assert len(results) == 3

    assert results[0]["threshold"] == 0.5
    assert results[1]["threshold"] == 0.8
    assert results[2]["threshold"] == 0.95


def test_select_best_threshold():

    results = [
        {
            "threshold": 0.5,
            "recall": 0.95,
            "precision": 0.98
        },
        {
            "threshold": 0.4,
            "recall": 0.97,
            "precision": 0.95
        },
        {
            "threshold": 0.3,
            "recall": 0.99,
            "precision": 0.91
        },
        {
            "threshold": 0.2,
            "recall": 1.0,
            "precision": 0.65
        }
    ]

    best_result = select_best_threshold(
        results,
        min_precision=0.90
    )

    assert best_result["threshold"] == 0.3
    assert best_result["recall"] == 0.99
    assert best_result["precision"] == 0.91        

def test_select_best_threshold_no_valid_threshold():

    results = [
        {"threshold": 0.5, "recall": 0.95, "precision": 0.80},
        {"threshold": 0.4, "recall": 0.98, "precision": 0.85}
    ]

    with pytest.raises(ValueError):
        select_best_threshold(
            results,
            min_precision=0.90
        )

def test_select_best_threshold_prefers_higher_precision():
    results = [
        {"threshold": 0.20, "recall": 0.98, "precision": 0.90},
        {"threshold": 0.25, "recall": 0.98, "precision": 0.93},
        {"threshold": 0.30, "recall": 0.97, "precision": 0.95}
    ]

    best_result = select_best_threshold(
        results,
        min_precision=0.90
    )

    assert best_result["threshold"] == 0.25

def test_generate_oof_probabilities():
    X, y = make_classification(
        n_samples=100,
        n_features=10,
        n_informative=5,
        random_state=42
    )

    model = build_training_pipeline()

    probabilities = generate_oof_probabilities(
        model, X, y, cv=5
    )

    assert len(probabilities) == len(y)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert np.all(np.isfinite(probabilities))            