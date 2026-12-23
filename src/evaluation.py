from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    classification_report,
    make_scorer,
    brier_score_loss)
from sklearn.model_selection import (cross_validate ,
                                    cross_val_predict, 
                                    StratifiedKFold)
import numpy as np
from sklearn.calibration import calibration_curve
def calculate_accuracy(y_true, y_pred):
    """Calculate overall classification accuracy."""
    return accuracy_score(y_true, y_pred)


def calculate_precision(y_true, y_pred):
    """Calculate precision for the malignant class (0)."""
    return precision_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )


def calculate_recall(y_true, y_pred):
    """Calculate recall for the malignant class (0)."""
    return recall_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )


def calculate_f1(y_true, y_pred):
    """Calculate F1-score for the malignant class (0)."""
    return f1_score(
        y_true,
        y_pred,
        pos_label=0,
        zero_division=0
    )


def calculate_confusion_matrix(y_true, y_pred):
    """Return confusion matrix with labels ordered as [0, 1]."""
    return confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

def calculate_roc_auc(y_true, y_prob):
    y_true_binary = np.asarray(y_true) ==0
    return roc_auc_score(
        y_true_binary,
        y_prob
    )

def calculate_classification_report(y_true, y_pred):
    """Generate a classification report for both classes."""
    return classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["malignant", "benign"],
        zero_division=0
    )

def malignant_roc_auc_scorer(estimator, X, y):
    y_prob = estimator.predict_proba(X)[:, 0]
    y_true_binary = np.asarray(y) == 0

    return roc_auc_score(y_true_binary, y_prob)

def calculate_cross_validation(estimator, X, y, cv=5):

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            pos_label=0,
            zero_division=0
        ),
        "recall": make_scorer(
            recall_score,
            pos_label=0,
            zero_division=0
        ),
        "f1": make_scorer(
            f1_score,
            pos_label=0,
            zero_division=0
        ),
        "roc_auc": malignant_roc_auc_scorer
    }

    results = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False
    )

    return results

def calculate_brier_score(y_true, y_prob):
    """Calculate Brier Score for the malignant class (0)."""
    y_true_binary = np.asarray(y_true) == 0

    return brier_score_loss(y_true_binary, y_prob)

def calculate_calibration_curve(y_true, y_prob, n_bins=5):
    """Calculate calibration curve values for the malignant class (0)."""

    y_true_binary = (np.asarray(y_true) == 0).astype(int)

    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true_binary,
        y_prob,
        n_bins=n_bins,
        strategy="uniform"
    )

    return fraction_of_positives, mean_predicted_value

def evaluate_threshold(y_true, y_prob, threshold):
    y_prob = np.asarray(y_prob)
    y_pred = np.where(y_prob >= threshold, 0, 1)

    recall = calculate_recall(y_true, y_pred)
    precision = calculate_precision(y_true, y_pred)
    f1 = calculate_f1(y_true, y_pred)

    conf_matrix = calculate_confusion_matrix(y_true, y_pred)

    return {
        "threshold": threshold,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "confusion_matrix": conf_matrix
    }

def tune_threshold(y_true, y_prob, thresholds):

    results = []

    for threshold in thresholds:

        result = evaluate_threshold(
            y_true,
            y_prob,
            threshold
        )

        results.append(result)

    return results

def select_best_threshold(results, min_precision):

    valid_results = [
        result for result in results
        if result["precision"] >= min_precision
    ]

    if not valid_results:
        raise ValueError(
            "No threshold satisfies the minimum precision requirement."
        )

    best_result = max(
    valid_results,
    key=lambda result: (
        result["recall"],
        result["precision"]
    )
    )

    return best_result



def generate_oof_probabilities(estimator, X, y, cv=5):

    cv_strategy = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=42
    )

    oof_probabilities = cross_val_predict(
        estimator,
        X,
        y,
        cv=cv_strategy,
        method="predict_proba"
    )

    return oof_probabilities[:, 0]
