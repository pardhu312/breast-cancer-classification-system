from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
import matplotlib.pyplot as plt
import numpy as np
import joblib
from pathlib import Path
import pandas as pd
from sklearn.base import clone
from .config import TARGET_COLUMN
from .validate_data import load_dataset, validate_dataframe
from .training import build_training_pipeline
from .evaluation import (
    calculate_accuracy,
    calculate_precision,
    calculate_recall,
    calculate_f1,
    calculate_confusion_matrix,
    calculate_roc_auc,
    calculate_classification_report,
    calculate_cross_validation,
    calculate_brier_score,
    calculate_calibration_curve,
    generate_oof_probabilities,
    tune_threshold,
    select_best_threshold,
    evaluate_threshold
)
from .calibration import build_calibrated_model
from .diagnostics import calculate_vif

def prepare_data():
    df = load_dataset()

    validate_dataframe(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return X, y

def split_data(X, y):
    X_train, X_test, y_train, y_test =train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

def train_model(X_train,y_train):
    pipeline = build_training_pipeline()

    pipeline.fit(X_train,y_train)

    return pipeline

def train_calibrated_model(X_train, y_train):
    calibrated_model = build_calibrated_model()

    calibrated_model.fit(X_train, y_train)

    return calibrated_model

def optimize_model_threshold(X_train, y_train):

    calibrated_estimator = build_calibrated_model()

    oof_probabilities = generate_oof_probabilities(
        calibrated_estimator,
        X_train,
        y_train,
        cv=5
    )

    thresholds = np.arange(0.20, 0.91, 0.01)

    threshold_results = tune_threshold(
        y_train,
        oof_probabilities,
        thresholds
    )

    best_threshold = select_best_threshold(
        threshold_results,
        min_precision=0.93
    )
    print("\nThreshold Comparison (OOF Predictions)")
    print("--------------------------------------")

    for result in threshold_results:
        print(
            f"Threshold: {result['threshold']:.2f} | "
            f"Recall: {result['recall']:.4f} | "
            f"Precision: {result['precision']:.4f}"
        )

    print("\nBest Threshold Selection")
    print("------------------------")
    print(f"Best Threshold: {best_threshold['threshold']:.2f}")
    print(f"Malignant Recall: {best_threshold['recall']:.4f}")
    print(f"Malignant Precision: {best_threshold['precision']:.4f}")
    print(f"F1 Score: {best_threshold['f1']:.4f}")    

    return best_threshold

def select_threshold_from_training_data(
    estimator,
    X_train,
    y_train,
    thresholds,
    min_precision=0.93,
    cv=5
):
    oof_probabilities = generate_oof_probabilities(
        estimator,
        X_train,
        y_train,
        cv=cv
    )

    threshold_results = tune_threshold(
        y_train,
        oof_probabilities,
        thresholds
    )

    best_threshold = select_best_threshold(
        threshold_results,
        min_precision=min_precision
    )

    return best_threshold
def evaluate_threshold_stability(
    estimator,
    X,
    y,
    thresholds,
    min_precision=0.93,
    n_splits=5,
    n_repeats=2
):
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=42
    )

    results = []

    for fold_number, (train_indices, validation_indices) in enumerate(
        cv.split(X, y), start=1
    ):

        X_outer_train = X.iloc[train_indices]
        X_outer_validation = X.iloc[validation_indices]

        y_outer_train = y.iloc[train_indices]
        y_outer_validation = y.iloc[validation_indices]

        best_threshold = select_threshold_from_training_data(
            estimator,
            X_outer_train,
            y_outer_train,
            thresholds,
            min_precision=min_precision,
            cv=5
        )

        fold_model = clone(estimator)
        fold_model.fit(X_outer_train, y_outer_train)

        y_prob = fold_model.predict_proba(
            X_outer_validation
        )[:, 0]

        outer_results = evaluate_threshold(
            y_outer_validation,
            y_prob,
            best_threshold["threshold"]
        )

        results.append({
            "fold": fold_number,
            "selected_threshold": best_threshold["threshold"],
            "selection_precision": best_threshold["precision"],
            "selection_recall": best_threshold["recall"],
            "outer_precision": outer_results["precision"],
            "outer_recall": outer_results["recall"],
            "outer_f1": outer_results["f1"],
            "outer_confusion_matrix": outer_results["confusion_matrix"]
        })

    return results

def summarize_threshold_stability(results):

    thresholds = [
        result["selected_threshold"]
        for result in results
    ]

    precisions = [
        result["outer_precision"]
        for result in results
    ]

    recalls = [
        result["outer_recall"]
        for result in results
    ]

    print("\nThreshold Stability Summary")
    print("=" * 45)

    print(f"Mean Threshold: {np.mean(thresholds):.4f}")
    print(f"Threshold Std:  {np.std(thresholds):.4f}")

    print(f"Mean Precision: {np.mean(precisions):.4f}")
    print(f"Mean Recall:    {np.mean(recalls):.4f}")

    successful_folds = sum(
        precision >= 0.93
        for precision in precisions
    )

    print(
        f"Precision Requirement Satisfied: "
        f"{successful_folds}/{len(results)} folds"
    )

    total_fp = 0
    total_fn = 0

    for result in results:
        conf_matrix = result["outer_confusion_matrix"]

        total_fn += conf_matrix[0, 1]
        total_fp += conf_matrix[1, 0]

    print(f"Total False Negatives: {total_fn}")
    print(f"Total False Positives: {total_fp}")

    print("\nFold-wise Error Analysis")
    print("-" * 40)

    for result in results:
        cm = result["outer_confusion_matrix"]

        false_negatives = cm[0, 1]
        false_positives = cm[1, 0]

        print(
            f"Fold {result['fold']}: "
            f"FN={false_negatives}, "
            f"FP={false_positives}"
        )


def evaluate_model(model, X_test, y_test, model_name):

    # Generate predictions
    y_pred = model.predict(X_test)

    # Generate malignant probabilities
    y_prob = model.predict_proba(X_test)[:, 0]

    # Calculate classification metrics
    accuracy = calculate_accuracy(y_test, y_pred)
    precision = calculate_precision(y_test, y_pred)
    recall = calculate_recall(y_test, y_pred)
    f1 = calculate_f1(y_test, y_pred)
    conf_matrix = calculate_confusion_matrix(y_test, y_pred)

    # Calculate probability metrics
    roc_auc = calculate_roc_auc(y_test, y_prob)
    brier_score = calculate_brier_score(y_test, y_prob)

    # Calculate calibration curve
    fraction_of_positives, mean_predicted_value = (
        calculate_calibration_curve(y_test, y_prob, n_bins=5)
    )

    # Classification report
    classification_results = calculate_classification_report(
        y_test, y_pred
    )

    # Display results
    print(f"\n{model_name} Evaluation Results")
    print("-" * 40)

    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1-score:    {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"Brier Score: {brier_score:.4f}")

    print("\nConfusion Matrix:")
    print(conf_matrix)

    print("\nClassification Report:")
    print(classification_results)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "brier_score": brier_score,
        "y_prob": y_prob,
        "fraction_of_positives": fraction_of_positives,
        "mean_predicted_value": mean_predicted_value
    }

def evaluate_model_with_threshold(model, X_test, y_test, threshold):
    y_prob = model.predict_proba(X_test)[:, 0]

    y_pred = np.where(y_prob >= threshold, 0, 1)

    accuracy = calculate_accuracy(y_test, y_pred)
    precision = calculate_precision(y_test, y_pred)
    recall = calculate_recall(y_test, y_pred)
    f1 = calculate_f1(y_test, y_pred)

    conf_matrix = calculate_confusion_matrix(y_test, y_pred)
    roc_auc = calculate_roc_auc(y_test, y_prob)
    brier_score = calculate_brier_score(y_test, y_prob)

    print("\nCalibrated Model — Optimized Threshold")
    print("--------------------------------------")
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Brier Score: {brier_score:.4f}")
    print("Confusion Matrix:")
    print(conf_matrix)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "brier_score": brier_score,
        "y_prob": y_prob,
        "y_pred": y_pred,
        "confusion_matrix": conf_matrix
    }

def analyze_probability_distribution(
    calibrated_model,
    X_test,
    y_test
):

    malignant_probabilities = (
        calibrated_model.predict_proba(X_test)[:, 0]
    )

    malignant_actual = y_test == 0
    benign_actual = y_test == 1

    print("\nProbability Distribution")
    print("------------------------")

    print(
        "Actual malignant:",
        np.round(
            np.percentile(
                malignant_probabilities[malignant_actual],
                [0, 25, 50, 75, 100]
            ),
            4
        )
    )

    print(
        "Actual benign:",
        np.round(
            np.percentile(
                malignant_probabilities[benign_actual],
                [0, 25, 50, 75, 100]
            ),
            4
        )
    )


def analyze_probability_overlap(
    calibrated_model,
    X_test,
    y_test,
    threshold=0.25
):

    malignant_probabilities = (
        calibrated_model.predict_proba(X_test)[:, 0]
    )

    overlap_malignant = malignant_probabilities[
        (np.asarray(y_test) == 0) &
        (malignant_probabilities < threshold)
    ]

    overlap_benign = malignant_probabilities[
        (np.asarray(y_test) == 1) &
        (malignant_probabilities >= threshold)
    ]

    print("\nProbability Overlap Analysis")
    print("----------------------------")

    print(
        "Malignant samples below threshold:",
        len(overlap_malignant)
    )

    print(
        "Benign samples above threshold:",
        len(overlap_benign)
    )

    print(
        "Malignant probabilities below threshold:",
        np.round(overlap_malignant, 4)
    )

    print(
        "Benign probabilities above threshold:",
        np.round(overlap_benign, 4)
    )

def analyze_false_positives(
    calibrated_model,
    X_test,
    y_test,
    threshold=0.33
):

    malignant_probabilities = (
        calibrated_model.predict_proba(X_test)[:, 0]
    )

    y_pred = np.where(
        malignant_probabilities >= threshold,
        0,
        1
    )

    fp_mask = (
        (np.asarray(y_test) == 1) &
        (y_pred == 0)
    )

    false_positives = X_test.loc[fp_mask].copy()

    false_positives.insert(
        0,
        "malignant_probability",
        malignant_probabilities[fp_mask]
    )

    print("\nFalse Positive Analysis")
    print("-----------------------")

    print(
        "Number of false positives:",
        len(false_positives)
    )

    print(
        false_positives[
            ["malignant_probability"]
        ].sort_values(
            by="malignant_probability",
            ascending=False
        )
    )

    return false_positives,y_pred

def compare_false_positives_and_true_negatives(
    X_train,
    X_test,
    y_test,
    false_positives,
    y_pred
):

    tn_mask = (
        (np.asarray(y_test) == 1) &
        (y_pred == 1)
    )

    true_negatives = X_test.loc[tn_mask]

    # Use training data statistics to standardize feature differences
    train_mean = X_train.mean()
    train_std = X_train.std().replace(0, np.nan)

    fp_z = (
        false_positives[X_train.columns] - train_mean
    ) / train_std

    tn_z = (
        true_negatives - train_mean
    ) / train_std

    feature_comparison = pd.DataFrame({
        "FP_mean": fp_z.mean(),
        "TN_mean": tn_z.mean()
    })

    feature_comparison["Difference"] = (
        feature_comparison["FP_mean"] -
        feature_comparison["TN_mean"]
    )

    feature_comparison["Absolute_Difference"] = (
        feature_comparison["Difference"].abs()
    )

    print("\nFalse Positive vs True Negative Feature Analysis")
    print("------------------------------------------------")

    print(
        feature_comparison.sort_values(
            by="Absolute_Difference",
            ascending=False
        ).head(10)
    )

    return feature_comparison

def analyze_feature_correlations(
    X_train,
    features
):

    correlation_matrix = X_train[features].corr()

    print("\nFeature Correlation Matrix")
    print("--------------------------")

    print(correlation_matrix.round(2))

    return correlation_matrix

def save_models(pipeline, calibrated_model):

    models_directory = Path("models")
    models_directory.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pipeline,
        models_directory / "logistic_regression.joblib"
    )

    joblib.dump(
        calibrated_model,
        models_directory / "calibrated_model.joblib"
    )

    print("\nModels saved successfully!")

def main():


    X, y = prepare_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    top_features = [
        "worst concave points",
        "mean radius",
        "mean perimeter",
        "worst perimeter",
        "worst radius",
        "mean area",
        "worst compactness",
        "mean compactness",
        "worst area",
        "mean concave points"
    ]

    vif_results = calculate_vif(
        X_train,
        features=top_features
    )

    print("\nVariance Inflation Factor Analysis")
    print("----------------------------------")
    print(vif_results.to_string(index=False))



    cv_results = calculate_cross_validation(
        build_training_pipeline(),
        X_train,
        y_train,
        cv=5
    )

    thresholds = np.arange(0.20, 0.91, 0.01)

    stability_results = evaluate_threshold_stability(
        estimator=build_calibrated_model(),
        X=X_train,
        y=y_train,
        thresholds=thresholds,
        min_precision=0.93,
        n_splits=5,
        n_repeats=2
    )

    print("\nNested Cross-Validation Results")
    print("=" * 50)

    for result in stability_results:

        print(
            f"Fold: {result['fold']} | "
            f"Threshold: {result['selected_threshold']:.2f} | "
            f"Precision: {result['outer_precision']:.4f} | "
            f"Recall: {result['outer_recall']:.4f} | "
            f"F1: {result['outer_f1']:.4f}"
        )

    summarize_threshold_stability(stability_results)

    pipeline = train_model(
        X_train,
        y_train
    )

    calibrated_model = train_calibrated_model(
        X_train,
        y_train
    )

    save_models(
    pipeline,
    calibrated_model
    )


    best_threshold = optimize_model_threshold(
        X_train,
        y_train
    )

    print("\nThreshold Optimization")
    print("----------------------")

    print(
        f"Best Threshold: "
        f"{best_threshold['threshold']:.2f}"
    )

    print(
        f"Malignant Recall: "
        f"{best_threshold['recall']:.4f}"
    )

    print(
        f"Malignant Precision: "
        f"{best_threshold['precision']:.4f}"
    )

    print("\nModel training completed successfully!")

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))



    original_results = evaluate_model(
        pipeline,
        X_test,
        y_test,
        "Original Logistic Regression"
    )

    calibrated_results = evaluate_model(
        calibrated_model,
        X_test,
        y_test,
        "Sigmoid Calibrated Model"
    )


    evaluate_model_with_threshold(
        calibrated_model,
        X_test,
        y_test,
        threshold=best_threshold["threshold"]
    )


    print("\nModel Comparison")
    print("=" * 55)

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "brier_score"
    ]

    print(
        f"{'Metric':<15}"
        f"{'Original':<15}"
        f"{'Calibrated':<15}"
    )

    for metric in metrics:

        print(
            f"{metric:<15}"
            f"{original_results[metric]:<15.4f}"
            f"{calibrated_results[metric]:<15.4f}"
        )


    print("\nOriginal Model Cross-Validation Results")
    print("---------------------------------------")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]:

        scores = cv_results[f"test_{metric}"]

        print(f"{metric}:")
        print(f"  Mean: {scores.mean():.4f}")
        print(f"  Std:  {scores.std():.4f}")


    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    plt.plot(
        original_results["mean_predicted_value"],
        original_results["fraction_of_positives"],
        marker="o",
        label="Original Model"
    )

    plt.plot(
        calibrated_results["mean_predicted_value"],
        calibrated_results["fraction_of_positives"],
        marker="s",
        label="Sigmoid Calibrated Model"
    )

    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positive Cases")
    plt.title("Original vs Calibrated Model")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "reports/figures/model_calibration_comparison.png"
    )

    plt.show()

    overlap_threshold = 0.25
    analyze_probability_distribution(
        calibrated_model,
        X_test,
        y_test
    )
    analyze_probability_overlap(
        calibrated_model,
        X_test,
        y_test,
        threshold=overlap_threshold
    )
    comparison_threshold = 0.33
    false_positives, y_pred = analyze_false_positives(
        calibrated_model,
        X_test,
        y_test,
        threshold=comparison_threshold
    )

    compare_false_positives_and_true_negatives(
        X_train,
        X_test,
        y_test,
        false_positives,
        y_pred
    )


    analyze_feature_correlations(
        X_train,
        features=top_features
    )



if __name__ == "__main__":
    main()

   