# Machine Learning Evaluation Report

## 1. Project Overview

This report documents the experimental evaluation of a binary classification system developed using the Wisconsin Breast Cancer Diagnostic dataset.

The project focuses on:

- Reliable data validation.
- Consistent preprocessing.
- Logistic Regression classification.
- Probability calibration.
- Classification threshold optimization.
- Cross-validation and threshold stability.
- Feature diagnostics.

The primary objective is to investigate reliability-oriented machine learning engineering practices rather than optimizing classification accuracy alone.

---

## 2. Dataset Description

**Dataset:** Wisconsin Breast Cancer Diagnostic Dataset

| Property | Value |
|---|---:|
| Total samples | 569 |
| Numerical features | 30 |
| Target classes | 2 |
| Training samples | 455 |
| Test samples | 114 |

Target encoding:

- `0`: Malignant
- `1`: Benign

Malignant classification is treated as the positive class during threshold analysis because identifying malignant cases is the primary focus of the experiments.

---

## 3. Data Validation

The dataset passed the implemented validation checks:

- Schema validation.
- Missing-value detection.
- Duplicate detection.
- Numeric validity checks.
- Target-label validation.
- Dataset shape validation.

All validation checks completed successfully during the latest training run.

---

## 4. Model Architecture

Logistic Regression was selected as the primary classification algorithm.

The training pipeline combines:

1. Numerical preprocessing.
2. Standard scaling.
3. Logistic Regression classification.

The classifier uses regularization to control model complexity.

The complete preprocessing and classification pipeline is persisted using Joblib.

A second model uses sigmoid probability calibration through `CalibratedClassifierCV`.

Both calibrated and uncalibrated model artifacts are saved.

---

## 5. Baseline Model Evaluation

The original Logistic Regression model produced the following results:

| Metric | Result |
|---|---:|
| Accuracy | 0.9825 |
| Precision | 0.9762 |
| Recall | 0.9762 |
| F1-score | 0.9762 |
| ROC-AUC | 0.9960 |
| Brier Score | 0.0295 |

### Confusion Matrix

```text
[[41  1]
 [ 1 71]]
```

Under the malignant-positive convention:

- True Positives: 41
- False Negatives: 1
- False Positives: 1
- True Negatives: 71

The model demonstrated strong classification performance on the evaluated test partition.

---

## 6. Probability Calibration

Sigmoid calibration was applied using `CalibratedClassifierCV`.

### Model Comparison

| Metric | Original | Calibrated |
|---|---:|---:|
| Accuracy | 0.9825 | 0.9825 |
| Precision | 0.9762 | 0.9762 |
| Recall | 0.9762 | 0.9762 |
| F1-score | 0.9762 | 0.9762 |
| ROC-AUC | 0.9960 | 0.9960 |
| Brier Score | 0.0295 | 0.0260 |

### Interpretation

The calibrated model retained the same classification metrics and ROC-AUC at the evaluated default classification setting.

However, its Brier score decreased from `0.0295` to `0.0260`.

A lower Brier score indicates improved probability prediction quality under this metric.

This suggests that calibration improved the measured probability quality without changing the reported classification results at the evaluated setting.

---

## 7. Classification Threshold Optimization

The default threshold is not necessarily appropriate when different types of classification errors have different consequences.

This project investigates threshold selection with particular attention to malignant-class recall while maintaining a minimum precision requirement.

### Methodology

Out-of-fold (OOF) predictions were generated using cross-validation.

Each training sample received a probability prediction from a model that did not train on that sample.

Thresholds were evaluated using these OOF probabilities.

The selection procedure prioritized:

1. Satisfying the minimum precision requirement of 0.93.
2. Maximizing malignant-class recall.
3. Using precision as a tie-breaker.

### Selected Threshold

| Metric | OOF Result |
|---|---:|
| Selected threshold | 0.25 |
| Malignant recall | 0.9824 |
| Malignant precision | 0.9330 |
| F1-score | 0.9570 |

The selected threshold was `0.25`.

### Test Partition Evaluation at Threshold 0.25

| Metric | Result |
|---|---:|
| Accuracy | 0.9211 |
| Precision | 0.8367 |
| Recall | 0.9762 |
| F1-score | 0.9011 |
| ROC-AUC | 0.9960 |
| Brier Score | 0.0260 |

Confusion matrix:

```text
[[41  1]
 [ 8 64]]
```

The lower threshold increased the number of predicted malignant cases.

This retained high malignant-class recall but also increased false positives.

Importantly, the OOF precision of `0.9330` did not transfer directly to the test partition, where precision was `0.8367`.

This demonstrates why threshold selection results must be distinguished from subsequent evaluation results.

---

## 8. Nested Cross-Validation and Threshold Stability

Nested cross-validation was used to investigate how consistently threshold selection performs across different data partitions.

The inner validation procedure selected thresholds using the corresponding outer training partition.

The selected thresholds were then evaluated on their respective outer validation partitions.

### Stability Summary

| Metric | Result |
|---|---:|
| Mean threshold | 0.3320 |
| Threshold standard deviation | 0.0560 |
| Mean precision | 0.9451 |
| Mean recall | 0.9706 |
| Folds satisfying precision requirement | 7/10 |
| Total false negatives | 10 |
| Total false positives | 20 |

### Interpretation

The selected thresholds varied across folds.

The mean threshold was approximately `0.3320`, with a standard deviation of `0.0560`.

Seven of the ten outer folds satisfied the minimum precision requirement.

This indicates that threshold selection is sensitive to the particular training and validation partitions.

The results should therefore be interpreted as descriptive evidence of threshold variability, not as a guarantee of future performance.

---

## 9. Cross-Validation Results

The original Logistic Regression pipeline produced the following cross-validation results:

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.9802 | 0.0108 |
| Precision | 0.9829 | 0.0229 |
| Recall | 0.9647 | 0.0288 |
| F1-score | 0.9732 | 0.0147 |
| ROC-AUC | 0.9941 | 0.0093 |

These results indicate consistently strong performance across the evaluated folds.

The standard deviations provide additional information about variation between folds.

---

## 10. Feature Diagnostics

Additional feature analysis was performed to understand relationships between input variables.

### Multicollinearity Analysis

Variance Inflation Factor analysis revealed substantial multicollinearity among several features.

Examples:

| Feature | VIF |
|---|---:|
| Mean perimeter | 2978.28 |
| Mean radius | 2860.41 |
| Worst radius | 403.47 |
| Worst perimeter | 206.74 |
| Mean area | 190.26 |

These large values indicate strong linear relationships among certain features.

### Feature Selection Experiment

Correlation-based feature selection was investigated separately from the final training pipeline.

The reduced-feature experiment did not outperform the baseline model across the evaluated cross-validation metrics.

Consequently, all 30 original features were retained in the final pipeline.

The feature-selection implementation remains available for experimentation but is not part of the final prediction pipeline.

---
## 11. Evaluation Visualizations

### Calibration Curve

The calibration curve compares predicted probabilities with observed outcomes. It helps assess how closely predicted probabilities correspond to actual event frequencies.

![Calibration Curve](figures/calibration_curve.png)

### Feature Selection Stability

This visualization summarizes the stability of the feature-selection experiment across different evaluation runs.

![Feature Selection Stability](figures/feature_selection_stability.png)

### Model Calibration Comparison

This figure compares the probability calibration behaviour of the original and calibrated models.

![Model Calibration Comparison](figures/model_calibration_comparison.png)


## 12. Engineering and Reliability Practices

The project incorporates several software engineering practices:

- Centralized configuration.
- Reusable preprocessing pipelines.
- Input and dataset validation.
- Automated unit testing.
- Model persistence.
- Reusable prediction functions.
- Input feature-schema verification.
- Detection of missing, unexpected and invalid input values.
- Separation of experimental feature selection from the final model.

These practices improve maintainability and help reduce common machine learning implementation errors.

---

## 13. Limitations

Several limitations must be considered when interpreting these results.

1. The dataset is relatively small and comes from a specific diagnostic dataset.
2. The project has not undergone independent clinical validation.
3. Threshold selection involves trade-offs between false positives and false negatives.
4. Test-partition results have been examined during exploratory development and should not be considered a pristine, untouched final evaluation.
5. Cross-validation results depend on the selected partitions and experimental configuration.
6. Probability calibration on this dataset does not establish calibration on external populations.
7. High multicollinearity may affect coefficient interpretation and stability.

The system is intended for educational and machine learning engineering demonstration purposes, not medical diagnosis.

---

## 14. Conclusion

This project demonstrates an engineering-focused approach to binary classification.

Beyond implementing Logistic Regression, it investigates data validation, preprocessing pipelines, probability calibration, threshold optimization, cross-validation, feature diagnostics and automated testing.

The calibration experiment improved the observed Brier score while preserving the reported default classification metrics.

Threshold experiments demonstrated the importance of considering classification objectives beyond accuracy, particularly when false negatives and false positives have different consequences.

Nested cross-validation also revealed variation in selected thresholds across different partitions.

Overall, the project provides practical experience in building, evaluating and maintaining a structured machine learning classification system.