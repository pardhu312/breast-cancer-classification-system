# Breast Cancer Classification System

A production-oriented machine learning classification system built with Python and Scikit-learn, focusing on reliable predictions, data validation, probability calibration, threshold optimization, and software testing.

## Overview

This project implements a binary classification pipeline using the Wisconsin Breast Cancer Diagnostic dataset.

The system is designed to go beyond simply training a classifier. It incorporates structured data validation, preprocessing, model evaluation, probability calibration, threshold analysis, model persistence, and reusable prediction functionality.

**Primary objective:** Explore how reliability-focused engineering practices can improve the development and evaluation of machine learning classification systems.

## Dataset

- **Dataset:** Wisconsin Breast Cancer Diagnostic Dataset
- **Samples:** 569
- **Features:** 30 numerical features
- **Target:** Binary classification
- **Classes:**
  - `0` — Malignant
  - `1` — Benign

The dataset contains measurements computed from digitized images of breast mass samples.

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Statsmodels
- Joblib
- Pytest
## Project Architecture

```text
reliable-classification-system/
│
├── data/
│   ├── raw/
│   │   └── breast_cancer.csv
│   └── README.md
│
├── models/
│   ├── logistic_regression.joblib
│   └── calibrated_model.joblib
│
├── reports/
│   └── figures/
│       ├── calibration_curve.png
│       ├── feature_selection_stability.png
│       └── model_calibration_comparison.png
│
├── src/
│   ├── config.py
│   ├── prepare_data.py
│   ├── validate_data.py
│   ├── preprocessing.py
│   ├── training.py
│   ├── train.py
│   ├── evaluation.py
│   ├── calibration.py
│   ├── diagnostics.py
│   ├── feature_selection.py
│   ├── run_feature_selection.py
│   ├── run_coefficient_stability.py
│   └── predict.py
│
├── tests/
│   ├── test_evaluation.py
│   ├── test_predict.py
│   ├── test_preprocessing.py
│   ├── test_training.py
│   └── test_validation.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Machine Learning Workflow

### 1. Data Preparation and Validation

- Dataset loading and preparation.
- Dataset schema validation.
- Missing-value detection.
- Duplicate detection.
- Numerical-value validation.
- Target-label validation.
- Feature consistency checks.

### 2. Preprocessing

A Scikit-learn preprocessing pipeline is used to maintain consistent transformations.

- Numerical feature preprocessing.
- Standard scaling.
- Pipeline-based preprocessing to reduce data leakage risks.

### 3. Model Training

Logistic Regression is used as the primary classification algorithm.

The training pipeline combines preprocessing and classification into a reusable Scikit-learn pipeline.

### 4. Probability Calibration

Probability calibration is explored using sigmoid calibration through `CalibratedClassifierCV`.

The objective is to improve the reliability of predicted probabilities, not merely classification accuracy.

### 5. Threshold Optimization

The default classification threshold is not necessarily optimal for every application.

This project explores custom threshold selection with particular attention to malignant-class recall while maintaining a minimum precision requirement.

### 6. Model Evaluation

Evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Brier score
- Confusion matrix
- Cross-validation
- Threshold stability analysis

### 7. Model Diagnostics

Additional analysis includes:

- Feature correlation analysis.
- Variance analysis.
- Variance Inflation Factor (VIF).
- Permutation feature importance.
- Coefficient stability.
- Feature-selection experiments.

Feature-selection experiments are kept separate from the final model pipeline.

### 8. Prediction Interface

The prediction module supports:

- Loading saved models.
- Calibrated and uncalibrated predictions.
- Malignant and benign probabilities.
- Custom classification thresholds.
- Feature-schema validation.
- Invalid-input detection.

## Installation

Clone the repository:

```bash
git clone https://github.com/pardhu312/reliable-classification-system.git
cd reliable-classification-system
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Project

The repository includes the prepared dataset at `data/raw/breast_cancer.csv`.

### Train the models

From the project root, run:

```bash
python -m src.train
```

The training process performs data validation, preprocessing, model training, calibration, evaluation and model persistence.

Trained model artifacts are saved in the `models/` directory.

### Prepare the dataset (optional)

If the prepared dataset is unavailable, generate it using:

```bash
python -m src.prepare_data
```

The preparation script includes an overwrite guard to prevent accidentally replacing an existing dataset.

## Running Tests

Execute the complete test suite:

```bash
python -m pytest
```

Run tests with coverage:

```bash
python -m pytest --cov=src --cov-report=term-missing
```

## Prediction Example

```python
import pandas as pd

from src.predict import predict_classes
from src.config import EXPECTED_FEATURES

# Example input containing all expected features
X = pd.DataFrame(
    [[1.0] * len(EXPECTED_FEATURES)],
    columns=EXPECTED_FEATURES
)

predictions = predict_classes(
    X,
    threshold=0.25,
    calibrated=True
)

print(predictions)
```

The example values above are placeholders demonstrating the input format, not meaningful medical measurements.

## Important Limitations

- This project uses a publicly available diagnostic dataset for educational and engineering purposes.
- It is not clinically validated.
- Model performance on this dataset does not establish real-world medical effectiveness.
- Threshold selection involves a trade-off between false positives and false negatives.
- Cross-validation and exploratory evaluation results should not be interpreted as independent clinical validation.
- The project is intended for machine learning education and software engineering demonstration, not medical diagnosis.

## Project Goals

The project focuses on developing practical skills in:

- End-to-end machine learning development.
- Reliable data-processing pipelines.
- Model evaluation and calibration.
- Classification threshold optimization.
- Machine learning software testing.
- Model persistence and reusable inference.
- Reproducible machine learning workflows.
