from pathlib import Path
import pandas as pd
import numpy as np
from .config import (
    TARGET_COLUMN,
    EXPECTED_ROWS,
    EXPECTED_FEATURES,
    EXPECTED_COLUMNS,
    VALID_TARGET_LABELS
)

def load_dataset():

    project_root = Path(__file__).resolve().parent.parent

    data_path = project_root /"data" / "raw" / "breast_cancer.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    return pd.read_csv(data_path)



def validate_dataframe(df):
    
    actual_cols = set(df.columns)
    expected_cols = set(EXPECTED_COLUMNS)
    missing_columns = expected_cols - actual_cols
    unexpected_cols = actual_cols - expected_cols

    if missing_columns or unexpected_cols:
        raise ValueError(
            f"Missing columns: {missing_columns}\n"
            f"Unexpected columns: {unexpected_cols}"
        )
    print("Schema validation passed!")

    missing_values = df.isnull().sum()

    total_missing = missing_values.sum()

    if total_missing >0:
        raise ValueError(
            f"Dataset contains {total_missing} missing values:\n"
            f"{missing_values[missing_values > 0 ]}"
        )
    print("Missing value check passed!")

    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Dataset contains {duplicate_count} duplicate records."
        )

    print("Duplicate check passed!")

    numeric_df = df.select_dtypes(include=["number"])

    if not np.isfinite(numeric_df.to_numpy()).all():
        raise ValueError(
            "Dataset contains infinite or invalid numerical values."
        )
    print("Numeric validity check passed!")

    valid_labels = VALID_TARGET_LABELS

    actual_labels = set(df[TARGET_COLUMN].unique())

    if not actual_labels.issubset(valid_labels):
        raise ValueError(
            f"Invalid target labels found: {actual_labels - valid_labels}"
        )

    if actual_labels != VALID_TARGET_LABELS:
        raise ValueError(
        f"Dataset must contain all target classes: {VALID_TARGET_LABELS}"
    )

    print("Target label checked passed!")

    expected_shape = (EXPECTED_ROWS,len(EXPECTED_COLUMNS))

    if df.shape != expected_shape:
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}.\n"
            f"Expected: {expected_shape}"
        )
    print("Dataset shape check passed!")

def validate_dataset():
    df = load_dataset()

    validate_dataframe(df)

if __name__ == "__main__":
    validate_dataset()