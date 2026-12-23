from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer


def prepare_dataset(overwrite=False):

    project_root = Path(__file__).resolve().parent.parent

    data_dir = project_root / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    output_path = data_dir / "breast_cancer.csv"

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Dataset already exists: {output_path}. "
            "Use overwrite=True to replace it."
        )

    dataset = load_breast_cancer()

    X = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    X["target"] = dataset.target

    X.to_csv(output_path, index=False)

    print("Dataset prepared successfully!")
    print(f"Dataset shape: {X.shape}")
    print(f"Saved to: {output_path}")

    print("\nTarget distribution:")
    print(X["target"].value_counts().sort_index())

    print("\nTarget mapping:")
    print("0 = Malignant")
    print("1 = Benign")


if __name__ == "__main__":
    prepare_dataset()