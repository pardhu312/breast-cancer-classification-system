from train import prepare_data, split_data
from training import build_training_pipeline
from diagnostics import (compare_coefficient_stability, 
                        select_by_variance,
                        calculate_correlation_matrix,
                        find_highly_correlated_features)


def main():
    X, y = prepare_data()

    X_train, _, y_train, _ = split_data(X, y)

    results = compare_coefficient_stability(
        pipeline=build_training_pipeline(),
        X=X_train,
        y=y_train,
        C_values=(0.1, 10),
        n_splits=5
    )

    summary = (
        results
        .groupby(["C", "Feature"])["Coefficient"]
        .agg(["mean", "std"])
        .reset_index()
    )

    print("\nCoefficient Stability Comparison")
    print("--------------------------------")
    print(summary.to_string(index=False))
    selected, removed = select_by_variance(X_train)

    print("\nVariance Threshold Results")
    print("--------------------------")
    print(f"Original features: {X_train.shape[1]}")
    print(f"Selected features: {len(selected)}")
    print(f"Removed features: {len(removed)}")

    print("\nRemoved Features:")
    print(removed)

    correlation_matrix = calculate_correlation_matrix(X_train)

    print("\nCorrelation Matrix")
    print("------------------")
    print(correlation_matrix.round(2).to_string())
    high_corr = find_highly_correlated_features(
        X_train,
        threshold=0.90
    )

    print("\nHighly Correlated Feature Pairs")
    print("--------------------------------")
    print(high_corr.to_string(index=False))

if __name__ == "__main__":
    main()