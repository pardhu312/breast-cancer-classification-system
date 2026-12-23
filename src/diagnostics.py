import pandas as pd
import statsmodels.api as sm
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.feature_selection import VarianceThreshold
from sklearn.inspection import permutation_importance
def calculate_vif(X, features=None):

    if features is not None:
        X_vif = X[features].copy()
    else:
        X_vif = X.copy()

    # Add intercept for auxiliary regression
    X_vif = sm.add_constant(X_vif, has_constant="add")

    results = []

    for i, feature in enumerate(X_vif.columns):

        if feature == "const":
            continue

        vif = variance_inflation_factor(
            X_vif.values,
            i
        )

        results.append({
            "Feature": feature,
            "VIF": vif
        })

    vif_results = pd.DataFrame(results)

    return vif_results.sort_values(
        by="VIF",
        ascending=False
    )

def compare_coefficient_stability(
    pipeline,
    X,
    y,
    C_values=(0.1, 10),
    n_splits=5
):

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=42
    )

    results = []

    for C in C_values:

        for fold, (train_idx, _) in enumerate(
            cv.split(X, y), start=1
        ):

            model = clone(pipeline)

            model.set_params(
                classifier__C=C
            )

            model.fit(
                X.iloc[train_idx],
                y.iloc[train_idx]
            )

            coefficients = (
                model.named_steps["classifier"].coef_[0]
            )

            for feature, coefficient in zip(
                X.columns,
                coefficients
            ):

                results.append({
                    "C": C,
                    "Fold": fold,
                    "Feature": feature,
                    "Coefficient": coefficient
                })

    return pd.DataFrame(results)



def select_by_variance(X, threshold=0.0):

    selector = VarianceThreshold(
        threshold=threshold
    )

    selector.fit(X)

    selected_features = X.columns[
        selector.get_support()
    ].tolist()

    removed_features = X.columns[
        ~selector.get_support()
    ].tolist()

    return selected_features, removed_features

def calculate_correlation_matrix(X):
    return X.corr(method="pearson")

def find_highly_correlated_features(
    X,
    threshold=0.90
):

    correlation_matrix = X.corr().abs()

    upper_triangle = correlation_matrix.where(
        np.triu(
            np.ones(correlation_matrix.shape),
            k=1
        ).astype(bool)
    )

    correlated_pairs = (
        upper_triangle
        .stack()
        .reset_index()
    )

    correlated_pairs.columns = [
        "Feature 1",
        "Feature 2",
        "Correlation"
    ]

    correlated_pairs = correlated_pairs[
        correlated_pairs["Correlation"] >= threshold
    ]

    return correlated_pairs.sort_values(
        by="Correlation",
        ascending=False
    )

def calculate_permutation_importance(
    model,
    X,
    y,
    n_repeats=10,
    random_state=42
):

    results = permutation_importance(
        model,
        X,
        y,
        scoring="accuracy",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance Mean": results.importances_mean,
        "Importance Std": results.importances_std
    })

    return importance_df.sort_values(
        by="Importance Mean",
        ascending=False
    )