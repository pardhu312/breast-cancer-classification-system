from validate_data import load_dataset, validate_dataframe
from training import build_training_pipeline
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)
from training import build_training_pipeline
from feature_selection import CorrelationSelector
from preprocessing import build_preprocessor
from training import build_model
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from collections import Counter
from diagnostics import calculate_permutation_importance

# Load dataset
df = load_dataset()
validate_dataframe(df)

X = df.drop(columns=["target"])
y = df["target"]

# Build and fit pipeline
pipeline = build_training_pipeline()
pipeline.fit(X, y)

# Retrieve selector
selector = pipeline.named_steps["feature_selector"]

print("\nFeature Selection Results")
print("-------------------------")

print("Original features:", X.shape[1])
print("Selected features:", len(selector.selected_features_))
print("Removed features:", len(selector.removed_features_))

print("\nSelected Features:")
for feature in selector.selected_features_:
    print(feature)

print("\nRemoved Features:")
for feature in selector.removed_features_:
    print(feature)

# Baseline model: all 30 features
baseline_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", build_model())
])

# Reduced model: correlation-selected features
reduced_pipeline = build_training_pipeline()
# Feature Selection Stability Analysis

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

selection_counts = Counter()

for fold, (train_idx, validation_idx) in enumerate(
    cv_strategy.split(X, y), start=1
):

    X_train_fold = X.iloc[train_idx]
    y_train_fold = y.iloc[train_idx]

    fold_pipeline = clone(reduced_pipeline)

    fold_pipeline.fit(X_train_fold, y_train_fold)

    selected_features = (
        fold_pipeline
        .named_steps["feature_selector"]
        .selected_features_
    )

    selection_counts.update(selected_features)

    print(f"\nFold {fold}")
    print(f"Selected features: {len(selected_features)}")
cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",

    "malignant_precision": make_scorer(
        precision_score,
        pos_label=0,
        zero_division=0
    ),

    "malignant_recall": make_scorer(
        recall_score,
        pos_label=0,
        zero_division=0
    ),

    "malignant_f1": make_scorer(
        f1_score,
        pos_label=0,
        zero_division=0
    ),

    "roc_auc": "roc_auc"
}

baseline_results = cross_validate(
    baseline_pipeline,
    X,
    y,
    cv=cv_strategy,
    scoring=scoring
)

reduced_results = cross_validate(
    reduced_pipeline,
    X,
    y,
    cv=cv_strategy,
    scoring=scoring
)

for metric in scoring:

    baseline_mean = baseline_results[f"test_{metric}"].mean()
    reduced_mean = reduced_results[f"test_{metric}"].mean()

    baseline_std = baseline_results[f"test_{metric}"].std()
    reduced_std = reduced_results[f"test_{metric}"].std()

    print(f"\n{metric.upper()}")
    print(f"Baseline: {baseline_mean:.4f} ± {baseline_std:.4f}")
    print(f"Reduced:  {reduced_mean:.4f} ± {reduced_std:.4f}")    

print("\nFEATURE SELECTION STABILITY")
print("-" * 40)

for feature, count in selection_counts.most_common():

    frequency = (count / 5) * 100

    print(
        f"{feature:<30} "
        f"{count}/5 folds "
        f"({frequency:.1f}%)"
    )
import matplotlib.pyplot as plt

features = list(selection_counts.keys())

frequencies = [
    (selection_counts[feature] / 5) * 100
    for feature in features
]

plt.figure(figsize=(10, 8))

plt.barh(features, frequencies)

plt.xlabel("Selection Frequency (%)")
plt.ylabel("Features")
plt.title("Feature Selection Stability Across 5 Folds")

plt.xlim(0, 105)
plt.tight_layout()

plt.savefig(
    "reports/figures/feature_selection_stability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

baseline_pipeline.fit(X, y)

importance_results = calculate_permutation_importance(
    baseline_pipeline,
    X,
    y,
    n_repeats=10
)

print("\nPERMUTATION FEATURE IMPORTANCE")
print("-" * 50)

print(importance_results.to_string(index=False))