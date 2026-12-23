import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

class CorrelationSelector(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y):

        self.input_is_dataframe_ = isinstance(X, pd.DataFrame)

        if self.input_is_dataframe_:
            X_df = X.copy()
        else:
            X_df = pd.DataFrame(X)

        # Feature-feature correlation
        correlation_matrix = X_df.corr().abs()

        # Feature-target correlation
        y_series = pd.Series(y, index=X_df.index)

        target_correlations = X_df.apply(
            lambda feature: feature.corr(y_series)
        ).abs()

        # Sort by target correlation
        sorted_features = target_correlations.sort_values(
            ascending=False
        ).index.tolist()

        selected_features = []

        for feature in sorted_features:

            is_redundant = False

            for selected in selected_features:

                correlation = correlation_matrix.loc[
                    feature, selected
                ]

                if correlation >= self.threshold:
                    is_redundant = True
                    break

            if not is_redundant:
                selected_features.append(feature)

        self.selected_features_ = selected_features

        self.selected_indices_ = [
            X_df.columns.get_loc(feature)
            for feature in selected_features
        ]

        self.removed_features_ = [
            feature
            for feature in X_df.columns
            if feature not in selected_features
        ]

        return self


    def transform(self, X):
        check_is_fitted(
            self,
            ["selected_features_", "selected_indices_"]
        )
        if self.input_is_dataframe_:

            if list(X.columns) != list(self.feature_names_in_):
                raise ValueError(
                "Input features do not match the features seen during fit."
                )

            return X[self.selected_features_]

    def get_feature_names_out(self, input_features=None):

        return np.array(self.selected_features_)