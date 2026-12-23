from sklearn.calibration import CalibratedClassifierCV

from .training import build_training_pipeline


def build_calibrated_model():
    calibrated_model = CalibratedClassifierCV(
        estimator=build_training_pipeline(),
        method="sigmoid",
        cv=5,
        ensemble=False
    )

    return calibrated_model