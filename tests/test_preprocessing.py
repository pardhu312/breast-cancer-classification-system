from sklearn.preprocessing import StandardScaler
from pathlib import Path
import numpy as np


from src.preprocessing import build_preprocessor

def test_build_preprocessor():
    preprocessor = build_preprocessor()

    assert isinstance(preprocessor,StandardScaler)

def test_processor_configuration():
    precessor = build_preprocessor()

    assert precessor.with_mean is True
    assert precessor.with_std is True    


def test_precessor_transformation():
    preprocessor = build_preprocessor()

    X=np.array([
        [10,100],
        [20,200],
        [30,300]
    ])
    X_scaled = preprocessor.fit_transform(X)

    assert np.allclose(X_scaled.mean(axis=0),0)
    assert np.allclose(X_scaled.std(axis=0),1)


