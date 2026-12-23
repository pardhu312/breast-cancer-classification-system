from pathlib import Path
from src.training import build_model,build_training_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def test_build_model():
    model = build_model()

    assert isinstance(model,LogisticRegression)

def test_build_training_pipeline():
    pipeline = build_training_pipeline()

    assert isinstance(pipeline,Pipeline)
    assert isinstance(
        pipeline.named_steps["preprocessor"],
        StandardScaler
    )
    assert isinstance(
        pipeline.named_steps["classifier"],
        LogisticRegression
    )

def test_model_configuration():
    model = build_model()

    assert model.C == 0.1
    assert model.l1_ratio == 0.0
    assert model.solver == "liblinear"
    assert model.max_iter == 1000
    assert model.random_state == 42

