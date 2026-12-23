from pathlib import Path
import pandas as pd
import pytest
import numpy as np
from src import validate_data
from src.validate_data import validate_dataframe, load_dataset

@pytest.fixture
def dataset():
    df=load_dataset()

    return df

def test_valid_dataset(dataset):


    validate_dataframe(dataset)

    assert dataset.shape == (569, 31)    



def test_missing_target_column(dataset):


    corrupted_df = dataset.drop(columns=["target"])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataframe(corrupted_df)

def test_missing_rows(dataset):


    corrupted_df = dataset.drop(index=[0, 1, 2])

    with pytest.raises(ValueError, match="Unexpected dataset shape"):
        validate_dataframe(corrupted_df)

@pytest.mark.parametrize("invalid_label", [-1, 2, 3, 100])
def test_invalid_target_labels(dataset, invalid_label):

    corrupted_df = dataset.copy()

    corrupted_df.loc[0, "target"] = invalid_label

    with pytest.raises(ValueError, match="Invalid target labels"):
        validate_dataframe(corrupted_df)


                          

def test_duplicate_records(dataset):


    corrupted_df = pd.concat(
        [dataset, dataset.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError, match="duplicate records"):
        validate_dataframe(corrupted_df)



def test_unexpected_column(dataset):


    corrupted_df = dataset.copy()

    corrupted_df["unexpected_feature"] = 123

    with pytest.raises(ValueError, match="Unexpected columns"):
        validate_dataframe(corrupted_df)          


@pytest.mark.parametrize("value", [np.inf, -np.inf, np.nan])
def test_invalid_numerical_values(dataset, value):

    corrupted_df = dataset.copy()

    corrupted_df.loc[0, "mean radius"] = value

    with pytest.raises(ValueError):
        validate_dataframe(corrupted_df)        


@pytest.mark.parametrize(
    "missing_column",
    ["mean radius", "mean texture", "worst area"]
)
def test_missing_feature_columns(dataset, missing_column):

    corrupted_df = dataset.drop(columns=[missing_column])

    with pytest.raises(ValueError, match="Missing columns"):
        validate_dataframe(corrupted_df)


def test_missing_target_class(dataset):

    corrupted_df = dataset.copy()

    corrupted_df["target"] = 1

    with pytest.raises(ValueError, match="all target classes"):
        validate_dataframe(corrupted_df)        

def test_missing_dataset_file(monkeypatch):

    monkeypatch.setattr(
        "src.validate_data.Path.exists",
        lambda self: False
    )

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_dataset()        


def test_validate_dataset(monkeypatch):
    fake_df = object()

    calls = {
        "loaded": False,
        "validated": False
    }

    def fake_load_dataset():
        calls["loaded"] = True
        return fake_df

    def fake_validate_dataframe(df):
        assert df is fake_df
        calls["validated"] = True

    monkeypatch.setattr(
        validate_data,
        "load_dataset",
        fake_load_dataset
    )

    monkeypatch.setattr(
        validate_data,
        "validate_dataframe",
        fake_validate_dataframe
    )

    validate_data.validate_dataset()

    assert calls == {
        "loaded": True,
        "validated": True
    }        