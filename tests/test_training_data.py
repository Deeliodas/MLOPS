
import pandas as pd
import pytest

from footfall.common.config import SETTINGS
import footfall.training.data as training_data
from footfall.training.model import split_features_and_target


def create_training_dataframe(rows: int = 100) -> pd.DataFrame:
    """Create synthetic feature-store data for training tests."""

    dataframe = pd.DataFrame(
        {
            "target_timestamp": pd.date_range(
                start="2024-02-01",
                periods=rows,
                freq="h",
                tz="UTC",
            ),
            "target_pedestrians": [100.0] * rows,
            "target_unverified": [False] * rows,
        }
    )

    for column in SETTINGS["features"]["model_columns"]:
        dataframe[column] = 1.0

    return dataframe


def test_load_training_data_filters_invalid_rows(monkeypatch):
    """Only verified targets with complete features are kept."""

    dataframe = create_training_dataframe(rows=5)

    model_column = SETTINGS["features"]["model_columns"][0]

    # Unverified target.
    dataframe.loc[1, "target_unverified"] = True

    # Missing target.
    dataframe.loc[2, "target_pedestrians"] = float("nan")

    # Missing model feature.
    dataframe.loc[3, model_column] = float("nan")

    monkeypatch.setattr(
        training_data,
        "load_feature_store",
        lambda: dataframe.copy(),
    )

    result = training_data.load_training_data()

    assert len(result) == 2

    assert result["target_timestamp"].tolist() == [
        dataframe.loc[0, "target_timestamp"],
        dataframe.loc[4, "target_timestamp"],
    ]


def test_load_training_data_rejects_missing_columns(monkeypatch):
    """Missing required columns must raise an error."""

    dataframe = create_training_dataframe()

    dataframe = dataframe.drop(
        columns=["target_pedestrians"]
    )

    monkeypatch.setattr(
        training_data,
        "load_feature_store",
        lambda: dataframe.copy(),
    )

    with pytest.raises(
        ValueError,
        match="Missing required training columns",
    ):
        training_data.load_training_data()


def test_load_training_data_sorts_chronologically(monkeypatch):
    """Training rows must be sorted by target timestamp."""

    dataframe = create_training_dataframe()

    dataframe = dataframe.sample(
        frac=1,
        random_state=42,
    )

    monkeypatch.setattr(
        training_data,
        "load_feature_store",
        lambda: dataframe.copy(),
    )

    result = training_data.load_training_data()

    assert result["target_timestamp"].is_monotonic_increasing




def test_split_training_data_respects_temporal_gap():
    """Respect the forecast horizon and label availability buffer."""

    dataframe = create_training_dataframe(rows=1000)

    train, validation, test = training_data.split_training_data(
        dataframe
    )

    expected_gap = pd.Timedelta(
        hours=(
            SETTINGS["target"]["forecast_horizon_hours"]
            + SETTINGS["training"]["label_availability_buffer_hours"]
        )
    )

    actual_train_gap = (
        validation["target_timestamp"].min()
        - train["target_timestamp"].max()
    )

    actual_validation_gap = (
        test["target_timestamp"].min()
        - validation["target_timestamp"].max()
    )

    assert actual_train_gap > expected_gap
    assert actual_validation_gap > expected_gap




def test_split_training_data_rejects_insufficient_data():
    """Raise an error if the temporal gap removes an entire split."""

    dataframe = create_training_dataframe(rows=100)

    with pytest.raises(
        ValueError,
        match="Temporal gap produced an empty dataset",
    ):
        training_data.split_training_data(dataframe)


def test_load_training_data_as_of_preserves_generation(monkeypatch):

    dataframe = create_training_dataframe(rows=72)
    dataframe.attrs["feature_store_generation"] = "123"

    monkeypatch.setattr(
        training_data,
        "load_feature_store",
        lambda: dataframe.copy(),
    )

    result = training_data.load_training_data(as_of="2024-02-02")

    assert len(result) == 48
    assert result["target_timestamp"].max() == pd.Timestamp(
        "2024-02-02 23:00", tz="UTC"
    )
    assert result.attrs["feature_store_generation"] == "123"


def test_training_data_freshness():

    dataframe = create_training_dataframe(rows=24)
    latest = dataframe["target_timestamp"].max()

    training_data.ensure_training_data_fresh(
        dataframe,
        latest + pd.Timedelta(hours=24),
    )

    with pytest.raises(ValueError, match="Training data is stale"):
        training_data.ensure_training_data_fresh(
            dataframe,
            latest + pd.Timedelta(days=10),
        )
