from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from footfall.common.config import SETTINGS
from footfall import inference, prediction_store


REFERENCE = pd.Timestamp("2026-12-23 18:00", tz="UTC")


def create_live_features():
    rows = pd.DataFrame({
        "target_timestamp": inference.next_day_target_timestamps(REFERENCE),
        "weather_forecast_product": inference.LIVE_WEATHER_PRODUCT,
        "weather_forecast_retrieved_at": REFERENCE - pd.Timedelta(hours=1),
    })

    for column in SETTINGS["features"]["model_columns"]:
        rows[column] = 1.0

    rows.attrs["feature_store_generation"] = "123"
    return rows


class FakeModel:

    def __init__(self, prediction):
        self.prediction = prediction

    def predict(self, X):
        assert list(X.columns) == SETTINGS["features"]["model_columns"]
        return np.full(len(X), self.prediction, dtype=float)


def test_select_complete_current_live_day():

    dataframe = create_live_features()
    dataframe.loc[0, "pedestrians_lag_24h"] = np.nan

    selected = inference.select_live_features(dataframe, REFERENCE)

    assert len(selected) == 24
    assert selected.attrs["feature_store_generation"] == "123"
    assert pd.isna(selected.iloc[0]["pedestrians_lag_24h"])

    with pytest.raises(ValueError, match="complete set"):
        inference.select_live_features(dataframe.iloc[:-1], REFERENCE)

    dataframe["weather_forecast_retrieved_at"] = REFERENCE - pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="too old"):
        inference.select_live_features(dataframe, REFERENCE)


@pytest.mark.parametrize(
    "reference, expected",
    [
        ("2026-03-28 12:00", 23),
        ("2026-10-24 12:00", 25),
    ],
)
def test_forecast_day_respects_daylight_saving(reference, expected):
    timestamps = inference.next_day_target_timestamps(
        pd.Timestamp(reference, tz="UTC")
    )
    assert len(timestamps) == expected
    assert timestamps.is_unique


def test_load_champion_and_quantiles_from_same_run(monkeypatch):
    client = Mock()
    client.get_model_version_by_alias.return_value = SimpleNamespace(
        version="12", run_id="champion-run"
    )
    params = {
        "registration_enabled": "True",
        "github_ref": "refs/heads/main",
        "github_run_id": "123",
        "github_repository": "example/MLOPS",
        "git_commit_sha": "commit",
        "dataset_sha256": "hash",
        "feature_store_generation": "456",
        "train_start": "2024-01-20",
        "train_end": "2025-12-31",
        "validation_start": "2026-01-02",
        "validation_end": "2026-06-04",
        "test_start": "2026-06-06",
        "test_end": "2026-11-30",
        "p10_model_uri": "models:/p10-exact",
        "p50_model_uri": "models:/p50-exact",
        "p90_model_uri": "models:/p90-exact",
    }
    client.get_run.return_value = SimpleNamespace(
        info=SimpleNamespace(status="FINISHED"),
        data=SimpleNamespace(params=params),
    )
    monkeypatch.setattr(inference, "MlflowClient", lambda: client)

    loaded = []
    monkeypatch.setattr(
        inference, "load_model",
        lambda uri: loaded.append(uri) or FakeModel(100)
    )

    version, run_id, models = inference.load_champion_bundle()

    assert version == "12"
    assert run_id == "champion-run"
    assert loaded == [
        "models:/zurich-footfall-model/12",
        "models:/p10-exact",
        "models:/p50-exact",
        "models:/p90-exact",
    ]
    assert set(models) == {"point", "p10", "p50", "p90"}
    client.get_model_version_by_alias.assert_called_once_with(
        "zurich-footfall-model", "champion"
    )

    params.pop("p90_model_uri")
    with pytest.raises(ValueError, match="traceable champion"):
        inference.load_champion_bundle()


def create_batch(generated_at=REFERENCE):
    live_features = create_live_features()
    live_features.loc[0, "pedestrians_lag_24h"] = np.nan
    models = {
        "point": FakeModel(-5),
        "p10": FakeModel(120),
        "p50": FakeModel(-10),
        "p90": FakeModel(100),
    }
    return inference.create_forecast_batch(
        live_features, models, "12", "champion-run", generated_at
    )


def test_forecast_batch_preserves_provenance_and_orders_quantiles():
    batch = create_batch()

    assert len(batch) == 24
    assert batch["target_timestamp"].is_unique
    assert batch["model_version"].eq("12").all()
    assert batch["model_run_id"].eq("champion-run").all()
    assert batch["feature_store_generation"].eq("123").all()
    assert batch["prediction"].eq(0).all()
    assert batch["p10"].eq(0).all()
    assert batch["p50"].eq(100).all()
    assert batch["p90"].eq(120).all()
    assert batch["quantiles_crossed"].all()
    assert batch["missing_feature_count"].sum() == 1


def test_prediction_store_preserves_previous_forecasts(monkeypatch):
    blob = Mock()
    stored = {}

    def reload():
        blob.generation = stored["generation"]

    def download_as_bytes(if_generation_match):
        assert if_generation_match == stored["generation"]
        return stored["parquet"]

    def upload_from_file(file, content_type, if_generation_match):
        assert if_generation_match == stored.get("generation", 0)
        stored["parquet"] = file.read()
        stored["generation"] = if_generation_match + 1

    blob.exists.side_effect = lambda: "parquet" in stored
    blob.reload.side_effect = reload
    blob.download_as_bytes.side_effect = download_as_bytes
    blob.upload_from_file.side_effect = upload_from_file

    monkeypatch.setattr(prediction_store, "get_prediction_store_blob", lambda: blob)

    first = create_batch()
    second = create_batch(REFERENCE + pd.Timedelta(minutes=10))
    prediction_store.save_prediction_batch(first)
    prediction_store.save_prediction_batch(second)

    history = prediction_store.load_predictions()

    assert len(history) == 48
    assert history["forecast_batch_id"].nunique() == 2
    assert not history.duplicated(["forecast_batch_id", "target_timestamp"]).any()
    assert history.attrs["prediction_store_generation"] == "2"


def test_latest_forecast_never_combines_incomplete_batches():
    first = create_batch()
    partial = create_batch(REFERENCE + pd.Timedelta(minutes=10)).iloc[:-1]
    predictions = pd.concat([first, partial], ignore_index=True)

    selected = prediction_store.select_latest_forecast(
        predictions,
        inference.next_day_target_timestamps(REFERENCE),
        REFERENCE + pd.Timedelta(minutes=20),
    )

    assert len(selected) == 24
    assert selected["forecast_batch_id"].eq(
        first["forecast_batch_id"].iloc[0]
    ).all()
