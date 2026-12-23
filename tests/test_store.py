# Tests for the feature store functions.
# Verifies that training and live feature snapshots are saved and loaded correctly and that invalid store types raise an error.


import pandas as pd


import footfall.features.store as store

from unittest.mock import Mock

def create_test_dataframe() -> pd.DataFrame:
    """Create a small feature dataframe for store tests."""

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01 00:00:00+00:00",
                    "2026-01-01 01:00:00+00:00",
                ]
            ),
            "pedestrians_lag_24h": [
                100,
                120,
            ],
            "forecast_temperature": [
                5.0,
                5.5,
            ],
        }
    )
                
        
def test_feature_store_upsert_preserves_features(monkeypatch):
    """Insert live features and add verified labels without duplication."""

    fake_blob = Mock()
    stored_data = {}

    def upload_from_file(file, content_type, if_generation_match):
        assert if_generation_match == stored_data.get("generation", 0)
        stored_data["parquet"] = file.read()
        stored_data["generation"] = if_generation_match + 1

    def reload():
        fake_blob.generation = stored_data["generation"]

    def download_as_bytes(if_generation_match):
        assert if_generation_match == stored_data["generation"]
        return stored_data["parquet"]

    fake_blob.exists.side_effect = (
        lambda: "parquet" in stored_data
    )

    fake_blob.reload.side_effect = reload
    fake_blob.download_as_bytes.side_effect = download_as_bytes

    fake_blob.upload_from_file.side_effect = upload_from_file

    monkeypatch.setattr(
        store,
        "get_feature_store_blob",
        lambda: fake_blob,
    )

    timestamp = pd.Timestamp(
        "2026-11-27 10:00:00",
        tz="UTC",
    )

    # Insert an initial live feature row.
    live_dataframe = pd.DataFrame(
        {
            "target_timestamp": [timestamp],
            "forecast_temperature": [5.0],
            "pedestrians_lag_168h": [400.0],
            "target_pedestrians": [float("nan")],
            "target_unverified": pd.Series(
                [pd.NA],
                dtype="boolean",
            ),
        }
    )

    store.save_feature_rows(live_dataframe)

    # Add the verified label for the same target timestamp.
    label_dataframe = pd.DataFrame(
        {
            "target_timestamp": [timestamp],
            "target_pedestrians": [450.0],
            "target_unverified": [False],
        }
    )

    store.save_feature_rows(label_dataframe)

    result = store.load_feature_store()

    assert result.attrs["feature_store_generation"] == "2"
    assert len(result) == 1
    assert result["target_timestamp"].is_unique

    assert result.iloc[0]["target_pedestrians"] == 450.0
    assert not bool(result.iloc[0]["target_unverified"])

    assert result.iloc[0]["forecast_temperature"] == 5.0
    assert result.iloc[0]["pedestrians_lag_168h"] == 400.0
