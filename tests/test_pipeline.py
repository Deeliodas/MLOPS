import pandas as pd

import footfall.features.pipeline as pipeline


def test_create_live_prediction_timestamps() -> None:
    """Test that all target hours of the next local day are covered."""

    reference_timestamp = pd.Timestamp(
        "2026-11-22 18:00:00",
        tz="UTC",
    )

    prediction_timestamps = (
        pipeline.create_live_prediction_timestamps(
            reference_timestamp
        )
    )

    assert len(prediction_timestamps) == 24

    target_timestamps = (
        prediction_timestamps
        + pd.Timedelta(hours=24)
    )

    target_timestamps_local = target_timestamps.tz_convert(
        "Europe/Zurich"
    )

    assert set(
        target_timestamps_local.hour
    ) == set(range(24))

    assert all(
        target_timestamps_local.date
        == pd.Timestamp("2026-11-23").date()
    )


def test_update_verified_targets_only_uses_verified_counts(
    monkeypatch,
) -> None:
    """Test that only verified Hystreet counts are added as target labels."""

    feature_store_dataframe = pd.DataFrame(
        {
            "target_timestamp": pd.to_datetime(
                [
                    "2026-11-27 10:00:00+00:00",
                    "2026-11-27 11:00:00+00:00",
                    "2026-11-27 12:00:00+00:00",
                ]
            ),
            "target_pedestrians": [
                50.0,
                None,
                999.0,
            ],
            "target_unverified": [
                True,
                None,
                False,
            ],
        }
    )

    pedestrian_dataframe = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-11-27 10:00:00+00:00",
                    "2026-11-27 11:00:00+00:00",
                    "2026-11-27 12:00:00+00:00",
                ]
            ),
            "pedestrians_count": [
                150.0,
                200.0,
                300.0,
            ],
            "unverified": [
                False,
                True,
                False,
            ],
        }
    )

    saved_updates = []

    monkeypatch.setattr(
        pipeline,
        "load_feature_store",
        lambda: feature_store_dataframe,
    )

    monkeypatch.setattr(
        pipeline,
        "save_feature_rows",
        lambda dataframe: saved_updates.append(
            dataframe.copy()
        ),
    )

    updated_count = pipeline.update_verified_targets(
        pedestrian_dataframe
    )

    assert updated_count == 1
    assert len(saved_updates) == 1

    update_dataframe = saved_updates[0]

    assert len(update_dataframe) == 1

    assert (
        update_dataframe.iloc[0]["target_timestamp"]
        == pd.Timestamp(
            "2026-11-27 10:00:00+00:00"
        )
    )

    assert (
        update_dataframe.iloc[0]["target_pedestrians"]
        == 150.0
    )

    assert not bool(
        update_dataframe.iloc[0]["target_unverified"]
    )
    
def test_update_verified_targets_with_empty_store(monkeypatch):
    """A new feature store must not cause a pipeline failure."""

    monkeypatch.setattr(
        pipeline,
        "load_feature_store",
        lambda: pd.DataFrame(),
    )

    updated_count = pipeline.update_verified_targets(
        pd.DataFrame()
    )

    assert updated_count == 0

def test_recover_missing_days_preserves_existing_rows(monkeypatch):
    reference = pd.Timestamp("2026-11-29 12:00", tz="UTC")
    source = pd.DataFrame({
        "timestamp": pd.date_range(
            "2026-11-22", "2026-11-28 23:00", freq="h", tz="UTC"
        )
    })
    # One absent day and one partial day.
    missing_day = pd.Timestamp("2026-11-25", tz="UTC")
    missing_hour = pd.Timestamp("2026-11-27 12:00", tz="UTC")
    stored = source.loc[
        (source["timestamp"].dt.normalize() != missing_day)
        & (source["timestamp"] != missing_hour)
    ].rename(columns={"timestamp": "target_timestamp"})

    monkeypatch.setattr(pipeline, "load_feature_store", lambda: stored)

    calls = []

    def fake_backfill(start_date, end_date, *, missing_only, pedestrian_dataframe):
        assert start_date == end_date
        assert missing_only is True
        assert pedestrian_dataframe is source
        calls.append(start_date)
        return 24 if start_date == "2026-11-25" else 1

    monkeypatch.setattr(pipeline, "run_backfill", fake_backfill)

    assert pipeline.recover_missing_days(source, reference) == 25
    assert calls == ["2026-11-25", "2026-11-27"]


def test_backfill_missing_only_keeps_existing_timestamp(monkeypatch):
    timestamps = pd.date_range(
        "2026-11-25", periods=2, freq="h", tz="UTC"
    )
    rows = pd.DataFrame({
        "target_timestamp": timestamps,
        "forecast_temperature": [10.0, 11.0],
    })

    monkeypatch.setattr(
        pipeline, "load_historical_weather", lambda **kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(
        pipeline, "build_training_features", lambda *args: rows.copy()
    )
    monkeypatch.setattr(
        pipeline,
        "load_feature_store",
        lambda: rows.iloc[[0]].copy(),
    )

    saved = []
    monkeypatch.setattr(
        pipeline, "save_feature_rows", lambda data: saved.append(data)
    )

    assert pipeline.run_backfill(
        "2026-11-25",
        "2026-11-25",
        missing_only=True,
        pedestrian_dataframe=pd.DataFrame(),
    ) == 1

    assert saved[0]["target_timestamp"].tolist() == [timestamps[1]]
