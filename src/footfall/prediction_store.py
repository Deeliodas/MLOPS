"""Persist complete forecast batches separately from the feature store."""

from io import BytesIO

import pandas as pd
from google.cloud import storage

from footfall.common.config import SETTINGS


PREDICTION_COLUMNS = [
    "forecast_batch_id",
    "forecast_generated_at",
    "target_timestamp",
    "model_version",
    "model_run_id",
    "feature_store_generation",
    "weather_forecast_retrieved_at",
    "prediction",
    "p10",
    "p50",
    "p90",
    "weekly_baseline",
    "missing_feature_count",
    "quantiles_crossed",
]


def get_prediction_store_blob():
    client = storage.Client()
    bucket = client.bucket(SETTINGS["feature_store"]["bucket_name"])
    return bucket.blob(SETTINGS["prediction_store"]["object_name"])


def load_predictions() -> pd.DataFrame:
    """Read one consistent generation of the prediction history."""

    blob = get_prediction_store_blob()

    if not blob.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    blob.reload()
    generation = int(blob.generation)

    dataframe = pd.read_parquet(
        BytesIO(blob.download_as_bytes(if_generation_match=generation))
    )

    dataframe.attrs["prediction_store_generation"] = str(generation)
    return dataframe


def save_prediction_batch(dataframe: pd.DataFrame) -> str:
    """Append a whole forecast batch; never replace previous forecasts."""

    required = set(PREDICTION_COLUMNS)
    if dataframe.empty or not required.issubset(dataframe.columns):
        raise ValueError("Prediction batch is empty or has missing columns.")

    if (
        dataframe["forecast_batch_id"].nunique() != 1
        or dataframe["model_version"].nunique() != 1
        or dataframe["model_run_id"].nunique() != 1
        or dataframe["forecast_generated_at"].nunique() != 1
        or not dataframe["target_timestamp"].is_unique
    ):
        raise ValueError("Prediction batch must have one model, issue time and unique hours.")

    existing = load_predictions()

    generation = int(
        existing.attrs.get("prediction_store_generation", 0)
    )

    new_rows = dataframe[PREDICTION_COLUMNS].copy()
    if existing.empty:
        combined = new_rows
    else:
        combined = pd.concat([existing, new_rows], ignore_index=True)

    combined = (
        combined.drop_duplicates(
            subset=["forecast_batch_id", "target_timestamp"],
            keep="first",
        )
        .sort_values(["forecast_generated_at", "target_timestamp"])
        .reset_index(drop=True)
    )
    combined.attrs.clear()

    buffer = BytesIO()
    combined.to_parquet(buffer, index=False)
    buffer.seek(0)

    blob = get_prediction_store_blob()
    blob.upload_from_file(
        buffer,
        content_type="application/octet-stream",
        if_generation_match=generation,
    )

    return (
        f"gs://{SETTINGS['feature_store']['bucket_name']}/"
        f"{SETTINGS['prediction_store']['object_name']}"
    )


def select_latest_forecast(
    predictions: pd.DataFrame,
    expected_timestamps: pd.DatetimeIndex,
    reference_timestamp: pd.Timestamp,
) -> pd.DataFrame:
    """Select the newest complete batch for the requested target day."""

    if predictions.empty:
        return predictions.copy()

    expected = pd.DatetimeIndex(expected_timestamps)
    # Only consider forecasts already issued.
    history = predictions[
        predictions["forecast_generated_at"] <= reference_timestamp
    ].copy()

    # No mixing rows from different runs or versions.
    for _, batch in history.sort_values(
        "forecast_generated_at", ascending=False
    ).groupby("forecast_batch_id", sort=False):

        if (
            len(batch) == len(expected)
            and batch["target_timestamp"].is_unique
            and pd.DatetimeIndex(batch["target_timestamp"]).difference(expected).empty
            and batch["model_version"].nunique() == 1
            and batch["model_run_id"].nunique() == 1
            and batch["forecast_generated_at"].nunique() == 1
        ):
            return batch.sort_values("target_timestamp").copy()

    return predictions.iloc[0:0].copy()
