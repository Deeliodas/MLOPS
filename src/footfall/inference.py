"""Generate next-day forecasts with a pinned champion and its quantiles."""

from uuid import uuid4

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.sklearn import load_model

from footfall.common.config import SETTINGS
from footfall.features.pipeline import (
    LIVE_WEATHER_PRODUCT,
    create_live_prediction_timestamps,
)
from footfall.features.store import load_feature_store
from footfall.prediction_store import save_prediction_batch
from footfall.training.registry import (
    MODEL_NAME,
    get_current_champion,
    is_traceable_champion,
)


LAG_COLUMNS = [
    "pedestrians_lag_24h",
    "pedestrians_lag_168h",
    "pedestrians_mean_3h_lag24h",
    "pedestrians_mean_6h_lag24h",
    "pedestrians_mean_24h_lag24h",
]


def next_day_target_timestamps(reference_timestamp: pd.Timestamp) -> pd.DatetimeIndex:
    """Reuse the feature pipeline's timezone-aware next-day definition."""

    return create_live_prediction_timestamps(reference_timestamp) + pd.Timedelta(
        hours=SETTINGS["target"]["forecast_horizon_hours"]
    )


def select_live_features(
    dataframe: pd.DataFrame,
    reference_timestamp: pd.Timestamp,
) -> pd.DataFrame:
    """Require the entire upcoming local day and recent live weather."""

    model_columns = SETTINGS["features"]["model_columns"]
    required = {
        "target_timestamp",
        "weather_forecast_product",
        "weather_forecast_retrieved_at",
        *model_columns,
    }
    if not required.issubset(dataframe.columns):
        raise ValueError("Feature store lacks required inference columns. Run the live feature pipeline.")

    expected = next_day_target_timestamps(reference_timestamp)
    rows = dataframe[
        dataframe["target_timestamp"].isin(expected)
    ].sort_values("target_timestamp").copy()

    if (
        len(rows) != len(expected)
        or not rows["target_timestamp"].is_unique
        or not pd.DatetimeIndex(rows["target_timestamp"]).difference(expected).empty
    ):
        raise ValueError("The next local day does not have a complete set of feature rows.")

    if not rows["weather_forecast_product"].eq(LIVE_WEATHER_PRODUCT).all():
        raise ValueError("Inference requires current live weather features.")

    retrieved = pd.to_datetime(rows["weather_forecast_retrieved_at"], utc=True)
    age = reference_timestamp - retrieved
    max_age = pd.Timedelta(hours=SETTINGS["prediction_store"]["max_feature_age_hours"])

    if retrieved.isna().any() or (age < pd.Timedelta(0)).any() or (age > max_age).any():
        raise ValueError("Live weather features are too old or have an invalid retrieval time.")

    # Only historical pedestrian features may be missing. HGBR can route NaN.
    # Record these rows as degraded forecasts rather than hiding the difference
    # from the complete-row training dataset.
    other_columns = [column for column in model_columns if column not in LAG_COLUMNS]
    if rows[other_columns].isna().any().any():
        raise ValueError("Calendar or weather model features are missing.")

    features = rows[model_columns].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(features).any():
        raise ValueError("Model features contain infinite values.")

    rows.attrs["feature_store_generation"] = dataframe.attrs.get("feature_store_generation")
    return rows


def load_champion_bundle():
    """Resolve champion once, then load four models from that exact run."""

    client = MlflowClient()
    champion = get_current_champion(client)

    if champion is None or not is_traceable_champion(client, champion):
        raise ValueError(
            "No traceable champion is available. Complete MS4 production training first."
        )

    run = client.get_run(champion.run_id)
    params = run.data.params

    quantile_uris = {
        name: params.get(f"{name}_model_uri")
        for name in ("p10", "p50", "p90")
    }

    if not all(quantile_uris.values()):
        raise ValueError(
            "Champion run has no complete quantile bundle. "
            "Complete the MS4 champion migration before inference."
        )

    # Use a pinned version URI, not the mutable alias a second time.
    models = {
        "point": load_model(f"models:/{MODEL_NAME}/{champion.version}")
    }

    for name, uri in quantile_uris.items():
        models[name] = load_model(uri)

    return str(champion.version), champion.run_id, models


def create_forecast_batch(
    live_features: pd.DataFrame,
    models: dict,
    model_version: str,
    model_run_id: str,
    generated_at: pd.Timestamp,
) -> pd.DataFrame:
    """Predict with the feature whitelist and preserve forecast provenance."""

    X = live_features[SETTINGS["features"]["model_columns"]]
    prediction = np.asarray(models["point"].predict(X), dtype=float)
    quantiles = np.column_stack([
        models[name].predict(X)
        for name in ("p10", "p50", "p90")
    ]).astype(float)

    if (
        prediction.shape != (len(X),)
        or quantiles.shape != (len(X), 3)
        or not np.isfinite(prediction).all()
        or not np.isfinite(quantiles).all()
    ):
        raise ValueError("Model returned invalid predictions.")

    crossed = (quantiles[:, 0] > quantiles[:, 1]) | (
        quantiles[:, 1] > quantiles[:, 2]
    )

    # Non-negative counts, with ordered quantiles for serving.
    # The original crossing indicator is kept for monitoring.
    ordered = np.sort(np.maximum(quantiles, 0), axis=1)

    return pd.DataFrame({
        "forecast_batch_id": uuid4().hex,
        "forecast_generated_at": generated_at,
        "target_timestamp": live_features["target_timestamp"].to_numpy(),
        "model_version": model_version,
        "model_run_id": model_run_id,
        "feature_store_generation": (
            live_features.attrs.get("feature_store_generation") or "unknown"
        ),
        "weather_forecast_retrieved_at": live_features[
            "weather_forecast_retrieved_at"
        ].to_numpy(),
        "prediction": np.maximum(prediction, 0),
        "p10": ordered[:, 0],
        "p50": ordered[:, 1],
        "p90": ordered[:, 2],
        "weekly_baseline": live_features["pedestrians_lag_168h"].to_numpy(),
        "missing_feature_count": X.isna().sum(axis=1).to_numpy(),
        "quantiles_crossed": crossed,
    })


def run_inference_pipeline() -> pd.DataFrame:
    """Load the newest features and champion bundle, then persist forecasts."""

    features = load_feature_store()
    reference_timestamp = pd.Timestamp.now(tz="UTC")
    live_features = select_live_features(features, reference_timestamp)

    if not live_features.attrs.get("feature_store_generation"):
        raise ValueError("Inference requires a pinned feature-store generation.")

    version, run_id, models = load_champion_bundle()

    generated_at = pd.Timestamp.now(tz="UTC")
    forecast = create_forecast_batch(
        live_features, models, version, run_id, generated_at
    )

    # If model retrieval crossed midnight, don't publish yesterday's forecast as tomorrow.
    published_targets = pd.DatetimeIndex(forecast["target_timestamp"])
    current_targets = next_day_target_timestamps(pd.Timestamp.now(tz="UTC"))
    if (
        len(published_targets) != len(current_targets)
        or not published_targets.difference(current_targets).empty
    ):
        raise ValueError("The target day changed during inference. Run live features again.")

    destination = save_prediction_batch(forecast)

    degraded_rows = int((forecast["missing_feature_count"] > 0).sum())
    crossed_rows = int(forecast["quantiles_crossed"].sum())
    print(f"Champion version: {version}")
    print(f"Champion run ID: {run_id}")
    print(f"Saved {len(forecast)} hourly predictions to {destination}")
    print(f"Rows with missing historical features: {degraded_rows}")
    print(f"Raw quantile crossings corrected: {crossed_rows}")

    return forecast


if __name__ == "__main__":
    run_inference_pipeline()
