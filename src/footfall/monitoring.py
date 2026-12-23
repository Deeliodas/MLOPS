"""Compare issued forecasts with verified observations, without retraining."""

import json

import pandas as pd

from footfall.common.config import SETTINGS
from footfall.features.store import load_feature_store
from footfall.prediction_store import load_predictions


def match_verified_outcomes(
    forecasts: pd.DataFrame,
    feature_store: pd.DataFrame,
    reference_timestamp: pd.Timestamp,
) -> pd.DataFrame:
    """Keep the latest pre-target forecast and the verified actual for each hour."""

    if forecasts.empty or feature_store.empty:
        return pd.DataFrame()

    required = {"target_timestamp", "target_pedestrians", "target_unverified"}
    if not required.issubset(feature_store.columns):
        return pd.DataFrame()

    lookback = pd.Timedelta(days=SETTINGS["monitoring"]["lookback_days"])

    issued = forecasts[
        (forecasts["forecast_generated_at"] < forecasts["target_timestamp"])
        & (forecasts["target_timestamp"] < reference_timestamp)
        & (forecasts["target_timestamp"] >= reference_timestamp - lookback)
    ].copy()

    # Multiple scheduled forecasts for an hour are not independent observations.
    issued = (
        issued.sort_values("forecast_generated_at")
        .drop_duplicates(subset=["target_timestamp"], keep="last")
    )

    actual = feature_store[
        feature_store["target_unverified"].eq(False).fillna(False)
        & feature_store["target_pedestrians"].notna()
    ][["target_timestamp", "target_pedestrians"]].copy()

    matched = issued.merge(
        actual, on="target_timestamp", how="inner", validate="one_to_one"
    ).sort_values("target_timestamp").reset_index(drop=True)

    matched["absolute_error"] = (
        matched["prediction"] - matched["target_pedestrians"]
    ).abs()

    matched["covered"] = (
        (matched["target_pedestrians"] >= matched["p10"])
        & (matched["target_pedestrians"] <= matched["p90"])
    )

    return matched


def evaluate_monitoring(
    matched: pd.DataFrame,
    reference_timestamp: pd.Timestamp,
) -> dict:
    """Calculate live accuracy, interval coverage and performance drift."""

    settings = SETTINGS["monitoring"]
    min_rows = settings["min_verified_rows"]

    metrics = {
        "verified_rows": len(matched),
        "mae": None,
        "bias": None,
        "baseline_mae": None,
        "baseline_comparable_model_mae": None,
        "baseline_rows": 0,
        "coverage": None,
        "raw_crossing_fraction": None,
        "recent_mae": None,
        "previous_mae": None,
        "recent_rows": 0,
        "previous_rows": 0,
        "drift_detected": None,
        "warnings": [],
    }

    if matched.empty:
        return metrics

    metrics["mae"] = float(matched["absolute_error"].mean())
    metrics["bias"] = float(
        (matched["prediction"] - matched["target_pedestrians"]).mean()
    )
    metrics["coverage"] = float(matched["covered"].mean())
    metrics["raw_crossing_fraction"] = float(matched["quantiles_crossed"].mean())

    comparable = matched[matched["weekly_baseline"].notna()]
    metrics["baseline_rows"] = len(comparable)

    if not comparable.empty:
        metrics["baseline_mae"] = float(
            (comparable["weekly_baseline"] - comparable["target_pedestrians"])
            .abs().mean()
        )
        metrics["baseline_comparable_model_mae"] = float(
            comparable["absolute_error"].mean()
        )

    # Compare two recent, non-overlapping, completed observation windows.
    window = pd.Timedelta(days=settings["drift_window_days"])
    recent = matched[matched["target_timestamp"] >= reference_timestamp - window]
    previous = matched[
        (matched["target_timestamp"] >= reference_timestamp - 2 * window)
        & (matched["target_timestamp"] < reference_timestamp - window)
    ]
    metrics["recent_rows"] = len(recent)
    metrics["previous_rows"] = len(previous)

    if len(recent) >= min_rows:
        metrics["recent_mae"] = float(recent["absolute_error"].mean())

    if len(previous) >= min_rows:
        metrics["previous_mae"] = float(previous["absolute_error"].mean())

    if metrics["recent_mae"] is not None and metrics["previous_mae"] is not None:
        threshold = metrics["previous_mae"] * (
            1 + settings["drift_mae_increase_fraction"]
        )
        metrics["drift_detected"] = metrics["recent_mae"] > threshold

        if metrics["drift_detected"]:
            metrics["warnings"].append(
                "Recent MAE increased by more than the configured drift threshold."
            )

    if len(matched) >= min_rows:
        if metrics["mae"] > settings["mae_target"]:
            metrics["warnings"].append("Live MAE exceeds the project target.")

        if not settings["coverage_lower"] <= metrics["coverage"] <= settings["coverage_upper"]:
            metrics["warnings"].append(
                "Live interval coverage is outside the configured tolerance."
            )

    return metrics


def run_monitoring() -> dict:
    reference = pd.Timestamp.now(tz="UTC")

    matched = match_verified_outcomes(
        load_predictions(), load_feature_store(), reference
    )
    metrics = evaluate_monitoring(matched, reference)

    print(json.dumps(metrics, indent=2, allow_nan=False))

    if not metrics["verified_rows"]:
        print("Monitoring pending: no verified labels for issued forecasts yet.")

    for warning in metrics["warnings"]:
        print(f"::warning::{warning}")

    return metrics


if __name__ == "__main__":
    run_monitoring()
