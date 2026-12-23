import pandas as pd

from footfall.monitoring import match_verified_outcomes, evaluate_monitoring


NOW = pd.Timestamp("2026-12-24 12:00", tz="UTC")


def test_monitoring_uses_latest_pre_target_forecast_and_verified_labels():
    times = pd.date_range("2026-12-23", periods=2, freq="h", tz="UTC")

    forecasts = pd.DataFrame({
        "target_timestamp": [times[0], times[0], times[0], times[1]],
        "forecast_generated_at": [
            times[0] - pd.Timedelta(hours=24),
            times[0] - pd.Timedelta(hours=12),
            times[0] + pd.Timedelta(hours=1),  # Must be ignored.
            times[1] - pd.Timedelta(hours=24),
        ],
        "prediction": [50.0, 110.0, 100.0, 200.0],
        "p10": [0.0, 80.0, 90.0, 150.0],
        "p90": [100.0, 120.0, 110.0, 250.0],
        "weekly_baseline": [150.0] * 4,
        "quantiles_crossed": False,
    })
    labels = pd.DataFrame({
        "target_timestamp": times,
        "target_pedestrians": [100.0, 200.0],
        "target_unverified": [False, True],
    })

    matched = match_verified_outcomes(forecasts, labels, NOW)
    metrics = evaluate_monitoring(matched, NOW)

    assert len(matched) == 1
    assert matched.iloc[0]["prediction"] == 110.0
    assert metrics["mae"] == 10.0
    assert metrics["coverage"] == 1.0
    assert metrics["baseline_mae"] == 50.0
    assert metrics["drift_detected"] is None


def test_monitoring_reports_drift_only_with_enough_verified_hours():
    recent = pd.date_range(
        NOW - pd.Timedelta(days=1), periods=24, freq="h"
    )
    previous = recent - pd.Timedelta(days=7)

    matched = pd.DataFrame({
        "target_timestamp": previous.append(recent),
        "prediction": [110.0] * 24 + [130.0] * 24,
        "target_pedestrians": 100.0,
        "absolute_error": [10.0] * 24 + [30.0] * 24,
        "covered": True,
        "weekly_baseline": 150.0,
        "quantiles_crossed": False,
    })

    metrics = evaluate_monitoring(matched, NOW)

    assert metrics["previous_mae"] == 10.0
    assert metrics["recent_mae"] == 30.0
    assert metrics["drift_detected"] is True
    assert metrics["mae"] == 20.0

    pending = evaluate_monitoring(pd.DataFrame(), NOW)
    assert pending["verified_rows"] == 0
    assert pending["mae"] is None
    assert pending["drift_detected"] is None
