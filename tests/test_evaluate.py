
import numpy as np
import pandas as pd
import pytest

from footfall.training.baseline import evaluate_seasonal_naive
from footfall.training.evaluate import (
    evaluate_model,
    evaluate_quantile_models,
)


class FakeModel:
    """Return predefined predictions for evaluation tests."""

    def __init__(self, predictions):
        self.predictions = np.array(predictions, dtype=float)

    def predict(self, features):
        return self.predictions


def test_evaluate_seasonal_naive():
    """The baseline MAE must use the weekly lag."""

    dataframe = pd.DataFrame(
        {
            "target_pedestrians": [100, 200, 300],
            "pedestrians_lag_168h": [90, 220, 270],
        }
    )

    metrics = evaluate_seasonal_naive(dataframe)

    assert metrics["mae"] == pytest.approx(20.0)


def test_evaluate_model():
    """Model evaluation must calculate the correct MAE."""

    features = pd.DataFrame(
        {"feature": [1, 2, 3]}
    )

    target = pd.Series([100, 200, 300])

    model = FakeModel(
        predictions=[90, 200, 330]
    )

    metrics = evaluate_model(
        model,
        features,
        target,
    )

    assert metrics["mae"] == pytest.approx(40 / 3)


def test_evaluate_quantile_models():
    """Evaluate interval coverage, ordering and pinball loss."""

    features = pd.DataFrame(
        {"feature": [1, 2, 3, 4]}
    )

    target = pd.Series([10, 20, 30, 40])

    models = {
        "p10": FakeModel([5, 15, 35, 35]),
        "p50": FakeModel([10, 20, 30, 40]),
        "p90": FakeModel([15, 25, 25, 45]),
    }

    metrics = evaluate_quantile_models(
        models,
        features,
        target,
    )

    assert metrics["p10_p90_coverage"] == pytest.approx(0.75)
    assert metrics["ordered_fraction"] == pytest.approx(0.75)

    assert metrics["p10_pinball_loss"] == pytest.approx(1.5)
    assert metrics["p50_pinball_loss"] == pytest.approx(0.0)
    assert metrics["p90_pinball_loss"] == pytest.approx(1.5)
