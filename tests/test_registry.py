import pandas as pd

import footfall.training.registry as registry


class FakeChampion:
    """Represent a registered champion model version."""

    version = "1"


class FakeModel:
    """Return predefined predictions."""

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, dataframe):
        return self.predictions


class FakeMlflowClient:
    """Minimal MLflow client used for registry tests."""

    def __init__(self):
        self.alias_updates = []

    def get_model_version_by_alias(
        self,
        model_name,
        alias,
    ):
        return FakeChampion()

    def set_registered_model_alias(
        self,
        model_name,
        alias,
        version,
    ):
        self.alias_updates.append(
            (
                model_name,
                alias,
                version,
            )
        )


def test_promote_if_candidate_beats_champion(
    monkeypatch,
) -> None:
    """Test that a better candidate becomes champion."""

    fake_client = FakeMlflowClient()

    champion_model = FakeModel(
        predictions=[
            80.0,
            180.0,
        ]
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "load_model",
        lambda model_uri: champion_model,
    )

    X_validation = pd.DataFrame(
        {
            "feature": [
                1.0,
                2.0,
            ]
        }
    )

    y_validation = pd.Series(
        [
            100.0,
            200.0,
        ]
    )

    promoted, champion_mae = registry.promote_if_best(
        model_version=2,
        candidate_validation_mae=10.0,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    assert promoted is True
    assert champion_mae == 20.0

    assert fake_client.alias_updates == [
        (
            registry.MODEL_NAME,
            registry.CHAMPION_ALIAS,
            "2",
        )
    ]


def test_keep_champion_if_candidate_is_worse(
    monkeypatch,
) -> None:
    """Test that a worse candidate does not replace the champion."""

    fake_client = FakeMlflowClient()

    champion_model = FakeModel(
        predictions=[
            95.0,
            195.0,
        ]
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "load_model",
        lambda model_uri: champion_model,
    )

    X_validation = pd.DataFrame(
        {
            "feature": [
                1.0,
                2.0,
            ]
        }
    )

    y_validation = pd.Series(
        [
            100.0,
            200.0,
        ]
    )

    promoted, champion_mae = registry.promote_if_best(
        model_version=2,
        candidate_validation_mae=10.0,
        X_validation=X_validation,
        y_validation=y_validation,
    )

    assert promoted is False
    assert champion_mae == 5.0

    assert fake_client.alias_updates == []