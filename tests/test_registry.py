from types import SimpleNamespace

import pandas as pd
import pytest

import footfall.training.registry as registry

from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_PARAMETER_VALUE,
    INTERNAL_ERROR,
)


class FakeChampion:

    version = "1"


class FakeModel:

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, dataframe):
        return self.predictions


class FakeMlflowClient:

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
            (model_name, alias, version)
        )


@pytest.mark.parametrize(
    "baseline_mae, expected_promotion",
    [
        (30.0, True),
        (10.0, False),
        (5.0, False),
    ],
)
def test_candidate_must_beat_champion_and_baseline(
    monkeypatch,
    baseline_mae,
    expected_promotion,
):
    fake_client = FakeMlflowClient()

    champion_model = FakeModel(
        predictions=[80.0, 180.0]
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        registry,
        "load_model",
        lambda model_uri: champion_model,
    )

    promoted, champion_mae = registry.promote_if_best(
        model_version=2,
        candidate_validation_mae=10.0,
        baseline_validation_mae=baseline_mae,
        X_validation=pd.DataFrame(
            {"feature": [1.0, 2.0]}
        ),
        y_validation=pd.Series(
            [100.0, 200.0]
        ),
    )

    assert promoted is expected_promotion
    assert champion_mae == 20.0

    if expected_promotion:
        assert fake_client.alias_updates == [
            (
                registry.MODEL_NAME,
                registry.CHAMPION_ALIAS,
                "2",
            )
        ]
    else:
        assert fake_client.alias_updates == []


def test_keep_champion_if_candidate_is_worse(monkeypatch):

    fake_client = FakeMlflowClient()

    champion_model = FakeModel(
        predictions=[95.0, 195.0]
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        registry,
        "load_model",
        lambda model_uri: champion_model,
    )

    promoted, champion_mae = registry.promote_if_best(
        model_version=2,
        candidate_validation_mae=10.0,
        baseline_validation_mae=150.0,
        X_validation=pd.DataFrame(
            {"feature": [1.0, 2.0]}
        ),
        y_validation=pd.Series(
            [100.0, 200.0]
        ),
    )

    assert promoted is False
    assert champion_mae == 5.0
    assert fake_client.alias_updates == []


@pytest.mark.parametrize(
    "baseline_mae, expected_promotion",
    [
        (150.0, True),
        (100.0, False),
        (50.0, False),
    ],
)
def test_first_model_must_beat_baseline(
    monkeypatch,
    baseline_mae,
    expected_promotion,
):
    fake_client = FakeMlflowClient()

    def raise_missing_alias(*args):
        raise MlflowException(
            "Champion alias not found.",
            error_code=INVALID_PARAMETER_VALUE,
        )

    monkeypatch.setattr(
        fake_client,
        "get_model_version_by_alias",
        raise_missing_alias,
    )

    monkeypatch.setattr(
        fake_client,
        "get_registered_model",
        lambda name: SimpleNamespace(aliases={}),
        raising=False,
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    promoted, champion_mae = registry.promote_if_best(
        model_version=1,
        candidate_validation_mae=100.0,
        baseline_validation_mae=baseline_mae,
        X_validation=pd.DataFrame(
            {"feature": [1.0]}
        ),
        y_validation=pd.Series(
            [100.0]
        ),
    )

    assert promoted is expected_promotion
    assert champion_mae is None

    if expected_promotion:
        assert fake_client.alias_updates == [
            (
                registry.MODEL_NAME,
                registry.CHAMPION_ALIAS,
                "1",
            )
        ]
    else:
        assert fake_client.alias_updates == []


def test_do_not_promote_on_mlflow_server_error(monkeypatch):

    fake_client = FakeMlflowClient()

    def raise_server_error(*args):
        raise MlflowException(
            "MLflow server unavailable.",
            error_code=INTERNAL_ERROR,
        )

    monkeypatch.setattr(
        fake_client,
        "get_model_version_by_alias",
        raise_server_error,
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    with pytest.raises(
        MlflowException,
        match="MLflow server unavailable",
    ):
        registry.promote_if_best(
            model_version=2,
            candidate_validation_mae=10.0,
            baseline_validation_mae=150.0,
            X_validation=pd.DataFrame(
                {"feature": [1.0]}
            ),
            y_validation=pd.Series(
                [100.0]
            ),
        )

    assert fake_client.alias_updates == []


@pytest.mark.parametrize(
    "github_actions, registration_flag, expected",
    [
        ("false", "false", False),
        ("false", "true", False),
        ("true", "false", False),
        ("true", "true", True),
    ],
)
def test_registration_requires_production_workflow(
    monkeypatch,
    github_actions,
    registration_flag,
    expected,
):
    monkeypatch.setenv(
        "GITHUB_ACTIONS",
        github_actions,
    )

    monkeypatch.setenv(
        "FOOTFALL_REGISTER_MODEL",
        registration_flag,
    )

    assert registry.registration_enabled() is expected


def test_evaluate_current_champion(monkeypatch):

    fake_client = FakeMlflowClient()

    monkeypatch.setattr(
        fake_client,
        "get_model_version_by_alias",
        lambda *args: SimpleNamespace(
            version="5",
            run_id="example-run-id",
        ),
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    def fake_load_model(model_uri):

        assert model_uri == "models:/zurich-footfall-model/5"

        return FakeModel(
            predictions=[110.0, 180.0]
        )

    monkeypatch.setattr(
        registry,
        "load_model",
        fake_load_model,
    )

    result = registry.evaluate_current_champion(
        X_test=pd.DataFrame(
            {"feature": [1.0, 2.0]}
        ),
        y_test=pd.Series(
            [100.0, 200.0]
        ),
    )

    assert result == ("5", "example-run-id", 15.0)
    assert fake_client.alias_updates == []


def test_evaluate_without_champion(monkeypatch):

    fake_client = FakeMlflowClient()

    def raise_missing_alias(*args):
        raise MlflowException(
            "Champion alias not found.",
            error_code=INVALID_PARAMETER_VALUE,
        )

    monkeypatch.setattr(
        fake_client,
        "get_model_version_by_alias",
        raise_missing_alias,
    )

    monkeypatch.setattr(
        fake_client,
        "get_registered_model",
        lambda name: SimpleNamespace(aliases={}),
        raising=False,
    )

    monkeypatch.setattr(
        registry,
        "MlflowClient",
        lambda: fake_client,
    )

    result = registry.evaluate_current_champion(
        X_test=pd.DataFrame(
            {"feature": [1.0]}
        ),
        y_test=pd.Series(
            [100.0]
        ),
    )

    assert result is None
    assert fake_client.alias_updates == []

@pytest.mark.parametrize(
    "traceable, baseline_mae, expected",
    [
        (False, 30.0, True),
        (True, 30.0, False),
        (False, 5.0, False),
    ],
)
def test_explicit_legacy_migration_respects_baseline(
    monkeypatch, traceable, baseline_mae, expected
):
    fake_client = FakeMlflowClient()

    monkeypatch.setattr(registry, "MlflowClient", lambda: fake_client)
    incumbent = SimpleNamespace(version="1", run_id="incumbent-run")
    monkeypatch.setattr(
        fake_client, "get_model_version_by_alias", lambda *args: incumbent
    )

    provenance = {
        "git_commit_sha": "example-commit",
        "dataset_sha256": "example-hash",
        "feature_store_generation": "123",
        "train_start": "2024-01-20",
        "train_end": "2025-12-31",
        "validation_start": "2026-01-02",
        "validation_end": "2026-06-04",
        "test_start": "2026-06-06",
        "test_end": "2026-11-30",
        "github_run_id": "1234",
        "github_repository": "example/MLOPS",
        "github_ref": "refs/heads/main",
        "registration_enabled": "True",
        "p10_model_uri": "models:/p10",
        "p50_model_uri": "models:/p50",
        "p90_model_uri": "models:/p90",
    }
    if not traceable:
        provenance.pop("dataset_sha256")

    monkeypatch.setattr(
        fake_client,
        "get_run",
        lambda run_id: SimpleNamespace(
            info=SimpleNamespace(status="FINISHED"),
            data=SimpleNamespace(params=provenance),
        ),
        raising=False,
    )

    # The incumbent is better than the candidate, but may be ineligible.
    monkeypatch.setattr(
        registry,
        "load_model",
        lambda *args: FakeModel([95.0, 195.0]),
    )

    promoted, champion_mae = registry.promote_if_best(
        model_version=2,
        candidate_validation_mae=10.0,
        baseline_validation_mae=baseline_mae,
        X_validation=pd.DataFrame({"feature": [1.0, 2.0]}),
        y_validation=pd.Series([100.0, 200.0]),
        replace_untraceable_champion=True,
    )

    assert champion_mae == 5.0
    assert promoted is expected
    assert bool(fake_client.alias_updates) is expected
