"""Run the real training pipeline with synthetic rows and local MLflow."""

import mlflow
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor

from footfall.common.config import SETTINGS
from footfall.training import data, pipeline
from footfall.training.registry import MODEL_NAME, CHAMPION_ALIAS


def test_local_training_pipeline_keeps_champion(monkeypatch, tmp_path):

    # Use a temporary local SQLite MLflow store, never DagsHub or GCS.
    old_tracking_uri = mlflow.get_tracking_uri()
    old_registry_uri = mlflow.get_registry_uri()
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "")
    monkeypatch.setenv("MLFLOW_ENABLE_TELEMETRY", "false")
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setenv("FOOTFALL_REGISTER_MODEL", "true")

    # Keep the smoke test fast without changing production settings.
    monkeypatch.setitem(SETTINGS["training"]["model"], "max_iter", 5)

    rows = 720
    dataframe = pd.DataFrame({
        "target_timestamp": pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=24),
            periods=rows,
            freq="h",
        ),
        "target_pedestrians": 100 + 10 * (np.arange(rows) % 24),
        "target_unverified": False,
    })

    model_columns = SETTINGS["features"]["model_columns"]
    for column in model_columns:
        dataframe[column] = 1.0

    dataframe["target_hour"] = dataframe["target_timestamp"].dt.hour
    dataframe["pedestrians_lag_168h"] = dataframe["target_pedestrians"] + 50
    dataframe.attrs["feature_store_generation"] = "synthetic"

    # Only the cloud data read is mocked.
    monkeypatch.setattr(data, "load_feature_store", lambda: dataframe.copy())

    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_registry_uri(uri)

        # Create an existing champion in the isolated local registry.
        mlflow.set_experiment("smoke-test-champion")
        with mlflow.start_run():
            model = DummyRegressor().fit(
                dataframe[model_columns],
                dataframe["target_pedestrians"],
            )
            champion_info = mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                registered_model_name=MODEL_NAME,
            )

        client = mlflow.MlflowClient()
        champion_version = str(champion_info.registered_model_version)
        client.set_registered_model_alias(
            MODEL_NAME, CHAMPION_ALIAS, champion_version
        )

        versions_before = len(
            client.search_model_versions(f"name = '{MODEL_NAME}'")
        )

        # Exercise actual splitting, model fitting, scoring, and logging.
        pipeline.run_training_pipeline()

        champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
        assert str(champion.version) == champion_version
        assert len(
            client.search_model_versions(f"name = '{MODEL_NAME}'")
        ) == versions_before

        experiment = client.get_experiment_by_name("zurich-footfall-training")
        runs = client.search_runs([experiment.experiment_id])

        assert len(runs) == 1
        run = runs[0]
        assert run.info.status == "FINISHED"
        assert run.data.params["registration_enabled"].lower() == "false"
        assert run.data.params["feature_store_generation"] == "synthetic"
        assert run.data.params["champion_version"] == champion_version
        assert "dataset_sha256" in run.data.params
        assert "champion_test_mae" in run.data.metrics

        for name in ("p10", "p50", "p90"):
            assert f"{name}_model_uri" in run.data.params

    finally:
        mlflow.set_tracking_uri(old_tracking_uri)
        mlflow.set_registry_uri(old_registry_uri)
