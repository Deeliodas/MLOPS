
import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import pandas as pd

from footfall.common.config import ROOT_DIR, SETTINGS


def get_git_commit_sha() -> str:
    """Return the Git commit used for the training run."""

    github_sha = os.getenv("GITHUB_SHA")

    if github_sha:
        return github_sha

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT_DIR,
            text=True,
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def log_training_metadata(
    dataframe: pd.DataFrame,
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
    test_dataframe: pd.DataFrame,
    as_of: str | None = None,
) -> None:
    """Log data, configuration and split metadata to MLflow."""

    forecast_horizon = SETTINGS["target"]["forecast_horizon_hours"]

    label_buffer = SETTINGS["training"][
        "label_availability_buffer_hours"
    ]

    temporal_gap = forecast_horizon + label_buffer

    feature_store_settings = SETTINGS["feature_store"]

    feature_store_uri = (
        f"gs://{feature_store_settings['bucket_name']}/"
        f"{feature_store_settings['object_name']}"
    )

    mlflow.log_params(
        {
            "git_commit_sha": get_git_commit_sha(),
            "feature_store_uri": feature_store_uri,
            "feature_store_generation": (
                dataframe.attrs.get("feature_store_generation") or "unknown"
            ),
            "training_as_of": as_of or "latest",
            "github_run_id": os.getenv("GITHUB_RUN_ID") or "local",
            "github_run_attempt": os.getenv("GITHUB_RUN_ATTEMPT") or "local",
            "github_ref": os.getenv("GITHUB_REF") or "local",
            "github_repository": os.getenv("GITHUB_REPOSITORY") or "local",
            "github_workflow": os.getenv("GITHUB_WORKFLOW") or "local",
            "dataset_rows": len(dataframe),
            "feature_count": len(
                SETTINGS["features"]["model_columns"]
            ),
            "forecast_horizon_hours": forecast_horizon,
            "label_availability_buffer_hours": label_buffer,
            "temporal_gap_hours": temporal_gap,
            "temporal_gap_removed_rows": (
                len(dataframe)
                - len(train_dataframe)
                - len(validation_dataframe)
                - len(test_dataframe)
            ),
        }
    )

    # Log the exact boundaries of each dataset.
    for name, split_dataframe in [
        ("train", train_dataframe),
        ("validation", validation_dataframe),
        ("test", test_dataframe),
    ]:
        mlflow.log_params(
            {
                f"{name}_rows": len(split_dataframe),
                f"{name}_start": (
                    split_dataframe["target_timestamp"]
                    .min()
                    .isoformat()
                ),
                f"{name}_end": (
                    split_dataframe["target_timestamp"]
                    .max()
                    .isoformat()
                ),
            }
        )

    # Store the configuration used for this training run.
    mlflow.log_dict(
        SETTINGS,
        "reproducibility/settings.json",
    )

    # Store the locked dependency versions.
    mlflow.log_artifact(
        str(ROOT_DIR / "uv.lock"),
        artifact_path="reproducibility",
    )

    # Preserve the exact prepared dataset used for splitting.
    with TemporaryDirectory() as temporary_directory:

        snapshot_path = (
            Path(temporary_directory)
            / "training_dataset.parquet"
        )

        dataframe.to_parquet(
            snapshot_path,
            index=False,
        )

        dataset_sha256 = hashlib.sha256(
            snapshot_path.read_bytes()
        ).hexdigest()

        mlflow.log_param(
            "dataset_sha256",
            dataset_sha256,
        )

        mlflow.log_artifact(
            str(snapshot_path),
            artifact_path="reproducibility",
        )
