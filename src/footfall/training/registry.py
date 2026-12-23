import os

import pandas as pd

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.sklearn import load_model
from sklearn.metrics import mean_absolute_error


MODEL_NAME = "zurich-footfall-model"
CHAMPION_ALIAS = "champion"


def registration_enabled() -> bool:
    """Allow model registration only in the production training workflow."""

    return (
        os.getenv("GITHUB_ACTIONS") == "true"
        and os.getenv("FOOTFALL_REGISTER_MODEL") == "true"
    )


def get_current_champion(client: MlflowClient):
    """Return the current champion, or None if no champion exists."""

    try:
        return client.get_model_version_by_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
        )

    except MlflowException as error:

        if error.error_code not in {
            "RESOURCE_DOES_NOT_EXIST",
            "INVALID_PARAMETER_VALUE",
        }:
            raise

        try:
            registered_model = client.get_registered_model(
                MODEL_NAME
            )

        except MlflowException as model_error:

            if model_error.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None

            raise

        if CHAMPION_ALIAS in registered_model.aliases:
            raise

        return None


def is_traceable_champion(client: MlflowClient, champion) -> bool:
    """Check that the incumbent has the required production provenance."""

    if not champion.run_id:
        return False

    run = client.get_run(champion.run_id)
    params = run.data.params
    required = [
        "git_commit_sha",
        "dataset_sha256",
        "feature_store_generation",
        "train_start",
        "train_end",
        "validation_start",
        "validation_end",
        "test_start",
        "test_end",
        "github_run_id",
        "github_repository",
        "p10_model_uri",
        "p50_model_uri",
        "p90_model_uri",
    ]

    return (
        run.info.status == "FINISHED"
        and params.get("registration_enabled", "").lower() == "true"
        and params.get("github_ref") == "refs/heads/main"
        and all(params.get(key) not in (None, "", "unknown", "local") for key in required)
    )


def promote_if_best(
    model_version: int,
    candidate_validation_mae: float,
    baseline_validation_mae: float,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    replace_untraceable_champion: bool = False,
) -> tuple[bool, float | None]:
    """Promote a candidate if it beats the baseline and champion."""

    client = MlflowClient()

    champion = get_current_champion(client)

    # The first model must also beat the baseline.
    if champion is None:

        if not candidate_validation_mae < baseline_validation_mae:
            return False, None

        client.set_registered_model_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
            str(model_version),
        )

        return True, None

    champion_model = load_model(
        f"models:/{MODEL_NAME}/{champion.version}"
    )

    champion_predictions = champion_model.predict(
        X_validation
    )

    champion_validation_mae = mean_absolute_error(
        y_validation,
        champion_predictions,
    )

    # A one-time migration may replace an ineligible legacy champion.
    # It still requires beating the baseline, and the old MAE is recorded.
    migration = (
        replace_untraceable_champion
        and not is_traceable_champion(client, champion)
    )

    if (
        candidate_validation_mae < baseline_validation_mae
        and (candidate_validation_mae < champion_validation_mae or migration)
    ):
        if migration:
            print(
                "Replacing legacy champion without complete production provenance. "
                f"Previous version: {champion.version}."
            )

        client.set_registered_model_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
            str(model_version),
        )

        return True, champion_validation_mae

    return False, champion_validation_mae


def evaluate_current_champion(
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[str, str | None, float] | None:
    """Evaluate the active champion on the current test dataset."""

    client = MlflowClient()

    champion = get_current_champion(client)

    if champion is None:
        return None

    champion_model = load_model(
        f"models:/{MODEL_NAME}/{champion.version}"
    )

    predictions = champion_model.predict(
        X_test
    )

    test_mae = mean_absolute_error(
        y_test,
        predictions,
    )

    return (
        str(champion.version),
        champion.run_id,
        float(test_mae),
    )
