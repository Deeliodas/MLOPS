
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import mean_absolute_error


MODEL_NAME = "zurich-footfall-model"
CHAMPION_ALIAS = "champion"


def promote_if_best(
    model_version: int,
    candidate_validation_mae: float,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[bool, float | None]:
    """Promote a candidate if it beats the champion on current validation data."""

    client = MlflowClient()

    try:
        champion = client.get_model_version_by_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
        )

    except MlflowException as error:

        # Only handle errors that could indicate a missing alias.
        if error.error_code not in {
            "RESOURCE_DOES_NOT_EXIST",
            "INVALID_PARAMETER_VALUE",
        }:
            raise

        # Confirm that the registered model exists and
        # does not already have a champion alias.
        registered_model = client.get_registered_model(
            MODEL_NAME
        )

        if CHAMPION_ALIAS in registered_model.aliases:
            raise

        # No champion exists yet.
        client.set_registered_model_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
            str(model_version),
        )

        return True, None

    # Load the currently registered champion model.
    champion_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}/{champion.version}"
    )

    # Evaluate the champion on the same validation data
    # as the newly trained candidate.
    champion_predictions = champion_model.predict(
        X_validation
    )

    champion_validation_mae = mean_absolute_error(
        y_validation,
        champion_predictions,
    )

    # Only move the champion alias if the candidate is better.
    if candidate_validation_mae < champion_validation_mae:
        client.set_registered_model_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
            str(model_version),
        )

        return True, champion_validation_mae

    return False, champion_validation_mae
