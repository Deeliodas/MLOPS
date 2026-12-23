import argparse
import os

import mlflow

from footfall.common.config import SETTINGS

from footfall.training.data import (
    load_training_data,
    ensure_training_data_fresh,
    split_training_data,
)

from footfall.training.model import (
    split_features_and_target,
    train_model,
    train_quantile_models,
)

from footfall.training.baseline import evaluate_seasonal_naive

from footfall.training.evaluate import (
    evaluate_model,
    evaluate_quantile_models,
)

from footfall.training.reproducibility import log_training_metadata

from footfall.training.registry import (
    promote_if_best,
    registration_enabled,
    evaluate_current_champion,
)


def run_training_pipeline(
    as_of: str | None = None,
    replace_untraceable_champion: bool = False,
) -> None:
    """Run the complete model training and evaluation pipeline."""

    mlflow.set_experiment(
        "zurich-footfall-training"
    )

    dataframe = load_training_data(as_of=as_of)

    if as_of is None:
        ensure_training_data_fresh(dataframe)

    # Historical replays and local runs are never production candidates.
    allow_registration = registration_enabled() and as_of is None

    if replace_untraceable_champion and not allow_registration:
        raise ValueError("Champion migration requires the production workflow.")

    if allow_registration and (
        not dataframe.attrs.get("feature_store_generation")
        or not os.getenv("GITHUB_RUN_ID")
        or not os.getenv("GITHUB_SHA")
        or not os.getenv("GITHUB_REPOSITORY")
        or os.getenv("GITHUB_REF") != "refs/heads/main"
    ):
        raise ValueError("Production training requires a pinned data generation and GitHub run metadata.")

    (
        train_dataframe,
        validation_dataframe,
        test_dataframe,
    ) = split_training_data(
        dataframe
    )

    X_train, y_train = split_features_and_target(
        train_dataframe
    )

    X_validation, y_validation = split_features_and_target(
        validation_dataframe
    )

    X_test, y_test = split_features_and_target(
        test_dataframe
    )

    with mlflow.start_run():

        log_training_metadata(
            dataframe=dataframe,
            train_dataframe=train_dataframe,
            validation_dataframe=validation_dataframe,
            test_dataframe=test_dataframe,
            as_of=as_of,
        )

        # Train the point prediction model.
        model = train_model(
            X_train,
            y_train,
        )

        # Train the quantile models.
        quantile_models = train_quantile_models(
            X_train,
            y_train,
        )

        # Validation evaluation.
        validation_metrics = evaluate_model(
            model,
            X_validation,
            y_validation,
        )

        validation_baseline_metrics = evaluate_seasonal_naive(
            validation_dataframe
        )

        validation_quantile_metrics = evaluate_quantile_models(
            quantile_models,
            X_validation,
            y_validation,
        )

        # Test evaluation.
        test_metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        test_baseline_metrics = evaluate_seasonal_naive(
            test_dataframe
        )

        test_quantile_metrics = evaluate_quantile_models(
            quantile_models,
            X_test,
            y_test,
        )

        # Log training configuration.
        mlflow.log_params(
            {
                "model_type": "HistGradientBoostingRegressor",
                **SETTINGS["training"]["model"],
                "train_fraction": SETTINGS["training"]["train_fraction"],
                "validation_fraction": SETTINGS["training"]["validation_fraction"],
                "test_fraction": (
                    1
                    - SETTINGS["training"]["train_fraction"]
                    - SETTINGS["training"]["validation_fraction"]
                ),
                **{
                    f"{name}_quantile": value
                    for name, value in SETTINGS["training"]["quantiles"].items()
                },
            }
        )

        # Log evaluation metrics.
        mlflow.log_metrics(
            {
                "validation_mae": validation_metrics["mae"],
                "validation_baseline_mae": (
                    validation_baseline_metrics["mae"]
                ),
                "test_mae": test_metrics["mae"],
                "test_baseline_mae": (
                    test_baseline_metrics["mae"]
                ),
                "validation_p10_pinball_loss": (
                    validation_quantile_metrics["p10_pinball_loss"]
                ),
                "validation_p50_pinball_loss": (
                    validation_quantile_metrics["p50_pinball_loss"]
                ),
                "validation_p90_pinball_loss": (
                    validation_quantile_metrics["p90_pinball_loss"]
                ),
                "validation_p10_p90_coverage": (
                    validation_quantile_metrics["p10_p90_coverage"]
                ),
                "validation_ordered_fraction": (
                    validation_quantile_metrics["ordered_fraction"]
                ),
                "test_p10_pinball_loss": (
                    test_quantile_metrics["p10_pinball_loss"]
                ),
                "test_p50_pinball_loss": (
                    test_quantile_metrics["p50_pinball_loss"]
                ),
                "test_p90_pinball_loss": (
                    test_quantile_metrics["p90_pinball_loss"]
                ),
                "test_p10_p90_coverage": (
                    test_quantile_metrics["p10_p90_coverage"]
                ),
                "test_ordered_fraction": (
                    test_quantile_metrics["ordered_fraction"]
                ),
            }
        )

        mlflow.log_params(
            {
                "registration_enabled": allow_registration,
                "replace_untraceable_champion": replace_untraceable_champion,
            }
        )

        # Log the point prediction model.
        logged_model = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=(
                "zurich-footfall-model"
                if allow_registration
                else None
            ),
            skops_trusted_types=[
                (
                    "sklearn.ensemble._hist_gradient_boosting."
                    "predictor.TreePredictor"
                ),
            ],
        )

        mlflow.log_param("candidate_model_uri", logged_model.model_uri)

        if allow_registration:
            mlflow.log_param(
                "candidate_version", logged_model.registered_model_version
            )

        # Persist exact quantile-model URIs to link them with this point model.
        for name, quantile_model in quantile_models.items():
            quantile_info = mlflow.sklearn.log_model(
                sk_model=quantile_model,
                name=f"{name}_model",
                skops_trusted_types=[
                    (
                        "sklearn.ensemble._hist_gradient_boosting."
                        "predictor.TreePredictor"
                    ),
                ],
            )

            mlflow.log_param(f"{name}_model_uri", quantile_info.model_uri)

        champion_validation_mae = None
        promoted = False

        # Promote only in the production workflow.
        if allow_registration:

            promoted, champion_validation_mae = promote_if_best(
                model_version=logged_model.registered_model_version,
                candidate_validation_mae=validation_metrics["mae"],
                baseline_validation_mae=validation_baseline_metrics["mae"],
                X_validation=X_validation,
                y_validation=y_validation,
                replace_untraceable_champion=replace_untraceable_champion,
            )

            if champion_validation_mae is not None:
                mlflow.log_metric(
                    "champion_validation_mae",
                    champion_validation_mae,
                )

            if promoted:
                print(
                    f"Model version "
                    f"{logged_model.registered_model_version} "
                    f"promoted to champion."
                )
            else:
                print(
                    f"Model version "
                    f"{logged_model.registered_model_version} "
                    f"not promoted."
                )

        else:
            print(
                "Model registration and champion promotion disabled."
            )

        mlflow.log_param("promoted_to_champion", promoted)

        # Evaluate the active champion after model selection.
        champion_result = evaluate_current_champion(
            X_test,
            y_test,
        )

        if champion_result is not None:

            (
                champion_version,
                champion_run_id,
                champion_test_mae,
            ) = champion_result

            mlflow.log_param(
                "champion_version",
                champion_version,
            )

            if champion_run_id is not None:
                mlflow.log_param(
                    "champion_run_id",
                    champion_run_id,
                )

            mlflow.log_metric(
                "champion_test_mae",
                champion_test_mae,
            )

            print(
                f"Active champion version: {champion_version}"
            )

            print(
                f"Active champion test MAE: {champion_test_mae:.2f}"
            )

        else:
            mlflow.log_param(
                "champion_version",
                "none",
            )

            print(
                "No champion available for test evaluation."
            )

        print(
            f"Training rows: {len(train_dataframe)}"
        )

        print(
            f"Validation rows: {len(validation_dataframe)}"
        )

        print(
            f"Test rows: {len(test_dataframe)}"
        )

        print(
            f"Validation baseline MAE: "
            f"{validation_baseline_metrics['mae']:.2f}"
        )

        print(
            f"Validation model MAE: "
            f"{validation_metrics['mae']:.2f}"
        )

        if champion_validation_mae is not None:
            print(
                f"Previous champion MAE on same validation data: "
                f"{champion_validation_mae:.2f}"
            )

        print(
            f"Test baseline MAE: "
            f"{test_baseline_metrics['mae']:.2f}"
        )

        print(
            f"Test model MAE: "
            f"{test_metrics['mae']:.2f}"
        )

        print(
            f"Validation P10-P90 coverage: "
            f"{validation_quantile_metrics['p10_p90_coverage']:.4f}"
        )

        print(
            f"Validation ordered fraction: "
            f"{validation_quantile_metrics['ordered_fraction']:.4f}"
        )

        print(
            f"Test P10-P90 coverage: "
            f"{test_quantile_metrics['p10_p90_coverage']:.4f}"
        )

        print(
            f"Test ordered fraction: "
            f"{test_quantile_metrics['ordered_fraction']:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the footfall model.")
    parser.add_argument(
        "--as-of",
        help="Use target timestamps up to this UTC date (YYYY-MM-DD); no promotion.",
    )
    parser.add_argument(
        "--replace-untraceable-champion",
        action="store_true",
        help="Explicitly allow replacement of a legacy champion with missing provenance.",
    )
    args = parser.parse_args()
    run_training_pipeline(
        as_of=args.as_of,
        replace_untraceable_champion=args.replace_untraceable_champion,
    )


if __name__ == "__main__":
    main()
