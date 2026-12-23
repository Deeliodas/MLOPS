import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from footfall.common.config import SETTINGS


def split_features_and_target(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate model features from the prediction target."""

    model_columns = SETTINGS["features"]["model_columns"]

    features = dataframe[model_columns].copy()

    target = dataframe["target_pedestrians"].copy()

    return features, target


def train_model(
    features: pd.DataFrame,
    target: pd.Series,
) -> HistGradientBoostingRegressor:
    """Train a reproducible gradient boosting regression model."""

    model = HistGradientBoostingRegressor(
        **SETTINGS["training"]["model"],
    )

    model.fit(
        features,
        target,
    )

    return model




def train_quantile_models(
    features: pd.DataFrame,
    target: pd.Series,
) -> dict[str, HistGradientBoostingRegressor]:
    """Train P10, P50, and P90 quantile regression models."""

    quantiles = SETTINGS["training"]["quantiles"]
    model_settings = {
        key: value
        for key, value in SETTINGS["training"]["model"].items()
        if key != "loss"
    }

    models = {}

    for name, quantile in quantiles.items():
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            **model_settings,
        )

        model.fit(
            features,
            target,
        )

        models[name] = model

    return models
