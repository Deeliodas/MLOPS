from datetime import date

import pandas as pd

from footfall.common.config import SETTINGS
from footfall.features.store import load_feature_store


def load_training_data(as_of: str | None = None) -> pd.DataFrame:
    """Load and prepare verified, complete rows for model training."""

    dataframe = load_feature_store()
    generation = dataframe.attrs.get("feature_store_generation")

    model_columns = SETTINGS["features"]["model_columns"]

    required_columns = [
        "target_timestamp",
        *model_columns,
        "target_pedestrians",
        "target_unverified",
    ]

    missing_columns = set(required_columns) - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required training columns: {sorted(missing_columns)}"
        )

    if as_of is not None:
        # Include target timestamps up to the end of the given UTC date.
        cutoff = pd.Timestamp(date.fromisoformat(as_of), tz="UTC") + pd.Timedelta(days=1)
        dataframe = dataframe[dataframe["target_timestamp"] < cutoff].copy()

    # Keep only rows for which the true pedestrian count is already known.
    dataframe = dataframe[
        dataframe["target_pedestrians"].notna()
    ].copy()

    #Use only verified pedestrian counts as training targets.
    dataframe = dataframe[
        dataframe["target_unverified"].eq(False).fillna(False)
    ].copy()

    #Remove rows with incomplete model features.
    dataframe = dataframe.dropna(
        subset=model_columns
    ).copy()

    dataframe = dataframe.sort_values(
        "target_timestamp"
    ).reset_index(drop=True)

    result = dataframe[required_columns].copy()
    result.attrs["feature_store_generation"] = generation
    return result


def ensure_training_data_fresh(
    dataframe: pd.DataFrame,
    reference_timestamp: pd.Timestamp | None = None,
) -> None:
    """Reject current training when the latest usable label is too old."""

    now = (
        pd.Timestamp.now(tz="UTC")
        if reference_timestamp is None
        else reference_timestamp
    )
    latest_label = dataframe["target_timestamp"].max()
    max_age = pd.Timedelta(
        hours=SETTINGS["training"]["max_label_age_hours"]
    )

    if pd.isna(latest_label) or now - latest_label > max_age:
        raise ValueError(
            f"Training data is stale: newest usable label {latest_label}, "
            f"maximum age {max_age}. Run the feature pipeline first."
        )

    print(f"Latest usable label: {latest_label} (age: {now - latest_label}).")





def split_training_data(
    dataframe: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Split data chronologically with a temporal gap between datasets."""

    train_fraction = SETTINGS["training"]["train_fraction"]
    validation_fraction = SETTINGS["training"]["validation_fraction"]

    forecast_horizon = SETTINGS["target"]["forecast_horizon_hours"]
    label_buffer = SETTINGS["training"]["label_availability_buffer_hours"]

    if train_fraction <= 0:
        raise ValueError(
            "training.train_fraction must be greater than 0."
        )

    if validation_fraction <= 0:
        raise ValueError(
            "training.validation_fraction must be greater than 0."
        )

    if train_fraction + validation_fraction >= 1:
        raise ValueError(
            "Train and validation fractions must sum to less than 1."
        )

    if label_buffer < 0:
        raise ValueError(
            "Label availability buffer must not be negative."
        )

    temporal_gap = pd.Timedelta(
        hours=forecast_horizon + label_buffer
    )

    train_end = int(
        len(dataframe) * train_fraction
    )

    validation_end = int(
        len(dataframe)
        * (train_fraction + validation_fraction)
    )

    train_dataframe = dataframe.iloc[
        :train_end
    ].copy()

    validation_dataframe = dataframe.iloc[
        train_end:validation_end
    ].copy()

    test_dataframe = dataframe.iloc[
        validation_end:
    ].copy()

    if (
        train_dataframe.empty
        or validation_dataframe.empty
        or test_dataframe.empty
    ):
        raise ValueError(
            "Train/validation/test split produced an empty dataset."
        )

    if (
        train_dataframe["target_timestamp"].max()
        >= validation_dataframe["target_timestamp"].min()
    ):
        raise ValueError(
            "Training and validation data overlap in time."
        )

    if (
        validation_dataframe["target_timestamp"].max()
        >= test_dataframe["target_timestamp"].min()
    ):
        raise ValueError(
            "Validation and test data overlap in time."
        )

    # Remove training targets that would not yet be available
    # at the first validation prediction time.
    train_cutoff = (
        validation_dataframe["target_timestamp"].min()
        - temporal_gap
    )

    train_dataframe = train_dataframe[
        train_dataframe["target_timestamp"] < train_cutoff
    ].copy()

    # Allow validation labels to become available before
    # the first test prediction time.
    validation_cutoff = (
        test_dataframe["target_timestamp"].min()
        - temporal_gap
    )

    validation_dataframe = validation_dataframe[
        validation_dataframe["target_timestamp"]
        < validation_cutoff
    ].copy()

    if (
        train_dataframe.empty
        or validation_dataframe.empty
        or test_dataframe.empty
    ):
        raise ValueError(
            "Temporal gap produced an empty dataset."
        )

    return (
        train_dataframe,
        validation_dataframe,
        test_dataframe,
    )
