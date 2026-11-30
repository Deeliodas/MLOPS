# Zurich Footfall Forecast

An MLOps project for forecasting hourly pedestrian traffic at **Bahnhofstrasse (Mitte), Zurich**.

The system follows a **Feature–Training–Inference (FTI)** architecture and predicts pedestrian traffic **24 hours ahead**.

At the current **MS3 milestone**, the project contains:

- Automated live data ingestion
- Historical feature backfill
- Persistent feature storage on Google Cloud Storage
- Scheduled feature generation
- Automatic label backfill
- Reproducible model training and evaluation
- Seasonal-naive baseline evaluation
- P10 / P50 / P90 quantile forecasts
- MLflow experiment tracking with DagsHub
- MLflow Model Registry
- Champion model promotion
- Scheduled automatic retraining
- Automated tests
- Reproducible dependency management with `uv`

The inference pipeline and user-facing application are planned for MS4.

---

## Project Goal

The goal is to predict the hourly number of pedestrians passing:

**Bahnhofstrasse (Mitte), Zurich**

with a forecast horizon of:

**24 hours ahead**

The main use case is to provide a next-day pedestrian forecast that could support operational decisions such as shop staffing.

The project target is:

```text
MAE <= 200 pedestrians/hour
```

The machine-learning model is evaluated against a seasonal-naive baseline that predicts the pedestrian count from the same hour one week earlier.

---

## FTI Architecture

```mermaid
flowchart LR
    A[Hystreet Pedestrian Data] --> B[Feature Pipeline]
    C[Open-Meteo Forecasts] --> B

    B --> D[Google Cloud Storage Feature Store]

    D --> E[Training Pipeline]

    E --> F[MLflow / DagsHub]
    E --> G[Model Registry]

    G --> H[Champion Model]

    H --> I[Inference Pipeline - MS4]
    D --> I

    J[GitHub Actions] --> B
    J --> E
```

The three main parts are:

1. **Feature Pipeline**  
   Retrieves live data, builds historical and live features, and stores them in GCS.

2. **Training Pipeline**  
   Reads the feature store, trains and evaluates models, logs experiments, and registers the best model.

3. **Inference Pipeline**  
   Planned for MS4. It will load the champion model and produce live forecasts.

---

# Data Sources

## Hystreet / Open Data Zurich

Pedestrian measurements are loaded from the public Hystreet pedestrian-frequency dataset published by the City of Zurich.

Configured location:

```text
Location ID:   329
Location name: Bahnhofstrasse (Mitte)
```

The ingestion pipeline:

1. Downloads the current Hystreet dataset.
2. Filters it to Bahnhofstrasse (Mitte).
3. Converts timestamps to UTC.
4. Sorts observations chronologically.
5. Checks duplicate timestamps.
6. Validates hourly continuity.
7. Preserves the Hystreet verification status.

The Hystreet source contains observations going back to 2021.

---

## Open-Meteo Weather Forecasts

Weather features are retrieved from Open-Meteo using the configured:

```text
Model: dwd_icon_d2
```

Three weather features are used:

```text
forecast_temperature
forecast_precipitation
forecast_weather_code
```

### Historical Weather

Historical training data uses the Open-Meteo **Previous Runs API**.

The configured variables use:

```text
*_previous_day1
```

which represents weather forecasts from approximately 24 hours before the target time.

This is important because training should use weather information that would have been available at prediction time instead of observed future weather.

### Live Weather

The live pipeline uses the current Open-Meteo Forecast API and selects weather values for each future target hour.

The live weather forecast can have a different effective lead time depending on when the pipeline runs.

To make this difference transparent, newly generated live feature rows store the following metadata:

```text
weather_forecast_product
weather_forecast_retrieved_at
weather_forecast_lead_hours
```

For example:

```text
weather_forecast_product        open_meteo_live_forecast
weather_forecast_retrieved_at   2026-11-29 10:10 UTC
weather_forecast_lead_hours     23.82
```

`weather_forecast_retrieved_at` describes when this pipeline retrieved the forecast. It is not assumed to be the internal initialization time of the weather model.

Historical backfills use:

```text
weather_forecast_product = open_meteo_previous_runs_day1
weather_forecast_lead_hours = 24.0
```

The weather metadata columns are audit metadata and are **not model features**.

---

# Historical Data Availability

Although Hystreet pedestrian counts are available from 2021, the archived Open-Meteo forecasts used by this project are only available from:

```text
2024-01-20
```

Therefore, pedestrian observations before this date cannot be used for the current training dataset because equivalent historical day-ahead weather forecasts are unavailable.

This means that a substantial part of the raw Hystreet history is intentionally excluded rather than replacing forecast weather with observed weather.

A small number of historical rows also contain missing weather values. These rows remain in the feature store but are removed when constructing the clean training dataset.

---

# Time Handling

All technical timestamps used for:

- joins
- lags
- targets
- storage
- weather matching

are handled internally in:

```text
UTC
```

Calendar features are calculated in:

```text
Europe/Zurich
```

This keeps local hour, weekday, weekend, holidays, events, and daylight-saving-time behavior correct.

---

# Feature Engineering

For a prediction timestamp `t`, the target is:

```text
target_timestamp = t + 24 hours
```

The model therefore predicts pedestrian traffic exactly 24 hours into the future.

## Model Feature Whitelist

The model uses one fixed feature whitelist defined in:

```text
config/settings.yaml
```

The model features are:

```text
target_hour
target_day_of_week
target_is_weekend
target_month

pedestrians_lag_24h
pedestrians_lag_168h

pedestrians_mean_3h_lag24h
pedestrians_mean_6h_lag24h
pedestrians_mean_24h_lag24h

forecast_temperature
forecast_precipitation
forecast_weather_code

target_is_holiday
target_is_street_parade_impact
target_is_sechselaeuten
```

Raw input columns are not automatically passed to the model.

This reduces the risk of accidental leakage and ensures that training and live inference use the same model schema.

---

## Pedestrian Lag Features

Two lag features are used:

```text
pedestrians_lag_24h
pedestrians_lag_168h
```

### 24-hour lag

For prediction time `t`:

```text
pedestrians_lag_24h = pedestrian count at t - 24h
```

### Weekly lag

The weekly lag is defined relative to the **target timestamp**:

```text
pedestrians_lag_168h
=
pedestrian count 168 hours before target_timestamp
```

Because:

```text
target_timestamp = prediction timestamp + 24h
```

the value is available at prediction time.

This corrected weekly lag is also used as the seasonal-naive baseline.

Only verified pedestrian observations are allowed to enter lag and rolling features.

---

## Rolling Features

The model uses:

```text
pedestrians_mean_3h_lag24h
pedestrians_mean_6h_lag24h
pedestrians_mean_24h_lag24h
```

These rolling windows use only verified observations and end sufficiently far before the target to avoid future information.

---

## Calendar Features

Calendar features are generated for the future target timestamp:

```text
target_hour
target_day_of_week
target_is_weekend
target_month
```

---

## Holiday Feature

Public holidays for Zurich are represented by:

```text
target_is_holiday
```

The implementation uses the Python `holidays` package with:

```text
Country: CH
Subdivision: ZH
```

---

## Event Features

The project currently contains dedicated flags for:

```text
target_is_street_parade_impact
target_is_sechselaeuten
```

The relevant dates are configured centrally in:

```text
config/settings.yaml
```

---

# Training Target

The supervised target is:

```text
target_pedestrians
```

It represents the observed pedestrian count at:

```text
target_timestamp
```

The pipeline additionally stores:

```text
target_unverified
```

Only verified targets are allowed into model training.

---

# Persistent Feature Store

The project uses one persistent Parquet dataset stored on **Google Cloud Storage**:

```text
gs://zurich-footfall-feature-store/features/footfall_features.parquet
```

The key is:

```text
target_timestamp
```

Instead of generating disconnected local snapshots, both historical and live pipeline executions update the same persistent dataset.

Incoming rows are upserted by `target_timestamp`.

This means:

- existing feature rows are preserved
- new target timestamps are appended
- existing rows can later receive a verified label
- the training pipeline always reads the current feature-store state

---

# Label Backfill

Live feature rows are created before their future pedestrian target is known.

For example:

```text
target_timestamp   = tomorrow 14:00
target_pedestrians = missing
```

Once Hystreet later provides a verified observation for that target timestamp, a subsequent feature-pipeline run adds the target:

```text
target_pedestrians = verified observed count
target_unverified  = False
```

This process is called **label backfill**.

It allows live feature rows to automatically become future training examples.

The label backfill runs whenever the live feature pipeline executes.

Only verified Hystreet counts are used.

---

# Live Feature Generation

A live feature-pipeline run creates feature rows for **all target hours of the next local day**.

The day is determined from the actual current time rather than the newest Hystreet timestamp because the Hystreet source can lag behind real time.

For a normal 24-hour day, one run creates:

```text
24 live feature rows
```

The target hours cover the complete next day in:

```text
Europe/Zurich
```

The live pipeline also verifies that all required target weather values are available before storing the rows.

---

# Data Quality and Reliability

The pipelines validate:

- required source columns
- duplicate timestamps
- hourly continuity
- feature schema
- target timestamps
- verified target status
- missing required weather values
- live target-hour coverage

Network requests use retries with backoff.

For example, temporary Open-Meteo failures are retried multiple times before the pipeline fails.

A scheduled run may still fail when an external API remains unreachable after all retry attempts. A later scheduled run can recover automatically without a code change.

---

# Seasonal-Naive Baseline

The baseline predicts:

```text
prediction(target hour)
=
observed pedestrian count at the same hour one week earlier
```

using:

```text
pedestrians_lag_168h
```

The current MS3 feature-store baseline statistics are:

| Metric | Value |
|---|---:|
| Verified labeled rows | 24,456 |
| Baseline rows | 24,456 |
| Seasonal-naive MAE | **327.19** |
| Mean hourly pedestrian count | **1,592.66** |
| Peak hourly pedestrian count | **15,050** |

These values provide context for the project success target of:

```text
MAE <= 200
```

---

# Training Pipeline

The MS3 training pipeline is implemented under:

```text
src/footfall/training/
```

It performs the following process:

```text
GCS Feature Store
        |
        v
Load verified complete rows
        |
        v
Chronological split
        |
        +--> 70% Training
        |
        +--> 15% Validation
        |
        +--> 15% Test
        |
        v
Train point model
        |
        v
Train P10 / P50 / P90 models
        |
        v
Evaluate candidate
        |
        v
Log MLflow experiment
        |
        v
Register candidate model
        |
        v
Compare candidate with champion
        |
        v
Promote better model
```

The test set is not used to decide which model becomes champion.

---

# Leakage-Safe Data Split

The data is sorted chronologically before splitting.

The split is:

```text
70% training
15% validation
15% test
```

This is intentionally not a random split.

Older observations are used for training and newer observations are used for validation and testing.

This better reflects the real forecasting setting and avoids training on data that occurs after validation or test observations.

As the feature store grows, the chronological split boundaries move automatically.

---

# Main Model

The point-forecast model is:

```text
HistGradientBoostingRegressor
```

with:

```text
loss          = absolute_error
max_iter      = 200
learning_rate = 0.05
random_state  = 42
```

The fixed random state supports reproducibility.

The main evaluation metric is:

```text
Mean Absolute Error (MAE)
```

---

# Probabilistic Forecasts

In addition to the point forecast, the project trains three quantile models:

```text
P10
P50
P90
```

These provide an uncertainty interval rather than only one point estimate.

Conceptually:

```text
P10 = low-demand scenario
P50 = median forecast
P90 = high-demand scenario
```

The P10–P90 interval represents a nominal 80% prediction interval.

The pipeline evaluates:

- P10 pinball loss
- P50 pinball loss
- P90 pinball loss
- P10–P90 empirical coverage
- fraction of rows where P10 <= P50 <= P90

---

# Latest MS3 Reference Training Run

A successful MS3 training run produced:

```text
Training rows:   17,066
Validation rows:  3,657
Test rows:        3,657
```

## Point Forecast Results

| Dataset | Seasonal-naive MAE | Model MAE |
|---|---:|---:|
| Validation | 342.18 | **206.63** |
| Test | 279.78 | **184.89** |

The independent test-set result:

```text
MAE = 184.89
```

beats both:

```text
Seasonal-naive test baseline = 279.78
Project target               = 200
```

The test set remains independent of champion selection.

---

## Quantile Results

| Metric | Validation | Test |
|---|---:|---:|
| P10–P90 coverage | 76.29% | 78.92% |
| Ordered fraction | 97.92% | 98.91% |

The empirical test coverage of the nominal 80% P10–P90 interval is:

```text
78.92%
```

---

# Experiment Tracking

Experiment tracking is implemented with:

```text
MLflow
```

and hosted remotely using:

```text
DagsHub
```

The MLflow experiment is:

```text
zurich-footfall-training
```

Each training run logs:

- model configuration
- split fractions
- validation MAE
- test MAE
- validation baseline MAE
- test baseline MAE
- quantile pinball losses
- prediction-interval coverage
- quantile ordering metrics
- trained model artifacts
- P10 / P50 / P90 artifacts

---

# Model Registry

The point model is registered as:

```text
zurich-footfall-model
```

The production candidate is managed using the MLflow alias:

```text
champion
```

Every new training run creates a registered candidate model version.

---

# Champion Promotion

Champion selection uses the **validation set only**.

The current candidate and the existing champion are both evaluated on the **same current validation dataset**.

This avoids comparing metrics from different historical validation windows.

The promotion logic is:

```text
candidate validation MAE
        vs.
champion validation MAE
on the same validation rows
```

If:

```text
candidate MAE < champion MAE
```

the `champion` alias is moved to the new model version.

Otherwise, the previous champion remains unchanged.

The test set is not used for model selection.

In the MS3 reference run:

```text
Candidate validation MAE: 206.63
Previous champion MAE:    207.55
```

Therefore the candidate was better and:

```text
Model version 5 promoted to champion.
```

This version number represents the reference run and can change after future scheduled retraining runs.

---

# Automated Feature Pipeline

The feature pipeline is defined in:

```text
.github/workflows/feature_pipeline.yml
```

It runs approximately every three hours.

The workflow:

```text
Checkout repository
        |
        v
Set up Python
        |
        v
Install uv
        |
        v
Install locked dependencies
        |
        v
Run tests
        |
        v
Authenticate to Google Cloud
        |
        v
Run live feature pipeline
        |
        v
Update persistent GCS feature store
```

Google Cloud authentication from GitHub Actions uses **Workload Identity Federation**.

No long-lived Google service-account private key is stored in the repository.

The workflow can also be triggered manually through GitHub Actions.

---

# Automated Retraining

The training workflow is defined in:

```text
.github/workflows/training_pipeline.yml
```

It supports:

```text
scheduled retraining
+
manual workflow_dispatch
```

The scheduled training pipeline runs weekly on Monday morning.

Its main steps are:

```text
Checkout repository
        |
        v
Set up Python
        |
        v
Install uv
        |
        v
Install locked dependencies
        |
        v
Run tests
        |
        v
Authenticate to GCP
        |
        v
Read GCS feature store
        |
        v
Train and evaluate models
        |
        v
Log experiment to MLflow / DagsHub
        |
        v
Register candidate
        |
        v
Compare with champion
        |
        v
Promote if better
```

---

# Running the Feature Pipeline Locally

## Live Pipeline

```bash
uv run python -m footfall.features.pipeline live
```

The command:

1. loads Hystreet observations
2. backfills newly verified labels
3. determines the next local day
4. loads required live weather forecasts
5. creates all target-hour features
6. validates the data
7. upserts the rows into GCS

---

## Historical Backfill

Example:

```bash
uv run python -m footfall.features.pipeline backfill \
  --start-date 2024-01-20 \
  --end-date 2026-10-31
```

The selected historical rows are written to the same persistent GCS feature store.

---

# Running the Training Pipeline Locally

Run:

```bash
uv run python -m footfall.training.pipeline
```

The command requires:

- access to the GCS feature store
- configured MLflow/DagsHub credentials

The training pipeline reads the existing features from GCS. It does not recompute feature engineering.

---

# Google Cloud Authentication

The persistent feature store is private.

For local development, Google Application Default Credentials can be configured with:

```bash
gcloud auth application-default login
```

The project uses keyless authentication in GitHub Actions through Google Cloud Workload Identity Federation.

Long-lived service-account key JSON files are not required for CI.

---

# MLflow / DagsHub Authentication

Remote MLflow tracking requires:

```text
MLFLOW_TRACKING_URI
MLFLOW_TRACKING_USERNAME
MLFLOW_TRACKING_PASSWORD
```

`MLFLOW_TRACKING_PASSWORD` contains the DagsHub access token and must never be committed.

A safe local pattern is:

```bash
export MLFLOW_TRACKING_URI="https://dagshub.com/<username>/MLOPS.mlflow"
export MLFLOW_TRACKING_USERNAME="<username>"

read -s "MLFLOW_TRACKING_PASSWORD?DagsHub token: "
echo
export MLFLOW_TRACKING_PASSWORD
```

Do not print the token to the terminal.

In GitHub Actions:

- non-secret MLflow configuration is stored as repository variables
- the DagsHub token is stored as a GitHub repository secret

No secret values belong in the repository.

---

# Testing

Run the complete test suite with:

```bash
uv run pytest -v
```

Tests cover important behavior including:

- target timestamp generation
- next-day live coverage
- target-relative weekly lag
- verified-only lag handling
- rolling features
- holiday features
- event features
- fixed model-feature schema
- live feature generation
- label backfill
- storage behavior
- training-data filtering
- chronological splitting
- model evaluation
- champion promotion logic

The registry tests use mocked MLflow components and do not require a real DagsHub connection.

---

# Reproducibility

The project uses:

- `pyproject.toml`
- `uv.lock`
- fixed model parameters
- `random_state=42`
- chronological data splitting
- central configuration
- automated tests
- persistent cloud feature storage
- MLflow experiment tracking
- registered model versions

to make model training reproducible and auditable.

Dependencies are installed with:

```bash
uv sync --locked
```

---

# Docker

The repository contains a Dockerfile for containerized execution.

Build the image with:

```bash
docker build -t zurich-footfall .
```

The project currently uses GitHub Actions directly for its scheduled feature and training pipelines.

Cloud storage and external experiment tracking mean that generated features and model metadata do not depend on the lifetime of a local container.

---

# Configuration

Central configuration is stored in:

```text
config/settings.yaml
```

It contains settings for:

- Hystreet data source
- sensor location
- forecast horizon
- model feature whitelist
- pedestrian lags
- rolling windows
- timezone
- weather provider
- weather model
- Open-Meteo endpoints
- holidays and events
- GCS feature store
- training split configuration

---

# Repository Structure

```text
MLOPS/
├── .github/
│   └── workflows/
│       ├── feature_pipeline.yml
│       └── training_pipeline.yml
│
├── config/
│   └── settings.yaml
│
├── docs/
│   ├── proposal.pdf
│   ├── ms2_summary.pdf
│   └── ms3_summary.pdf
│
├── src/
│   └── footfall/
│       ├── common/
│       │   ├── config.py
│       │   └── http.py
│       │
│       ├── features/
│       │   ├── build_features.py
│       │   ├── ingest.py
│       │   ├── ingest_weather.py
│       │   ├── pipeline.py
│       │   └── store.py
│       │
│       ├── training/
│       │   ├── baseline.py
│       │   ├── data.py
│       │   ├── evaluate.py
│       │   ├── model.py
│       │   ├── pipeline.py
│       │   └── registry.py
│       │
│       └── inference/
│
├── tests/
│   ├── test_build_features.py
│   ├── test_pipeline.py
│   ├── test_registry.py
│   └── ...
│
├── Dockerfile
├── pyproject.toml
├── README.md
└── uv.lock
```

`docs/ms3_summary.pdf` contains the MS3 milestone summary and the response to the MS2 reviewer feedback.

---

# Secrets and Security

Secrets must never be committed to Git.

Examples include:

```text
DagsHub access tokens
Google service-account keys
private keys
passwords
.env files containing credentials
```

The repository `.gitignore` excludes local secret files and generated authentication artifacts.

GitHub Actions uses:

- GitHub repository secrets for sensitive values
- repository variables for non-sensitive configuration
- Google Workload Identity Federation for short-lived GCP authentication

Before committing changes involving authentication or workflows, staged changes should be inspected for accidental credentials.

---

# Current Limitations

## Historical Weather Availability

Equivalent archived day-ahead weather forecasts are not available before:

```text
2024-01-20
```

Therefore earlier Hystreet observations cannot currently be used for equivalent leakage-safe training.

---

## Historical Missing Weather Values

A small number of historical rows have missing weather values.

These rows remain in the feature store for traceability but are removed by the training-data loader.

---

## Live vs Historical Forecast Timing

Historical training weather uses a fixed previous-day forecast.

Live weather comes from the current Forecast API, so the effective forecast lead varies depending on execution time.

The live pipeline now stores retrieval and lead-time metadata so this difference is visible and auditable.

The retrieval timestamp is not claimed to be the internal weather-model initialization timestamp.

---

## External API Availability

Hystreet and Open-Meteo are external dependencies.

Temporary failures are retried automatically, but a pipeline run can still fail if an external service remains unreachable after all retry attempts.

Because the feature pipeline is scheduled repeatedly, a later successful run can recover and update the persistent feature store.

---

## GitHub Actions Scheduling

GitHub Actions scheduling is best-effort.

A scheduled workflow may start later than its configured cron time.

---

## Inference Pipeline

MS3 implements the feature and training pipelines.

The inference pipeline, prediction persistence, user interface, deployment, and monitoring are planned for MS4.

---

# MS3 Implementation Status

Implemented for MS3:

- Persistent GCS feature store
- Upsert by `target_timestamp`
- Automatic live label backfill
- Complete next-day live feature generation
- Correct target-relative weekly lag
- Verified-only lag and rolling features
- Fixed model feature whitelist
- Weather validation
- HTTP retries with backoff
- Weather forecast audit metadata
- Leakage-safe chronological train/validation/test split
- Seasonal-naive baseline
- HistGradientBoosting point model
- P10 / P50 / P90 quantile models
- MLflow experiment tracking
- DagsHub remote tracking
- MLflow Model Registry
- Same-validation-data champion comparison
- Champion alias promotion
- Scheduled automatic retraining
- Automated GitHub Actions pipelines
- Keyless GitHub-to-GCP authentication
- Automated tests

---

# Milestone Roadmap

## MS1 – Project Proposal

Completed.

## MS2 – Feature Pipeline

Completed.

Main results:

- automated ingestion
- historical backfill
- feature engineering
- scheduled live pipeline
- initial feature storage

## MS3 – Training Pipeline

Current milestone.

Implemented:

- persistent cloud feature store
- automatic label updates
- reproducible training pipeline
- baseline evaluation
- probabilistic forecasts
- experiment tracking
- model registry
- champion selection
- scheduled retraining

## MS4 – Live System

Planned.

The final milestone will add:

- inference pipeline
- loading the current champion model
- persistent live predictions
- user interface
- cloud deployment
- monitoring and observability

---

# Summary

At MS3, the project now has two operational FTI components:

```text
Feature Pipeline
        |
        v
Persistent GCS Feature Store
        |
        v
Training Pipeline
        |
        v
MLflow / DagsHub
        |
        v
Model Registry
        |
        v
Champion Model
```

The current reference model achieves:

```text
Test MAE:              184.89
Seasonal-naive MAE:    279.78
Project target:        <= 200
```

The next milestone will connect the registered champion model to the live inference pipeline.