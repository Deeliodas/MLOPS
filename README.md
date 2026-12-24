# Zurich Footfall Forecast

**Live dashboard:** [Zurich Footfall Forecast](https://zurich-footfall-1098174852521.europe-west6.run.app)  
**Demo video (MS4):** [Watch the demo](REPLACE_WITH_UNLISTED_VIDEO_URL)  
**Experiment tracking:** [DagsHub MLflow experiment](https://dagshub.com/Deeliodas/MLOPS.mlflow/#/experiments/0/runs?searchFilter=&orderByKey=attributes.start_time&orderByAsc=false&startTime=ALL&lifecycleFilter=Active&modelVersionFilter=All+Runs&datasetsFilter=W10%3D) · [Registered model](https://dagshub.com/Deeliodas/MLOPS.mlflow/#/models/zurich-footfall-model)

<!-- Replace REPLACE_WITH_UNLISTED_VIDEO_URL with the unlisted video URL before submission. -->

An MLOps project for forecasting hourly pedestrian traffic at **Bahnhofstrasse (Mitte), Zurich** (Hystreet sensor 329). The forecast is intended to support next-day operational decisions, such as shop staffing.

**Milestone:** MS4 — live system. The automated feature and training pipelines have run successfully, the traceable champion version 13 has produced its first next-day forecasts, and the Streamlit dashboard was deployed to Google Cloud Run on 23 December 2026. Verified live outcomes were not yet available at the first deployment; live accuracy and performance drift are evaluated as labels arrive.

The model uses a nominal 24-hour forecast horizon. The live feature pipeline prepares all hours of the next local calendar day; the actual lead time therefore depends on when the pipeline runs. The project has two performance targets on an out-of-time test set: MAE of at most 200 pedestrians per hour and at least 20% lower MAE than the weekly seasonal-naive baseline.

## 1. Architecture

The project follows the Feature–Training–Inference (FTI) architecture.

```mermaid
flowchart LR
    A[Hystreet / Open Data Zurich] --> C[Feature pipeline]
    B[Open-Meteo] --> C
    C --> D[(GCS Feature Store)]
    D --> E[Training pipeline]
    E --> F[MLflow / DagsHub]
    E --> G[Model Registry]
    G --> H[Champion and run-specific quantiles]
    H --> I[Batch inference pipeline]
    D --> I
    I --> P[(GCS Prediction history)]
    J[GitHub Actions] --> C
    J --> E
    C --> I
    P --> M[Monitoring]
    D --> M
    P --> U[Streamlit UI on Cloud Run]
    M --> U
```

- **Feature pipeline:** retrieves pedestrian and forecast weather data, builds historical and live features, and updates a persistent feature store. Verified pedestrian counts are added as labels when they become available.
- **Training pipeline:** reads the feature store, trains and evaluates models, logs experiments, registers candidates and promotes a better model to champion.
- **Inference pipeline:** resolves the champion once, loads its three linked quantile models, predicts the next local day, and persists timestamped forecasts in GCS. The read-only Streamlit dashboard displays the latest complete forecast and monitoring results.

### Technology stack

| Technology | Purpose |
|---|---|
| Python 3.11, pandas, NumPy | Data ingestion and feature engineering |
| scikit-learn | Gradient boosting and quantile regression |
| Google Cloud Storage (GCS), Parquet | Persistent feature storage across pipeline runs |
| MLflow, DagsHub | Remote experiment tracking, model artifacts and registry |
| GitHub Actions | Automated feature generation, testing and retraining |
| uv, Docker, pytest | Locked dependencies, containerized execution and automated tests |
| Streamlit, Altair, Cloud Run | Read-only forecast dashboard and cloud deployment |

GCS provides storage independent of ephemeral CI runners. DagsHub hosts MLflow so that runs and model versions remain available outside the training process. GitHub Actions automates both pipelines without requiring a continuously running local machine.

## 2. Getting started

### Prerequisites

- Git and [uv](https://docs.astral.sh/uv/). The project requires Python 3.11, which uv can install.
- For the complete pipelines: a Google Cloud project, the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), a GCS bucket and a [DagsHub](https://dagshub.com/) repository with MLflow access.
- Docker is optional; the pipelines can be run directly with uv.

The source data is public. **The project's original GCS bucket is private**, so cloning the repository does not automatically grant access to the existing feature store or MLflow experiments. Tests can be run without these cloud accounts. To execute the complete pipelines independently, use your own cloud resources or request authorized access to the existing ones.

### Step 1 — Clone and install

Clone the public GitHub repository:

```bash
git clone https://github.com/Deeliodas/MLOPS.git
cd MLOPS
uv python install 3.11
uv sync --locked
```

If the repository is cloned into a differently named directory, use that directory instead of `MLOPS`. All commands below are executed from the repository root.

### Step 2 — Run the tests

```bash
uv run pytest -v
```

The 52 automated test cases passed locally on 23 December 2026. They cover feature construction, temporal splits, feature schemas, label updates, storage, evaluation, model promotion, inference and monitoring. Unit tests mock external services. The training smoke test uses synthetic features and a temporary local SQLite MLflow store. No cloud credentials are required to run the tests.

For a code review or local test-only setup, Steps 1–2 are sufficient.

### Step 3 — Configure Google Cloud Storage

For independent execution, create or select a Google Cloud project with billing and Cloud Storage enabled. Authenticate with an account authorized to create a bucket (or use a bucket created by your administrator).

```bash
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=YOUR_GCP_PROJECT_ID
```

Create a private bucket with a globally unique name (replace the example name):

```bash
gcloud storage buckets create gs://YOUR_UNIQUE_BUCKET_NAME \
  --project=YOUR_GCP_PROJECT_ID \
  --location=EU \
  --uniform-bucket-level-access
```

Alternatively, use an existing bucket. The identity used by the pipelines needs permission to read, create and overwrite objects in the bucket (for example, the bucket-level `roles/storage.objectAdmin` role). The training pipeline itself only needs read access to the feature store.

In `config/settings.yaml`, replace the existing `bucket_name` with your own bucket name. Keep the existing object name and key:

```yaml
feature_store:
  bucket_name: "YOUR_UNIQUE_BUCKET_NAME"
  object_name: "features/footfall_features.parquet"
  key_column: "target_timestamp"
```

This is an excerpt: update the corresponding values without deleting any other settings. The Parquet object will be created by the feature pipeline; it does not need to be uploaded manually.

The Google Cloud Python client uses Application Default Credentials (ADC). `gcloud auth login` alone does not configure ADC. If you are authorized to use the original project bucket, keep the original configuration and skip bucket creation.

### Step 4 — Configure MLflow / DagsHub

Create a DagsHub repository (or use one you are authorized to write to) and obtain a personal access token. Use the MLflow tracking URI for that repository.

```bash
cp .env.example .env
```

Edit the local `.env` file and replace the placeholders:

```dotenv
MLFLOW_TRACKING_URI=https://dagshub.com/YOUR_USERNAME/YOUR_DAGSHUB_REPO.mlflow
MLFLOW_TRACKING_USERNAME=YOUR_USERNAME
MLFLOW_TRACKING_PASSWORD=YOUR_DAGSHUB_TOKEN
```

`src/footfall/common/config.py` loads `.env` from the repository root. Existing environment variables take precedence. The token must have permission to log experiments and create model versions in the selected DagsHub repository. Keep `.env` private; only `.env.example` with placeholders belongs in Git.

### Step 5 — Initialize the feature store (historical backfill)

On a new, empty bucket, run a historical backfill before training. The following range reproduces the historical backfill used during MS3 (subject to upstream data changes):

```bash
uv run python -m footfall.features.pipeline backfill \
  --start-date 2024-01-20 \
  --end-date 2026-10-31
```

The dates refer to target timestamps in UTC and the end date is inclusive. The command downloads Hystreet observations and archived weather forecasts, constructs feature rows and writes the persistent Parquet object to GCS. It may take longer than a normal live run because of the historical weather request.

The archived weather product starts on 20 January 2024 for this project. Earlier pedestrian observations cannot be used as equivalent training examples. A very short backfill is not sufficient for the chronological split with temporal gaps.

Check that the object was created (use your configured bucket name):

```bash
gcloud storage ls gs://YOUR_UNIQUE_BUCKET_NAME/features/footfall_features.parquet
```

Do not repeat the full historical backfill before every training run. Overlapping backfills may replace previously stored non-null live feature values. Use a separate bucket for experiments or preserve the existing object before intentionally rebuilding it.

### Step 6 — Run the live feature pipeline

```bash
uv run python -m footfall.features.pipeline live
```

This command updates previously missing or unverified labels, creates features for all hours of the next local calendar day and upserts them into the same GCS object. It then checks the last seven completed UTC days, recovering missing hours with archived forecasts when the source contains the complete day. Existing live rows are preserved. Historical API failures are warned about and retried on future live runs. It normally creates 24 target rows (23 or 25 on daylight-saving transition days). Required live weather values must be available for all target hours.

Newly created live rows do not yet contain observed pedestrian targets. Subsequent live runs add verified labels when they become available. This is feature generation, not model inference.

### Step 7 — Train, evaluate and register models

```bash
uv run python -m footfall.training.pipeline
```

The training pipeline loads verified and complete rows from GCS; it does not download the raw data or recompute features. It trains a point model and three quantile models, evaluates them, and logs results to the MLflow experiment `zurich-footfall-training` in your configured DagsHub repository.

Only the production GitHub Actions training workflow on main may register a point model as `zurich-footfall-model` or change the `champion` alias. Local training logs a run and models but does not change the registry. The terminal output reports row counts, model and baseline MAE, quantile coverage and the promotion decision. In DagsHub, open the MLflow experiment to inspect the run, parameters, metrics, artifacts and registered model versions.

**Expected result:** a completed MLflow training run. In the production workflow a candidate is also registered; promotion requires beating the weekly baseline and, if present, the incumbent champion on current validation rows. The active champion's MAE on the current test rows is logged separately.

For historical experiments without promotion:

```bash
uv run python -m footfall.training.pipeline --as-of 2026-11-30
```

This filters the current store to target timestamps through that UTC date, inclusive. It does not reproduce the exact historical state of the mutable object or label publication times. For exact dataset reproduction use the saved prepared training snapshot.

To fill the November 2026 gap without replacing existing features:

```bash
uv run python -m footfall.features.pipeline backfill \
  --start-date 2026-11-02 --end-date 2026-11-26 --missing-only
```

Do not run a local backfill at the same time as a scheduled or manual feature workflow.

The gap recovery was checked on 23 December 2026: all 600 expected UTC hours from 2–26 November were present, verified, and complete for training, with no duplicate timestamps. Feature-store generation at that check: `1798056930406714`.

### Step 8 — Generate forecasts

Once a traceable champion with all three run-specific quantile model URIs exists:

```bash
uv run python -m footfall.features.pipeline live
uv run python -m footfall.inference
uv run python -m footfall.monitoring
```

Do not run these local write jobs concurrently with the scheduled feature/inference workflow.

The inference pipeline requires all hours of tomorrow (23/24/25 at daylight-saving transitions), live weather retrieved within the configured 12 hours, and complete calendar/weather features. Missing historical pedestrian features are handled by the regressor's native NaN support and explicitly counted in the forecast, rather than hidden. This is a known training/serving difference.

Four models are loaded: the immutable registered point-model version resolved from the champion alias and the exact model URIs for P10, P50 and P90 recorded on its originating MLflow run. Quantile crossings are corrected by sorting the three non-negative values; raw crossing indicators are stored. The point forecast is independent of P50 and is clipped at zero. The test metrics in the training run are for the original model outputs before these serving corrections.

Each complete hourly batch is stored in `gs://zurich-footfall-feature-store/predictions/footfall_predictions.parquet`, separately from training features. The batch ID, issue time, target timestamps, model version, run ID, feature-store generation, forecast values, baseline and quality indicators identify what was served. No forecasts are used as training labels.

### Step 9 — Open the local dashboard

```bash
uv run streamlit run src/footfall/app.py
```

Open the local URL printed by Streamlit. ADC with read access to the feature/prediction bucket is sufficient. The UI does not need the MLflow token or write permissions. It never combines rows from different batches and does not present an older target day as tomorrow. The latest prediction batch is marked stale after nine hours. Open the cloud dashboard using the link at the top of this README without installing Python.

The monitoring tab compares the latest issued pre-target forecast for each hour with the corresponding verified Hystreet observation, for the most recent 30 days. It reports live MAE, interval coverage, baseline MAE on the same comparable hours and raw quantile crossings. A simple performance drift alert compares two non-overlapping seven-day windows if both contain at least 24 verified hours. An increase of more than 20% triggers an alert. With at least 24 matched hours, warnings are also issued if live MAE exceeds 200 or observed interval coverage is outside the configured 70–90% tolerance. This is a performance indicator, not a statistical test of input or concept drift. Until verified outcomes arrive, monitoring explicitly reports that results are pending.

## 3. Data and feature engineering

| Source | Data used |
|---|---|
| [Hystreet / Open Data Zurich](https://data.stadt-zuerich.ch/dataset/hystreet_fussgaengerfrequenzen) | Hourly pedestrian counts and verification status for Bahnhofstrasse (Mitte), location ID 329; observations available since 2021. |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | Archived forecast temperature, precipitation and weather code, using `*_previous_day1`. |
| [Open-Meteo Forecast API](https://open-meteo.com/en/docs) | Current forecasts for future target hours, using the configured `dwd_icon_d2` model. |

Technical timestamps, joins and storage use UTC. Calendar features use `Europe/Zurich`, including daylight-saving time. For a nominal prediction timestamp `t`, the target timestamp is `t + 24h` and the supervised target is `target_pedestrians`.

The model uses a whitelist of 15 features defined in `config/settings.yaml`:

| Group | Model features |
|---|---|
| Calendar | `target_hour`, `target_day_of_week`, `target_is_weekend`, `target_month` |
| Pedestrian lags | `pedestrians_lag_24h`, `pedestrians_lag_168h` |
| Rolling means | `pedestrians_mean_3h_lag24h`, `pedestrians_mean_6h_lag24h`, `pedestrians_mean_24h_lag24h` |
| Weather | `forecast_temperature`, `forecast_precipitation`, `forecast_weather_code` |
| Holidays and events | `target_is_holiday`, `target_is_street_parade_impact`, `target_is_sechselaeuten` |

The 24-hour pedestrian lag is measured relative to `t` (i.e. 48 hours before the target). The weekly lag is measured relative to the **target timestamp**, i.e. `target_timestamp - 168h` (or `t - 144h`), and is also the baseline prediction. Rolling means end at `t - 24h`. Lag and rolling features use verified pedestrian counts only. Holiday flags are based on the canton of Zurich; event dates are configured centrally.

Raw pedestrian counts, labels, timestamps and weather audit metadata are not model inputs. Historical forecast weather is used instead of observed future weather to reduce leakage risk. Live weather records include `weather_forecast_product`, `weather_forecast_retrieved_at` and `weather_forecast_lead_hours`; the retrieval timestamp is not the weather model's internal initialization time.

### Persistent feature store and label updates

The original project stores one Parquet object at:

```text
gs://zurich-footfall-feature-store/features/footfall_features.parquet
```

Historical and live rows share the unique key `target_timestamp`. Upserts append new timestamps and update existing rows with non-null incoming values; missing incoming values do not erase stored values. Label updates add only the verified target columns, preserving the stored model features. The training loader excludes rows with missing or unverified targets and incomplete model features.

## 4. Training, evaluation and model selection

Model hyperparameters and quantile levels are defined in `config/settings.yaml` and logged directly from that configuration. The point model is a scikit-learn `HistGradientBoostingRegressor` with `loss="absolute_error"`, `max_iter=200`, `learning_rate=0.05` and `random_state=42`. Three additional models use quantile loss for P10, P50 and P90. The P10–P90 range is a nominal 80% prediction interval; its empirical coverage, quantile ordering and pinball losses are evaluated.

The seasonal-naive baseline predicts the pedestrian count from exactly 168 hours before the target. Both the baseline and the model are evaluated on the same validation and test rows using Mean Absolute Error (MAE), in pedestrians per hour. Gradient boosting was chosen to learn nonlinear relationships between time, weather and lag features with modest training cost; a linear model would be simpler but less flexible without additional transformations.

### Chronological data split

Data is sorted by `target_timestamp` and split into 70% training, 15% validation and 15% test **before** applying the temporal gap. No random shuffling is used. The configured 24-hour forecast horizon plus a conservative 24-hour label availability buffer results in a 48-hour exclusion gap at each split boundary. Earlier split rows that fall within this gap are removed. This reduces temporal leakage risk without assuming that the actual historical label publication times are known.

The test set is not used for champion selection. The candidate and the existing champion are evaluated on the same current validation rows. Ordinarily the candidate must have a strictly lower validation MAE than both the seasonal-naive baseline and the incumbent. A first champion must also beat the baseline. An explicit one-time migration option in the production workflow permits replacing a legacy champion whose provenance is incomplete, even if the new candidate does not beat that legacy champion; it must still beat the baseline. The old version is retained. This exception is not used for traceable champions. Unexpected registry errors are not treated as a missing champion. As the dataset grows, split boundaries can move, so successive evaluations are not guaranteed to be statistically independent.

### MS4 training results

The following results are from the reference GitHub Actions training run on **23 December 2026**, which produced **version 13**, the champion at the time of the initial Cloud Run deployment. They are offline metrics, not live monitoring results. Future automated retraining can change the champion.

#### Dataset and chronological split

The prepared dataset contained 25,483 verified, complete rows and 15 model features. The split was 70/15/15 before the temporal gaps; 96 rows were excluded at the boundaries.

| Dataset | Rows | Start (UTC) | End (UTC) |
|---|---:|---|---|
| Training | 17,790 | 2024-01-20 00:00 | 2026-01-30 05:00 |
| Validation | 3,774 | 2026-02-01 06:00 | 2026-07-10 15:00 |
| Test | 3,823 | 2026-07-12 16:00 | 2026-12-22 22:00 |

The retained splits contain 25,387 rows in total. The difference between the last retained target timestamp in one split and the first target timestamp in the next is 49 hours (48 excluded hours).

#### Model performance

| Metric | Validation | Test |
|---|---:|---:|
| Seasonal-naive MAE | 321.52 | 322.65 |
| Point-model MAE | 200.55 | 231.94 |
| Improvement over baseline | 37.62% | 28.11% |
| P10–P90 empirical coverage | 77.74% | 78.18% |
| Correctly ordered quantiles | 98.60% | 98.93% |
| P10 pinball loss | 44.56 | 50.13 |
| P50 pinball loss | 100.28 | 115.97 |
| P90 pinball loss | 59.43 | 69.11 |

#### Project targets

| Target | Held-out test result (v13) | Status |
|---|---:|---|
| MAE <= 200 pedestrians per hour | 231.94 | Not met |
| At least 20% improvement over the weekly baseline | 28.11% | Met |

The nominal 80% prediction interval achieved an empirical test coverage of 78.18%. These results are from the raw trained models, before the non-negative clipping and quantile ordering used in live inference.

For comparison, the MS3 candidate (version 8, 2 December 2026) achieved test MAE 199.39 against baseline MAE 292.49 (31.83% improvement) on the 6 June–30 November 2026 UTC test window. That candidate was not promoted. The chronological splits move as new data arrives, and the MS3 and MS4 values come from different test windows; they are not a controlled comparison of model versions. The MS4 reference test window includes data through 22 December 2026. The absolute MAE target is not met on this newer window.

#### Champion selection and migration

| Model | MAE on the same MS4 validation rows |
|---|---:|
| Seasonal-naive baseline | 321.52 |
| Legacy champion (version 5) | 199.26 |
| Candidate (version 13) | 200.55 |

Version 13 was promoted through the explicit one-time legacy migration option. Its validation MAE was slightly higher than that of version 5, but it beat the baseline and was trained in the production workflow with full provenance. Version 5 lacked that provenance and the run-specific quantile model links required for serving. It remains in the registry as a historical version.

The migration exception does not apply to traceable champions. Subsequent normal candidates must improve on the incumbent and the baseline using the same current validation rows. The test set does not determine promotion. The reference run separately logged the active champion's test MAE (231.944394); the logged champion validation MAE (199.255186) refers to the pre-promotion incumbent.

#### Reference training run

| Item | Value |
|---|---|
| Training date | 23 December 2026 |
| Registered model | `zurich-footfall-model` |
| Champion at deployment | Version 13 |
| MLflow experiment | `zurich-footfall-training` |
| MLflow run ID | `c0c22385e1484b4a87575098cd5d68fc` |
| Run status | FINISHED |
| Git commit | [`106a8c73be8a87e4d17d48d4db00a1e7532b74c6`](https://github.com/Deeliodas/MLOPS/commit/106a8c73be8a87e4d17d48d4db00a1e7532b74c6) |
| Workflow | [GitHub Actions run 51434098701](https://github.com/Deeliodas/MLOPS/actions/runs/51434098701) |
| GCS feature-store generation | `1798058094259231` |
| Prepared dataset SHA-256 | `522808c9c9376f7dc6959e5e407a1aa83e9b71cfbc89e9b800e151e4d361d297` |
| Training cutoff | latest |
| Traceability check | Passed |
| Point model URI | `models:/m-02512a2669a14af2a5f61ec480cc730f` |
| P10 model URI | `models:/m-0f3f69b82e9c417c9c89429ce6b55c1f` |
| P50 model URI | `models:/m-d8cc8ff798894ce2abcd9c3d37111b36` |
| P90 model URI | `models:/m-416ed3540dd945b99f29927279235141` |

The deployed point model and its three quantile models originate from the same MLflow run. The GitHub run above identifies the code and production training execution; the MLflow run and dataset hash identify the model training record and prepared data. The GCS generation identifies the object read for that run.

The first next-day forecast batch was issued on 23 December 2026 for all 24 hours of 24 December 2026, and the local dashboard displayed version 13.

### Reproducibility and tracking

Each training run logs model parameters, split configuration, baseline and model metrics, quantile metrics and model artifacts in MLflow. The MS3 reproducibility extension records the Git commit SHA, feature-store URI, split dates and row counts, temporal gap and SHA-256 hash of the prepared training dataset. The run also stores `reproducibility/training_dataset.parquet`, `reproducibility/settings.json` and `reproducibility/uv.lock`. The MS4 corrections add the exact GCS object generation, GitHub run metadata, candidate version, the run-specific quantile model URIs, the active champion version/run ID and its test MAE. GCS reads and writes are generation-conditional; concurrent replacement fails safely rather than silently losing another update.

The snapshot preserves the prepared dataset used for the split even when GCS changes. To reproduce a run, use its recorded Git revision, configuration, locked dependencies and dataset snapshot rather than the latest feature store. The standard training command reads GCS; replaying a saved snapshot requires explicitly using that snapshot as the input. Use a clean Git checkout for reproducible local runs.

## 5. Automation with GitHub Actions

| Workflow | Trigger | Responsibility |
|---|---|---|
| `.github/workflows/feature_pipeline.yml` | Approximately every 3 hours; manual dispatch | Live features, label updates, next-day inference and monitoring when enabled; manual historical backfill |
| `.github/workflows/training_pipeline.yml` | Mondays at 04:30 (Europe/Zurich); manual dispatch | Training, evaluation, MLflow logging and champion selection |
| `.github/workflows/ci.yml` | Push and pull request | Tests including the local-MLflow training smoke test |

The feature and training workflows install locked dependencies, run tests and authenticate to Google Cloud before executing their pipeline. The feature workflow skips the comparatively expensive training smoke test; CI and the training workflow run it. Training on main skips if the latest feature workflow was not successful, and current training fails if the newest usable verified label is older than the configured 72 hours. Historical replay via `--as-of` is exempt from the freshness gate but cannot promote a model. GCP authentication uses Workload Identity Federation (WIF), avoiding long-lived service-account keys.

To run the existing workflows manually, use **GitHub → Actions → Feature Pipeline / Training Pipeline → Run workflow**, select the branch and, for a historical feature backfill, select `backfill` mode and supply the date range. Run feature backfill before training if the configured store is empty.

For an independently cloned or forked repository, local execution works with the setup above. To enable automation in your own GitHub repository, additionally:

- Configure a GCP service account with the required bucket permissions and a WIF provider authorized for your GitHub repository. Allow that identity to impersonate the service account.
- Replace `project_id`, `workload_identity_provider` and `service_account` in both workflow authentication steps with your own values. Keep the `id-token: write` permission.
- Under **Settings → Secrets and variables → Actions**, create repository variables `MLFLOW_TRACKING_URI` and `MLFLOW_TRACKING_USERNAME`, plus the repository secret `DAGSHUB_TOKEN` (mapped to `MLFLOW_TRACKING_PASSWORD` by the training workflow).
- Enable GitHub Actions in the repository. Trigger a successful live Feature Pipeline, then the Training Pipeline. If a legacy champion lacks provenance, use its explicit one-time migration input. After verifying a traceable champion with all three quantile URIs, set the repository variable `FOOTFALL_INFERENCE_ENABLED` to `true` and run Feature Pipeline in live mode again. This enables inference and monitoring for subsequent scheduled live runs on main.

GitHub schedules are best-effort and may be delayed. Current [GitHub Actions workflow syntax](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax#onschedule) supports the optional IANA `timezone` field under a schedule item. Without it, cron defaults to UTC; this repository explicitly uses Europe/Zurich. Avoid simultaneous feature-store writers, including manual local backfills during scheduled feature runs.

## 6. Docker

The repository contains a Dockerfile for Python 3.11 and locked dependencies. Build it from the repository root:

```bash
docker build -t zurich-footfall .
```

Verify the image without changing cloud data:

```bash
docker run --rm zurich-footfall \
  uv run --no-sync python --version

docker run --rm zurich-footfall \
  uv run --no-sync python -c "import footfall.features.pipeline; import footfall.training.pipeline; print('Imports successful')"
```

The default container command starts the read-only Streamlit app using `PORT` (8080 by default), as required by Cloud Run. Actual dashboard data access requires ADC with read access to the GCS bucket. Host credentials are not automatically available inside the image. Never bake credentials into the image. Rebuild after changing `config/settings.yaml` because the configuration is copied into the image.

The scheduled batch workflows execute Python directly on GitHub Actions runners. The Docker image serves the UI.

### Deploy on Cloud Run

Use a dedicated service account with the bucket-level `roles/storage.objectViewer` role. The dashboard needs no model-registry secrets. The example commands below assume the original GCP project and bucket; adapt them for an independent installation.

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com iam.googleapis.com --project=zurich-footfall-forecast
gcloud iam service-accounts create footfall-ui --project=zurich-footfall-forecast
gcloud storage buckets add-iam-policy-binding gs://zurich-footfall-feature-store \
  --member="serviceAccount:footfall-ui@zurich-footfall-forecast.iam.gserviceaccount.com" \
  --role="roles/storage.objectViewer"

gcloud run deploy zurich-footfall \
  --source . \
  --project=zurich-footfall-forecast \
  --region=europe-west6 \
  --service-account=footfall-ui@zurich-footfall-forecast.iam.gserviceaccount.com \
  --port=8080 --memory=1Gi --min-instances=0 --max-instances=2 \
  --allow-unauthenticated
```

Do not recreate an existing service account. Deployment requires authorized Cloud Run/Cloud Build access and may incur costs. Cloud Run can scale to zero when unused; the maximum of two instances limits concurrent instances, not total cost. See the [Cloud Run source deployment guide](https://cloud.google.com/run/docs/deploying-source-code).

If the build account lacks permission to read the uploaded source or build the image, grant the documented `roles/run.builder` role to the actual Cloud Build identity. In the original project, the build used the default Compute Engine service account:

```bash
gcloud projects add-iam-policy-binding zurich-footfall-forecast \
  --member="serviceAccount:1098174852521-compute@developer.gserviceaccount.com" \
  --role="roles/run.builder"
```

This is a build-time role; the runtime identity `footfall-ui` retains read-only GCS access. Before deployment, inspect the upload list with `gcloud meta list-files-for-upload`; `.gcloudignore` and `.dockerignore` exclude local data and credentials. Do not upload secrets. If startup fails, check the revision logs and confirm that the Dockerfile starts Streamlit rather than a batch feature job.

**Deployment reference:** On 23 December 2026, Cloud Run deployed revision `zurich-footfall-00002-mqs` in `europe-west6`, serving 100% of traffic.

**Service URL:** [https://zurich-footfall-1098174852521.europe-west6.run.app](https://zurich-footfall-1098174852521.europe-west6.run.app)

The deployed service is configured for unauthenticated access to aggregate forecasts and monitoring results. The underlying bucket remains private. The UI reads prediction history and verified outcomes from GCS; no model-registry token or GCS write access is required. Scheduled feature, training and inference jobs run separately in GitHub Actions and do not depend on UI traffic.

## 7. Repository structure

```text
MLOPS/
├── .github/workflows/       # Feature and training automation
├── config/settings.yaml     # Central data, feature and training configuration
├── docs/                    # Milestone documentation
├── src/footfall/
│   ├── common/              # Configuration and HTTP retry helper
│   ├── features/            # Ingestion, feature engineering, storage, pipeline
│   ├── training/            # Data split, models, evaluation, registry, tracking
│   ├── inference.py         # Batch next-day forecasts
│   ├── prediction_store.py  # Persistent forecast history
│   ├── monitoring.py        # Verified outcomes and performance drift
│   └── app.py               # Read-only Streamlit UI
├── tests/                   # Unit and training smoke tests
├── .dockerignore
├── .gcloudignore
├── .env.example             # Credential placeholders only
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── uv.lock
└── README.md
```

The central configuration contains the sensor, source URLs, time zone, weather model, forecast horizon, feature whitelist, event dates, feature-store location and training split settings. Milestone summaries and the project proposal belong in `docs/`.

## 8. Current limitations

- **Historical weather:** Hystreet pedestrian observations are available from September 2021, but equivalent archived day-ahead weather forecasts are only available from 20 January 2024. According to the MS2 review, approximately 45% of the original hourly observations were therefore excluded from training. This loss of historical data is accepted to avoid using observed future weather as model input. Incomplete historical weather rows are reported and filtered from training; missing required live weather prevents live feature storage.
- **Point-in-time availability:** historical weather uses approximately 24-hour archived forecasts; the live lead time varies. Retrieval metadata is not the true model issue time. Verified counts and the temporal buffer reduce leakage risk, but historical verification timestamps are unavailable, so exact point-in-time availability cannot be guaranteed.
- **External services and schedules:** network requests use retries with backoff, but prolonged API outages, hourly source gaps or delayed GitHub Actions runs can still interrupt data collection. Subsequent live runs update pending labels and recover missing timestamps in the most recent seven completed UTC days when the source is available. Older outages or rows with incomplete features require separate inspection/backfill.
- **Storage and evaluation:** explicit overlapping backfills may replace stored non-null values; generation checks prevent lost updates but overlapping writes can fail and need a retry. The store remains one read-modify-write Parquet object. Moving validation windows may overlap across training runs. Quantile forecasts are trained independently and can cross. Event flags require maintenance as new dates become known.
- **Live inference and monitoring:** training uses complete rows, while the native missing-value handling of the regressor may be needed for live lag features; the dashboard flags affected forecasts. Quantile sorting changes crossing intervals at serving time. Monitoring needs verified outcomes and enough issued forecasts in both drift windows. It measures realized errors, not all forms of distribution shift. At the first deployment on 23 December 2026, the latest verified label was 22 December at 23:00 CET, while the first served forecast targeted 24 December. Live metrics and drift therefore still needed verification with subsequently arriving labels; this pending state is displayed rather than inventing metrics.
