# AquaSense AI

## Maharashtra Rainfall Prediction and Weather Pattern Analysis

AquaSense is a seven-section React and TypeScript dashboard backed by Python FastAPI. It loads the supplied master CSV and runs trusted, fitted scikit-learn 1.8.0 pipelines. Historical prediction works offline after dependencies are installed. Current mode checks the Open-Meteo Historical Archive for a complete, compatible observation window.

### What works

| Component                   | Verified behavior                                                                                                                                                                                                                            |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset                     | 61,368 observations, 40 columns, 24 sampling locations, 1 January 2019 through 31 December 2025. Zero duplicate city-date pairs. The supervised CSV matches all 61,344 records with known next-day targets.                                  |
| Polynomial Ridge Regression | Fitted pipeline loads and produces next-day rainfall estimates in mm.                                                                                                                                                                        |
| K-Nearest Neighbors         | Fitted 21-neighbor, distance-weighted classifier returns a class and probability for class 1. Rain represents at least 1 mm.                                                                                                                 |
| Extra Trees                 | Loader, availability checks, comparison and result card implemented. The original oversized file was skipped as requested. Its result is unavailable until an operator supplies the trained artifact.                                        |
| K-Means                     | Fitted two-cluster pipeline assigns the input day to a weather regime. The rainfall dimension of the fitted centroids establishes the drier/wetter description.                                                                              |
| Current observations        | Obtains the latest completed local day and 13 preceding days at the selected sampling point. Verifies unit metadata, local date boundaries, grid coordinates, continuity, finite measurements and raw weather ranges before building inputs. |
| Hosted static edition       | Contains the real master dataset, measured evaluations and saved historical outputs for every city-date. “View saved run” retrieves fitted-model outputs exported by Python. Local FastAPI provides on-demand execution and current mode.    |

The weather source contains gridded estimates near selected city coordinates. No verified city-to-district mapping was supplied. This is an experimental academic application. Refer to official meteorological services for operational forecasts and emergency warnings.

## Run in VS Code on Windows

Install 64-bit Python **3.12** and Node.js **22.12 or newer**. Extract the project ZIP and open the folder containing `package.json`, `src` and `backend`. Run the following commands from that folder in two PowerShell terminals.

**Terminal 1 — Python backend**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Using the environment’s Python directly avoids PowerShell activation-policy issues. On startup FastAPI validates the files, cross-checks next-day outcomes against the subsequent city-date rows, loads and smoke-tests the models, then generates evaluation charts. Open `http://127.0.0.1:8000/docs` for the interactive API and `http://127.0.0.1:8000/api/health` for artifact status.

**Terminal 2 — React frontend**

```powershell
npm ci
npm run dev
```

Open the local URL printed by Vite, normally `http://localhost:5173`. The development and preview servers proxy `/api` to FastAPI on port 8000. Production compilation uses `npm run build`. To test a local compiled build with the same backend, run `npm run preview`.

### Configuration

| Variable                  | Meaning                                                                                                                                                |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `AQUASENSE_DATA_DIR`      | Directory containing the master CSV, optional supervised CSV and supplied shared schema. Defaults to `backend/data`.                                   |
| `AQUASENSE_MODEL_DIR`     | Directory with one subfolder per model family. Defaults to `backend/trained_models`.                                                                   |
| `AQUASENSE_CORS_ORIGINS`  | Comma-separated allowed frontend origins. Localhost and 127.0.0.1 on port 5173 are included by default.                                                |
| `VITE_API_BASE_URL`       | Optional full HTTP(S) API base ending in `/api`. A blank value uses the Vite proxy. Set it in a project-root `.env.local` and restart Vite or rebuild. |
| `VITE_HISTORICAL_ARCHIVE` | Set to `1` only to serve the exported static replay. An explicit API base takes precedence. Defaults to normal FastAPI mode.                           |

For example, set `$env:AQUASENSE_DATA_DIR = 'D:\AquaSense\data'` in the backend terminal before launching. If hosting the live application, run FastAPI on a Python-capable server, configure the frontend origin for CORS, then build the frontend with that HTTPS API base. The private Sites deployment serves the static historical edition.

## Structure and required assets

```text
src/
  pages/                 Overview, Dataset, four model sections and Prediction
  components/            Existing navigation, table, chart, metric and explanation components
  lib/                   Typed contracts, API client, dataset import and archive reader
backend/
  app/
    main.py              FastAPI routes, validation and startup lifecycle
    config.py            Environment configuration
    schemas.py           Pydantic requests and API errors
    services/
      dataset_service.py    Master validation, preview statistics, charts and outcomes
      model_service.py      Local artifact validation, feature matching and fitted centroids
      prediction_service.py On-demand inference and comparisons
      evaluation.py         Reproducible measured metrics and chart data
      weather_service.py    Verified completed-day archive window and feature preparation
  data/
    aquasense_master_daily.csv
    aquasense_supervised_training.csv
    feature_schema.json
  trained_models/
    regression/aquasense_next_day_regression.pkl
    classification/aquasense_next_day_classification.pkl
    clustering/aquasense_weather_clustering.pkl
    ensemble/aquasense_next_day_ensemble.pkl  (optional, not bundled)
  tests/test_integration.py
  requirements.txt
scripts/export_archive.py   Reproduce the static historical edition
public/                     Existing artwork and private-site assets
```

Model paths are selected by the operator. The public API accepts a city and date and provides no pickle upload or arbitrary file-loading endpoint. Place the original ensemble file in its indicated folder and restart the backend to enable it. Preserve each model's own schema. If adding a model-specific `feature_schema.json`, provide its ordered `features` list or the original `feature_numeric` and `feature_categorical` lists in that family's folder.

Only one shared supervised schema was supplied. Its 27 inputs match the fitted regression and classification schemas. K-Means uses its own 13 fitted feature names. DataFrames are submitted in each pipeline’s exact order. The saved imputers handle eligible missing lag values. Missing columns, nonfinite values and unsatisfied required inputs raise errors. Neither next-day target is permitted in a model input frame.

## Demonstration

1. **Project Overview** shows the project question, workflow and verified dataset counts.
2. **Dataset Explorer** exposes actual records, filtering, sorting, pagination, export, charts and column descriptions. The 1,152 missing cells occur in startup lag/rolling features and terminal next-day targets. The dataset download preserves the master CSV. Browser-imported files support exploration separately from the backend’s inference dataset.
3. **Regression** shows measured errors, paired actual/predicted values and residuals. Both the raw output and physically bounded estimate are available from the API. Negative raw rainfall estimates are bounded at zero for display and evaluation.
4. **Classification** explains KNN voting and shows the measured confusion matrix, accuracy, macro-F1 and rain recall. A reported probability is the fitted probability assigned to the Rain class. Calibration has not been established.
5. **Ensemble Learning** explains Extra Trees and exposes its missing-file status. Additional algorithm scores require evaluation evidence.
6. **Clustering** shows actual assignments, a two-dimensional projection, cluster characteristics and city-level proportions/counts. Lower/higher fitted centroid rainfall determines the interpretation. The system does not forecast next-day weather from the cluster.
7. **Rainfall Prediction** accepts a city and observation date, displays the underlying record, then runs the available pipelines. Signed error equals the displayed estimate minus actual rainfall. Next-day observations are looked up independently using city and calendar date. A missing subsequent record yields an unknown outcome.

**Reproducible Pune example.** Select Pune and 15 July 2025. For 16 July the regression estimate is 19.36 mm, with an error of +17.86 mm against the recorded 1.50 mm. KNN gives Rain with an estimated probability of 1.00. The input observation is cluster 1, wetter conditions. These values were obtained through the historical FastAPI endpoint.

For current mode, select **Latest completed day** in the local FastAPI edition. The active date is determined in Asia/Kolkata. An observation from yesterday predicts its immediately following calendar day, which is today when the application checks the archive. The UI only enables inference once the input is verified. Missing or delayed fields, incompatible units, stale dates, grid changes and upstream failures produce an explanation. No forecast feed fills gaps.

## Evaluation and provenance

Original model-specific training reports, original cluster sampling indices, alternate-algorithm evaluation files and cluster profiles were not supplied. Applicable metrics are computed at startup from the actual data and existing pipelines. No estimator is retrained. A PCA projection is calculated for visualization only. A K-selection curve would require original experiment results and is left unavailable.

On **8,760 city-target dates in 2025**, Polynomial Ridge has MAE **3.180 mm**, RMSE **7.130 mm** and R² **0.4271**. KNN has accuracy **87.99%**, macro-F1 **0.8695** and Rain recall **85.52%**. The confusion matrix is `[[5092, 609], [443, 2616]]`, with actual class on rows and predicted class on columns, ordered No Rain, Rain. The date split uses the prediction target date. A 31 December 2024 input is included in the 2025 test period.

For clustering, an explicit systematic sample of **2,048 pre-2025 observations** gives silhouette **0.3551** and Davies–Bouldin **1.1571**. The original rounded references were 0.367 and 1.119. The original sampling rule and indices are unavailable, so these scores are labeled as a new evaluation. Inverse-scaled fitted rainfall centroids are approximately 0.21 mm for cluster 0 and 9.79 mm for cluster 1.

To add authoritative reports, place the original/adapted `training_report.json` under its matching family with a numeric `metrics` mapping and `evaluation_set`. Optional `comparison` rows contain `name` and `metrics`. The API retains recomputed metrics separately and records discrepancies. Fractions are used for accuracy, recall and probabilities. Unrecognized report formats need an adapter and do not supply authoritative scores.

## API

| Route                           | Behavior                                                                                                              |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| GET `/api/health`               | Dataset availability, individual model statuses, diagnostics and sklearn version                                      |
| GET `/api/dataset/summary`      | Verified counts, coverage, missing cells, supervised records and rainfall summaries                                   |
| GET `/api/dataset/preview`      | 1-based page, page_size (1–250), city, ISO start/end, sort, direction and text search                                 |
| GET `/api/dataset/columns`      | Actual columns, types, roles, units and descriptions                                                                  |
| GET `/api/dataset/download`     | Original master CSV                                                                                                   |
| GET `/api/locations`            | Actual cities and requested coordinates                                                                               |
| GET `/api/dataset/charts`       | Daily and monthly records, temperature, distribution, city/season comparisons and correlations. Optional city filter. |
| GET `/api/models`               | Fitted features, algorithms, measured metrics, charts, cluster mappings and provenance                                |
| GET `/api/observations`         | City and date return the actual observation                                                                           |
| GET `/api/observations/current` | City returns a verified current observation and 14-day rainfall history when available                                |
| POST `/api/predict/historical`  | Body `{"city":"Pune","observation_date":"2025-07-15"}`                                                                |
| POST `/api/predict/current`     | Body `{"city":"Pune"}`                                                                                                |

Partial results preserve successful pipelines. Each unavailable output is null and accompanied by a model-specific issue. HTTP 422 identifies invalid inputs or unsupported cities, 404 identifies a missing observation and 503 identifies unavailable data, models or a current archive window.

## Test and troubleshoot

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
npm run build
```

The nine integration tests verify real file coverage, supervised/master alignment, true historical inference, exact fitted feature sets, target exclusion, date boundaries, actual next-day lookup, chart and confusion-matrix evidence, imputation, unsupported cities, missing files, current feature reconstruction, upstream failure and independent application restart.

| Symptom                                               | Check                                                                                                                                     |
| ----------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Dataset unavailable                                   | Confirm CSV filenames and directory. Read `dataset_error` in `/api/health`.                                                               |
| Backend unavailable                                   | Start FastAPI first. Confirm port 8000 and the `/api` prefix.                                                                             |
| Model unavailable                                     | Inspect `model_errors`, filename and matching model subfolder. Install the pinned Python stack.                                           |
| Historical results unavailable after a browser import | Reload to use the backend-managed master for inference.                                                                                   |
| Current input unavailable                             | Check archive connectivity and the reported missing dates, variables, units or grid coordinates. Historical mode stays available offline. |
| No actual rainfall                                    | The next calendar day's observation is absent, including dates beyond the end of the archive.                                             |
| Training report unavailable                           | Measured evaluation is still available for loaded models. Supply the authoritative original report to compare experiments.                |
| Different cluster score                               | Compare sampling methods, population and sample indices before comparing scores.                                                          |

### Reproduce a static replay

Run `.\.venv\Scripts\python.exe scripts\export_archive.py` from the project root. This validates both datasets and runs each available fitted pipeline against every master row, keeping its original date and location. Set `$env:VITE_HISTORICAL_ARCHIVE='1'`, leave `VITE_API_BASE_URL` unset and build. Remove the archive variable or set it to 0 for normal on-demand FastAPI development.
