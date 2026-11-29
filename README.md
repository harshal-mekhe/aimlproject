# AquaSense AI

## Maharashtra Rainfall Prediction and Weather Pattern Analysis

AquaSense is an eight-section React and TypeScript dashboard backed by Python FastAPI. It loads the supplied master CSV and runs trusted, fitted scikit-learn 1.8.0 pipelines. Historical prediction works offline after dependencies are installed. Current mode checks the Open-Meteo Historical Archive for a complete, compatible observation window.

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
  pages/                 Overview, Dataset, four model sections, Prediction and Outlook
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

8. **Monthly Model Explorer** compares fitted monthly approaches and includes the **12-month outlook** for the next twelve calendar months for any supported city, historical ranges, an annual comparison, backtest scores and available external seasonal totals.

**Reproducible Pune example.** Select Pune and 15 July 2025. For 16 July the regression estimate is 19.36 mm, with an error of +17.86 mm against the recorded 1.50 mm. KNN gives Rain with an estimated probability of 1.00. The input observation is cluster 1, wetter conditions. These values were obtained through the historical FastAPI endpoint.

For current mode, select **Latest completed day** in the local FastAPI edition. The active date is determined in Asia/Kolkata. An observation from yesterday predicts its immediately following calendar day, which is today when the application checks the archive. The UI only enables inference once the input is verified. Missing or delayed fields, incompatible units, stale dates, grid changes and upstream failures produce an explanation. No forecast feed fills gaps.

## Evaluation and provenance

Original model-specific training reports, original cluster sampling indices, alternate-algorithm evaluation files and cluster profiles were not supplied. Applicable metrics are computed at startup from the actual data and existing pipelines. Evaluation uses the supplied next-day and clustering estimators as fitted. A PCA projection is calculated for visualization only. A K-selection curve would require original experiment results and is left unavailable.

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

The original nine integration tests verify real file coverage, supervised/master alignment, true historical inference, exact fitted feature sets, target exclusion, date boundaries, actual next-day lookup, chart and confusion-matrix evidence, imputation, unsupported cities, missing files, current feature reconstruction, upstream failure and independent application restart.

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

## Twelve-month rainfall outlook

Open **Monthly Model Explorer** in the sidebar and select **12-month outlook**. The selector covers all 24 city-coordinate locations. **Backtesting** lists each lead's error and baseline comparison. **Method and sources** explains the selection and lists the available ECMWF seasonal forecasts separately.

### Forecast dates and inputs

The issue month follows the Asia/Kolkata calendar. An issue in November 2026 uses observations available through October and estimates December 2026 through November 2027. The daily master is aggregated into rainfall totals in millimetres. A monthly total requires one valid value on every calendar day at that city. The original master contributes 2,016 complete city-months, including leap days, from 61,368 observations.

Each training row identifies a city, issue month, future target month and lead. Inputs include coordinates, calendar terms, season, 1-, 3-, 6- and 12-month rainfall sums, last available same-calendar-month rainfall and historical mean and median. Climatology for a training row uses earlier observations only. When issuing a forecast, the local server verifies recent complete observation months if the selected method needs them. Missing inputs activate the labelled historical fallback for the affected lead.

### Training and evaluation

Three pooled direct regressors learned deviations from a city’s historical calendar-month median. Each generates an estimate directly for the requested lead. The experiment compared Ridge, Extra Trees and histogram gradient boosting with the city-month mean, median and seasonal persistence. Candidate selection used three expanding chronological folds with target blocks in July–December 2022, January–June 2023 and July–December 2023. Each fold froze preprocessing and reference statistics before its earliest forecast origin. The model selection rule required a 5% improvement in pooled MAE over the best baseline, lower MAE in all three blocks, and pooled RMSE within 3% of the baseline.

No ML candidate met that rule. Seasonal median supplied leads 1–11. Lead 12 used seasonal persistence, meaning the most recent observed total for the target calendar month. The separate 2025 test used a December 2023 fitting cutoff, with 288 city-month outcomes per lead. Selection was locked before examining those outcomes. The deployment fit then used all January 2019–December 2025 records, yielding 18,864 direct training examples. The saved Extra Trees preprocessing and regressor serve as the best pooled ML benchmark from validation.

| Lead in months | Selected method | 2025 MAE (mm) | RMSE (mm) | Signed bias (mm) | MAE skill vs seasonal mean |
| --- | --- | ---: | ---: | ---: | ---: |
| 1–11, each | Historical monthly median | 46.55 | 87.81 | −13.66 | +0.19% |
| 12 | Seasonal persistence | 75.44 | 127.58 | −33.75 | −61.76% |

A negative bias means the estimates were too low on average. The seasonal mean attained 46.64 mm MAE. Across all leads the locked choices had 48.96 mm MAE. The same 288 outcomes appear at all twelve leads, and nearby cities share weather systems. Treating those repeated forecasts as independent would exaggerate the evidence.

The band is the empirical 10th–90th percentile for that city and calendar month. In the final deployment reference there are seven observations per calendar month. The historical bands included 53.82% of held-out outcomes. The annual point estimate adds twelve monthly estimates. Its historical comparison uses the median of complete 12-month spans beginning in the same calendar month. The annual estimate has no calibrated interval.

### Files, API and reproduction

| Location | Contents |
| --- | --- |
| backend/app/services/monthly_training.py | Daily aggregation, origin-safe examples, model comparison, blocked backtests and direct prediction |
| backend/app/services/outlook_service.py | Trusted artifact loading, checksum checks, fallback, monthly and annual outputs |
| backend/app/services/outlook_sources.py | Recent archive coverage and optional external seasonal data |
| backend/trained_models/outlook/aquasense_12_month_outlook.pkl | Versioned fitted preprocessing, ML benchmark, selected method by lead and historical references |
| backend/trained_models/outlook | Feature schema, model version, training report with all model comparisons, monthly summaries and backtest records |
| src/pages/Outlook.tsx | Location selector, time series, per-month table, backtests and source details |

| Method | Path | Response |
| --- | --- | --- |
| GET | /api/outlook/locations | Valid identifiers and coordinates |
| GET | /api/outlook/model-info | Dates, version, features of the experiment, fitted methods and limitations |
| POST | /api/outlook/12-months | Send `{"city":"Pune"}` for a dated 12-month outlook with method, range, actual test skill, annual comparison and separate provider results |
| GET | /api/outlook/backtest-results | Lead-level scores, validation and test comparisons, fold definitions and baseline evidence |

Use the Windows setup above to run the bundled fitted model. The following commands reproduce the separate monthly experiment and static export from the project root.

```powershell
.\.venv\Scripts\python.exe scripts\train_monthly_outlook.py
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe scripts\export_monthly_outlook.py
```

Set `AQUASENSE_TEST_NETWORK=1` to include live provider checks. The local application supports on-demand requests. The hosted edition displays dated FastAPI exports. After a published issue expires, it displays the current twelve calendar months using historical medians and labelled ranges until a fresh export is published. The local backend checks for a same-issue provider forecast and accepts only full target months. The November 2026 issue included six complete ECMWF SEAS5 months, December 2026–May 2027. Coverage changes with each provider run.

External seasonal values come from the ECMWF ensemble mean delivered by Open-Meteo under CC BY 4.0. They are displayed as a separate comparison. [ECMWF seasonal guidance](https://www.ecmwf.int/en/forecasts/documentation-and-support/seasonal) · [Open-Meteo seasonal API](https://open-meteo.com/en/docs/seasonal-forecast-api)


## Monthly Rainfall Model Explorer

In the sidebar choose **Monthly Model Explorer**, then a city, target month and approach. Changing approach preserves the city and month. The explorer displays experimental outputs from the selected fitted model. The **12-month outlook** tab retains the separately validated choice of baseline or model at each lead.

| Approach | Artifact and target | Explanation |
| --- | --- | --- |
| Regression | Newly fitted monthly Ridge estimates the target month's total rainfall. | Scaled numeric and one-hot inputs multiplied by their coefficients give signed contributions in mm. Add the intercept and seasonal median, then floor the result at zero. |
| Classification | A separate monthly distance-weighted KNN classifies below-normal, near-normal or above-normal monthly totals. | The model returns genuine probabilities and the 21 historical training neighbors used for the vote. Ties on a tercile boundary belong to near normal. |
| Ensemble learning | The previously fitted 48-tree monthly Extra Trees benchmark estimates the same monthly total as Ridge. | Per-tree estimates show disagreement. Global impurity importance describes the fitted splits. |
| Clustering | The original fitted daily K-Means assigns historical days from the selected city and calendar month. | City-level PCA, cluster profiles and rainfall distributions describe historical conditions. Historical months are ranked by their distance to the typical profile for that city and calendar month. |

The supervised models use 18,864 direct examples from 2,016 complete city-months. Day-level next-day estimators are independent. The new classifier compared KNN with multinomial logistic regression across the original three validation blocks (July 2022 through December 2023). Labels for training rows use historical city-month terciles available at each origin. Validation and test thresholds are frozen at each fitting cutoff. KNN obtained 0.3446 validation macro-F1 against 0.2487 for logistic regression.

On 2025 held-out outcomes pooled across leads, Ridge MAE was 47.14 mm, monthly Extra Trees MAE was 72.90 mm and the seasonal mean MAE was 46.64 mm. Monthly KNN accuracy was 39.29% against 50.00% for the training-frequency baseline. KNN macro-F1 was 0.3205 against 0.2876 for that baseline. Each of the twelve leads has 288 held-out city-months. Outcomes repeat across leads, and seven years provide only seven calendar-month observations per city.

The explorer shows a historical 10th–90th percentile range for rainfall. KNN probabilities have no established future calibration. The clustering separation scores use the documented historical pre-2025 evaluation sample. Current fitted inference requires a verified completed origin window. If observations are unavailable, the local server returns the actual seasonal reference with the reason. An expired static issue only supplies historical references or observed analogues.

### Explorer API and reproducibility

| Route | Response |
| --- | --- |
| GET /api/explorer/catalog | Supported city coordinates, the current twelve selectable months, fitted algorithms and feature names |
| POST /api/explorer/prediction | Send city, target_month (YYYY-MM) and family (regression, classification, ensemble or clustering). The typed response includes the issue, lead, historical series, selected outcome, explanation and backtest URL where applicable. |
| GET /api/explorer/backtests/{family}/{lead} | Validation, 2025 test and seasonal benchmark metrics, with scatter or confusion and frequency data |
| GET /api/explorer/climatology?city=Pune&month=7 | Observed July totals by year, median and historical reference range |
| GET /api/explorer/profiles?city=Pune&month=7 | Actual historical assignments, projected centroids, profiles, distances and analogues |

The fitted Ridge and classifier, schema, checksum manifest, classification backtest rows and training report are under `backend/trained_models/explorer/`. The integrated service checks provenance against the master CSV and the saved monthly outlook artifact. The React frontend reads the API on demand in local mode and exports of the same responses in the private hosted edition.

From the repository root, after installing the existing project dependencies:

```powershell
.\.venv\Scripts\python.exe scripts\train_explorer.py
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe scripts\export_explorer.py
```

The training script reloads the saved estimators, reconstructs the fitted outputs and checks the frozen class thresholds. Separate integration tests cover unsupported months, model availability, stale inputs, held-out scores, and K-Means distances, zero-member groups and actual analogues.
