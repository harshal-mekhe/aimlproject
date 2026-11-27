# AquaSense AI

Maharashtra Rainfall Prediction and Weather Pattern Analysis is a seven-section AIML project dashboard. Part 1 includes a working React and TypeScript frontend, local CSV exploration, educational model views and a typed FastAPI client. The supplied historical scores and dataset specifications are reference values. No trained pipelines or observations ship with the frontend.

## Run locally

Use Node.js 22.12 or newer.

```sh
npm ci
npm run dev
```

Run `npm run build` for the TypeScript check and Vite production bundle. Use `npm run preview` to serve the built site. Vite serves hash-based section links, including deep links such as `/#classification`. Tailwind CSS, Recharts and Lucide React are included. Fonts are self-hosted.

## Project structure

| Path                                | Contents                                                                                                |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `src/main.tsx`                      | Application shell, hash navigation, mobile drawer and theme preference                                  |
| `src/pages/Home.tsx`                | Project overview, problem statement, workflow, objectives and applications                              |
| `src/pages/Dataset.tsx`             | Dataset overview, import dialog, preview, visualization selector, features and preprocessing            |
| `src/pages/Model.tsx`               | Four distinct sections for regression, classification, ensemble learning and clustering                 |
| `src/pages/Prediction.tsx`          | PredictionForm, observation validation, PredictionResults, comparison and historical context            |
| `src/components/Navigation.tsx`     | Sidebar and Navbar                                                                                      |
| `src/components/UI.tsx`             | DatasetStatCard, accessible dialog, panels, tabs and empty states                                       |
| `src/components/DatasetTable.tsx`   | Search, sort, pagination and filtered CSV export                                                        |
| `src/components/DatasetVisuals.tsx` | Date, location, seasonal and distribution charts and pairwise numeric correlations                      |
| `src/components/ModelTools.tsx`     | ModelExplanation, ModelMetrics, ModelComparison, ConfusionMatrix, interactive tree and neighbor lessons |
| `src/components/Charts.tsx`         | RainfallChart and ClusterVisualization                                                                  |
| `src/lib/types.ts`                  | Data, observation, report, prediction, error and chart contracts                                        |
| `src/lib/api.ts`                    | Centralized HTTP client                                                                                 |
| `src/lib/workspace.tsx`             | Connection lifecycle, imported data and report state                                                    |
| `src/lib/dataset.ts`                | CSV and schema validation, actual-row summary and downloads                                             |
| `src/lib/models.ts`                 | Model explanations and historical reference metrics                                                     |
| `src/lib/nav.ts`                    | Seven-section navigation                                                                                |
| `public/`                           | Brand icon and original terrain illustration                                                            |
| `src/style.css`                     | Tailwind entry point, responsive styles, colors and focus states                                        |

## Demonstrating Part 1

1. Open Project Overview and follow the six-stage workflow.
2. Open Dataset Explorer. Import the real master CSV and optionally its feature schema. The CSV alone enables record counts, missing-cell counts, searchable/sortable pages, filtered export and the original download. Schema-mapped roles unlock dates, supported cities, validation and charts.
3. Explore each model’s Explanation, Algorithm comparison and Evaluation charts tabs. The initial metrics are approximate historical results supplied with the project. Report-dependent visuals wait for the matching evaluation outputs. The KNN diagram and tree lesson explain method mechanics.
4. Open Rainfall Prediction. After a schema-backed CSV import, select a city and target date. The observation and history are limited to the previous calendar date and earlier. Local files stay in memory for this browser session. Inference requires the backend-managed copy of the dataset and available trained artifacts.

### CSV handling

The expected master file is `aquasense_master_daily.csv`, covering 1 January 2019 through 31 December 2025 at 24 selected Maharashtra city-coordinate locations, with 61,368 rows and 40 columns. Reference figures are replaced by actual imported counts. The parser validates headers, row width, schema coverage, numeric values, ISO dates and nonnegative observed rainfall. It drops identical rows and rejects conflicting mapped city/date keys. Blank cells are counted after deduplication. Report business-specific missing sentinels as empty fields before import. Download master CSV returns the original file text. Filtered export uses the current table order and quotes or escapes spreadsheet formulas.

## Part 2 FastAPI contract

Set `VITE_API_BASE_URL` before building, for example to your deployed HTTPS API origin plus `/api/v1`. Keep secrets on the server. Configure CORS for the frontend origin. With the variable unset the app opens in disconnected mode. Supply the wire formats in `src/lib/types.ts`. Adapt existing artifact formats on the server without changing their scientific definitions.

| Method and endpoint                        | Response                                                                                                                                             |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| GET `/status`                              | `BackendStatus` with `dataset_available` and four model availability flags. Set flags after successfully loading and testing the relevant artifacts. |
| GET `/dataset/download`                    | Real consolidated CSV, UTF-8 text. The client derives the summary, locations and visualizations from these rows.                                     |
| GET `/dataset/schema`                      | `FeatureSchema` adapted from the authoritative `feature_schema.json`.                                                                                |
| GET `/models/report`                       | `TrainingReport` adapted from `training_report.json` plus saved held-out evaluation outputs. Members are optional by model family.                   |
| GET `/observations?city=…&date=YYYY-MM-DD` | Verified `WeatherObservation` for the input day with raw/source field names in `values`, source, missing required features and freshness flag.       |
| POST `/predictions`                        | Send `{city, observation_date}`. Receive `PredictionResponse` with the same city/date and the next calendar date as `prediction_date`.               |

### Schema and role mapping

Declare `columns` with the exact CSV field `name`, display `label`, `type` (string, number or date), `group`, `description`, optional `unit`, optional `required` and optional semantic `role`. Use the authoritative schema to identify fields. `role` is an API annotation, separate from the CSV header. Recognized semantics are city, date, rainfall, temperature, humidity, wind, pressure, season, rainfall_lag, rolling_rainfall and target. Assign one primary city, date, rainfall and temperature field. Rainfall is in millimetres. Supply an explicit seasonal category for seasonal grouping. All columns appear in the table. Include verified city-to-district mappings only in optional `districts`. A schema can declare `source` for attribution.

### Reports and evaluation artifacts

Each available family contains selected_model, evaluation_set, metrics, comparison, charts and optional confusion_matrix or cluster_labels. Metrics use mae, mse, rmse, r2, accuracy, macro_f1, rain_recall, silhouette and davies_bouldin as appropriate. Supply accuracy, rain recall and probabilities as fractions in [0,1]. Each comparison row has a model name and its measured metrics. Missing authoritative metrics display a dash. The historical clustering scores refer to a sampled training set. Other supplied historical scores refer to the held-out 2025 test set.

Charts accept `ChartData`, a points array and optional axis/series labels. Each point has a name and numerical value. Supply series for a second line or bar, x for numerical scatter coordinates and group for fitted cluster labels. Use the following chart keys.

| Family         | Chart keys and meaning                                                                                                                                                                                                                       |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Regression     | actual_predicted pairs observed value and prediction series by test observation. residuals plots predicted x against actual-minus-predicted value.                                                                                           |
| Classification | accuracy and macro_f1 by algorithm, with explicit units. Supply the confusion matrix as actual rows and predicted columns ordered No Rain, Rain.                                                                                             |
| Ensemble       | feature_importance when produced by the fitted model. Comparison rows contain the tree-based algorithms evaluated.                                                                                                                           |
| Clustering     | pca (x=PC1, value=PC2, group=fitted descriptive label), distribution, city_distribution, characteristics and k_selection. Pair city/feature bars using series and explicit series labels. Supply cluster_labels keyed by fitted identifiers. |

### Inference

Read the saved Polynomial Ridge Regression, KNN (K=21), Extra Trees Regressor and two-cluster K-Means pipelines from trusted server-side artifacts. Preserve preprocessing and feature order. Return the individual outputs independently. Use null for an unavailable model. Regression and ensemble each have rainfall_mm. Classification has rain and optional probability **of the Rain class**, using the fitted class order. Rain means next-day rainfall of at least 1 mm. Clustering has cluster_id and label for the input observation. The frontend resolves its display label using fitted report metadata.

The server must validate supported city, exact observation date, required numeric fields, contiguous lag history, rolling windows, artifact/schema compatibility and source provenance before inference. Local browser imports cannot establish backend provenance. Distinguish historical from current in mode. Only mark current_input_verified true for fresh verified observations on the current Maharashtra date. Both the observation and prediction responses must agree with the selection. Return a 4xx or 503 error using `{detail: {code, message, fields?}}` for unsupported_location, missing_features, model_unavailable, dataset_unavailable, invalid_input or unavailable.

### Remaining integration

Provide the actual master CSV, authoritative schema, training report, model binaries, fitted cluster label mapping and held-out evaluation records. Implement FastAPI handlers with Pandas and NumPy for validation and scikit-learn for the existing pipelines. Pin the original training-library versions, run smoke predictions against known records, and verify metrics, feature order, probability class mapping, units and dates. Connect the API URL and verify end-to-end historical demonstrations. Current predictions additionally require a verified, up-to-date observation and enough prior history. This academic application does not provide official forecasts or emergency warnings.
