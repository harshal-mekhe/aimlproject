export type ModelKind =
  "regression" | "classification" | "ensemble" | "clustering";
export type Page =
  "overview" | "dataset" | ModelKind | "prediction" | "outlook";
export type Role =
  | "city"
  | "date"
  | "rainfall"
  | "temperature"
  | "humidity"
  | "wind"
  | "season"
  | "rainfall_lag"
  | "rolling_rainfall"
  | "pressure"
  | "target";
export interface Feature {
  name: string;
  label: string;
  type: "string" | "number" | "date";
  group: string;
  description: string;
  role?: Role;
  unit?: string;
  required?: boolean;
}
export interface FeatureSchema {
  columns: Feature[];
  source?: string;
  districts?: Record<string, string>;
}
export type Row = Record<string, string>;
export interface DatasetSummary {
  supervised_records?: number | null;
  rainfall_mean_mm?: number;
  rainfall_max_mm?: number;
  rain_days?: number;
  records: number;
  columns: number;
  locations: number | null;
  from: string | null;
  to: string | null;
  missing: number;
  source: string;
}
export interface Dataset {
  rows: Row[];
  headers: string[];
  schema: FeatureSchema | null;
  summary: DatasetSummary;
  cities: string[];
  origin: "local" | "api" | "archive";
  filename: string;
  csv: string;
  duplicates: number;
}
export interface ChartPoint {
  name: string;
  value: number;
  series?: number;
  x?: number;
  group?: string;
}
export interface ChartData {
  points: ChartPoint[];
  unit?: string;
  xLabel?: string;
  yLabel?: string;
  seriesLabel?: string;
  valueLabel?: string;
}
export interface ModelMetadata {
  report_note?: string;
  metric_source?: string;
  feature_schema_source?: string;
  features?: string[];
  label_source?: string;
  centroid_rainfall_mm?: Record<string, number>;
  provenance?: {
    comparability?: string;
    reference_differences?: {
      metric: string;
      brief_reference: number;
      recomputed: number;
    }[];
  };
  selected_model: string;
  evaluation_set: string;
  metrics: Record<string, number>;
  comparison: { name: string; metrics: Record<string, number> }[];
  charts: Record<string, ChartData>;
  confusion_matrix?: [[number, number], [number, number]];
  cluster_labels?: Record<string, string>;
}
export type TrainingReport = Partial<Record<ModelKind, ModelMetadata>>;
export interface WeatherObservation {
  city: string;
  date: string;
  source: string;
  values: Record<string, string | number | null>;
  rainfall_history?: { date: string; rainfall_mm: number }[];
  missing_features: string[];
  current_input_verified: boolean;
}
export interface RegressionPrediction {
  rainfall_mm: number;
  raw_mm?: number;
  error_mm?: number | null;
}
export interface ClassificationPrediction {
  rain: boolean;
  matches_actual?: boolean | null;
  probability?: number;
}
export interface EnsemblePrediction {
  rainfall_mm: number;
  raw_mm?: number;
  error_mm?: number | null;
}
export interface ClusteringAssignment {
  cluster_id: string;
  label: string;
}
export interface PredictionResponse {
  city: string;
  observation_date: string;
  prediction_date: string;
  mode: "historical" | "current";
  period: string;
  actual_rainfall_mm: number | null;
  actual_rain: boolean | null;
  ensemble_minus_regression_mm: number | null;
  issues: Partial<Record<ModelKind, string>>;
  regression: RegressionPrediction | null;
  classification: ClassificationPrediction | null;
  ensemble: EnsemblePrediction | null;
  clustering: ClusteringAssignment | null;
}
export interface ApiErrorResponse {
  code:
    | "dataset_unavailable"
    | "model_unavailable"
    | "missing_features"
    | "unsupported_location"
    | "invalid_input"
    | "unavailable";
  message: string;
  fields?: string[];
}
export interface BackendStatus {
  delivery: "archive" | "fastapi";
  model_errors: Partial<Record<ModelKind, string>>;
  files?: Record<string, string>;
  dataset_error?: string;
  dataset_available: boolean;
  models: Record<ModelKind, boolean>;
}
