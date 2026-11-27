export type ModelKind =
  "regression" | "classification" | "ensemble" | "clustering";
export type Page = "overview" | "dataset" | ModelKind | "prediction";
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
  origin: "local" | "api";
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
  missing_features: string[];
  current_input_verified: boolean;
}
export interface RegressionPrediction {
  rainfall_mm: number;
}
export interface ClassificationPrediction {
  rain: boolean;
  probability?: number;
}
export interface EnsemblePrediction {
  rainfall_mm: number;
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
  dataset_available: boolean;
  models: Record<ModelKind, boolean>;
}
