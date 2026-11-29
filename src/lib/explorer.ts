import type { OutlookLocation } from "./outlook";

export type Family =
  "regression" | "classification" | "ensemble" | "clustering";
export interface Catalog {
  issue_month: string;
  months: { target_month: string; lead: number }[];
  locations: OutlookLocation[];
  models: Record<
    Family,
    {
      algorithm: string;
      available: boolean;
      features: string[];
      error: string | null;
    }
  >;
}
export interface Reference {
  median_mm: number;
  mean_mm: number;
  low_mm: number;
  high_mm: number;
  observations: { year: number; rainfall_mm: number }[];
  method: string;
}
export interface Contribution {
  feature: string;
  value: number;
  coefficient: number;
  contribution_mm: number;
}
export interface AmountOutput {
  raw_mm: number;
  rainfall_mm: number;
  difference_from_median_mm: number;
  baseline_mm: number;
  intercept_mm: number;
  contributions: Contribution[];
  regression_mm: number;
  tree_count: number;
  tree_outputs_mm: number[];
  feature_importance: { feature: string; importance: number }[];
}
export interface CategoryOutput {
  label: string;
  class_order: string[];
  probabilities: Record<string, number>;
  explanation: {
    type: "neighbors" | "logistic";
    neighbors?: {
      city: string;
      issue_month: string;
      target_month: string;
      label: string;
      distance: number;
    }[];
    classes?: {
      label: string;
      intercept: number;
      logit: number;
      contributions: {
        feature: string;
        value: number;
        coefficient: number;
        contribution: number;
      }[];
    }[];
  };
  thresholds: {
    lower_mm: number;
    upper_mm: number;
    tied: boolean;
    tie_rule: string;
  };
}
export interface PatternOutput {
  evaluation?: {
    metrics: { silhouette?: number; davies_bouldin?: number };
    evaluation_set: string;
  };
  observed_days: number;
  years: number[];
  source: string;
  distance_method: string;
  analogues: {
    period: string;
    distance: number;
    profile: Record<string, number>;
  }[];
  clusters: {
    cluster_id: string;
    label: string;
    days: number;
    share: number;
    mean_distance: number | null;
    centroid_pc1: number;
    centroid_pc2: number;
    centroid_profile: Record<string, number>;
    observed_profile: Record<string, number>;
    rainfall_distribution: { bin: string; days: number }[];
  }[];
  pca: {
    date: string;
    cluster_id: string;
    label: string;
    pc1: number;
    pc2: number;
  }[];
  pca_variance_ratio: number[];
  centroid_distance_method: string;
  pca_method: string;
  features: string[];
  seasonal_patterns: {
    season: string;
    days: number;
    mean_daily_rainfall_mm: number;
    cluster_counts: Record<string, number>;
  }[];
}
export interface Metrics {
  n: number;
  mae_mm: number;
  rmse_mm: number;
  baseline_mae_mm: number;
  accuracy: number;
  macro_f1: number;
  baseline_accuracy: number;
  baseline_macro_f1: number;
}
export interface ExplorerEvidence {
  validation: Metrics;
  test: Metrics;
  scatter?: {
    city: string;
    target_month: string;
    actual_mm: number;
    predicted_mm: number;
  }[];
  confusion_matrix?: number[][];
  class_frequency?: { label: string; actual: number; predicted: number }[];
}
export interface ExplorerResult {
  city: string;
  family: Family;
  target_month: string;
  issue_month: string;
  issued_at: string;
  lead: number;
  algorithm: string;
  version: string;
  prediction_type:
    "experimental_model" | "historical_analogues" | "historical_reference";
  units: string;
  source: string;
  warnings: string[];
  reference: Reference;
  output: AmountOutput | CategoryOutput | PatternOutput | Record<string, never>;
  features: Record<string, string | number>;
}
