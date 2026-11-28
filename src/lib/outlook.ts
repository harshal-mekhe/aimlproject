export interface OutlookLocation {
  city: string;
  latitude_requested: number;
  longitude_requested: number;
}
export interface OutlookMonth {
  horizon: number;
  target_month: string;
  rainfall_mm: number;
  baseline_mm: number;
  median_mm: number;
  reference_low_mm: number;
  reference_high_mm: number;
  reference_years: number;
  tercile_low_mm: number;
  tercile_high_mm: number;
  method: string;
  source_type: "model" | "climatology" | "persistence";
  skill_demonstrated: boolean;
  skill_vs_mean: number | null;
  category: string;
}
export interface LeadScore {
  lead: number;
  method: string;
  mae: number;
  rmse: number;
  bias: number;
  climatology_mae: number;
  climatology_rmse: number;
  skill: number | null;
  cases: number;
  range_coverage: number | null;
  candidate: string;
  candidate_mae: number;
}
export interface SeasonalEntry {
  target_month: string;
  rainfall_mm: number;
}
export interface SeasonalSource {
  source: string;
  status: string;
  details: string;
  months: SeasonalEntry[];
  url: string;
  issued_at?: string | null;
}
export interface Outlook {
  reference_only?: boolean;
  created_at: string;
  forecast_origin: string;
  observation_cutoff: string | null;
  location: string;
  model_version: string;
  months: OutlookMonth[];
  annual: {
    estimated_mm: number;
    historical_median_mm: number | null;
    historical_periods: number;
    monsoon_mm: number;
    peak_month: string;
  };
  origin_history: string;
  range_method: string;
  warnings: string[];
  external: SeasonalSource;
  evaluation: LeadScore[];
}
export interface OutlookInfo {
  version: string;
  training_period: string;
  test_period: string;
  training_examples: number;
  monthly_totals: number;
  city_count: number;
  candidates: string[];
  selection_rule: string;
  selection_period: string;
  range_method: string;
  origin_definition: string;
  limitations: string[];
  range_test_coverage: number;
  trained_models: string[];
}
