import { api } from "./api";
import { field, nextDay } from "./dataset";
import type {
  BackendStatus,
  Dataset,
  PredictionResponse,
  TrainingReport,
} from "./types";
export async function replay(
  data: Dataset,
  status: BackendStatus,
  report: TrainingReport,
  city: string,
  day: string,
): Promise<PredictionResponse> {
  const file = status.files?.[city];
  if (!file) throw Error("No saved model run for this location.");
  const runs = await api.archiveRows(file),
    row = runs[day];
  if (!row || row.length !== 5)
    throw Error("No saved model run for this date.");
  const [raw, label, p, ensemble, cluster] = row,
    target = nextDay(day);
  const c = field(data, "city")!,
    d = field(data, "date")!,
    r = field(data, "rainfall")!;
  const following = data.rows.find((v) => v[c] === city && v[d] === target);
  const actual = following && following[r] !== "" ? Number(following[r]) : null;
  const amount = (mm: number | null) =>
    mm === null
      ? null
      : {
          raw_mm: mm,
          rainfall_mm: Math.max(0, mm),
          error_mm: actual === null ? null : Math.max(0, mm) - actual,
        };
  const reg = amount(raw),
    ens = amount(ensemble);
  return {
    city,
    observation_date: day,
    prediction_date: target,
    mode: "historical",
    period: target.startsWith("2025")
      ? "Held-out 2025 target"
      : target < "2025-01-01"
        ? "Pre-test training / validation period"
        : "Outside 2025 evaluation",
    actual_rainfall_mm: actual,
    actual_rain: actual === null ? null : actual >= 1,
    regression: reg,
    ensemble: ens,
    ensemble_minus_regression_mm:
      reg && ens ? ens.rainfall_mm - reg.rainfall_mm : null,
    classification:
      label === null
        ? null
        : {
            rain: label === 1,
            probability: p ?? undefined,
            matches_actual:
              actual === null ? null : (label === 1) === actual >= 1,
          },
    clustering:
      cluster === null
        ? null
        : {
            cluster_id: String(cluster),
            label: report.clustering?.cluster_labels?.[String(cluster)] ?? "",
          },
    issues: status.model_errors,
  };
}
