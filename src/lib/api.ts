import type {
  ApiErrorResponse,
  DatasetSummary,
  BackendStatus,
  FeatureSchema,
  TrainingReport,
  WeatherObservation,
  PredictionResponse,
} from "./types";
export const archiveMode =
  import.meta.env.VITE_HISTORICAL_ARCHIVE === "1" &&
  !import.meta.env.VITE_API_BASE_URL;
const base = (
  import.meta.env.VITE_API_BASE_URL || (archiveMode ? "/archive" : "/api")
).replace(/\/$/, "");
export const configured = Boolean(base);
export class ApiError extends Error {
  constructor(public detail: ApiErrorResponse) {
    super(detail.message);
  }
}
async function request(path: string, init?: RequestInit) {
  if (!configured)
    throw new ApiError({
      code: "unavailable",
      message: "Backend not connected",
    });
  const response = await fetch(base + path, {
    ...init,
    signal: init?.signal
      ? AbortSignal.any([init.signal, AbortSignal.timeout(20000)])
      : AbortSignal.timeout(20000),
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    const detail = body.detail ?? body;
    throw new ApiError(
      typeof detail.message === "string"
        ? detail
        : {
            code: "unavailable",
            message: "The backend could not complete this request.",
          },
    );
  }
  return response;
}
async function json<T>(path: string, init?: RequestInit): Promise<T> {
  return (await request(path, init)).json();
}
export const api = {
  summary: () =>
    json<DatasetSummary>(archiveMode ? "/summary.json" : "/dataset/summary"),
  status: () => json<BackendStatus>(archiveMode ? "/manifest.json" : "/health"),
  schema: () =>
    json<FeatureSchema>(archiveMode ? "/schema.json" : "/dataset/columns"),
  csv: async () => {
    if (!archiveMode) return (await request("/dataset/download")).text();
    const response = await request("/master.csv.gz");
    if (!response.body) throw Error("The archived master CSV is unavailable.");
    return new Response(
      response.body.pipeThrough(new DecompressionStream("gzip")),
    ).text();
  },
  report: () => json<TrainingReport>(archiveMode ? "/models.json" : "/models"),
  observation: (city: string, date: string, signal: AbortSignal) =>
    json<WeatherObservation>(
      "/observations?" + new URLSearchParams({ city, date }),
      { signal },
    ),
  currentObservation: (city: string, signal: AbortSignal) =>
    json<WeatherObservation>(
      "/observations/current?" + new URLSearchParams({ city }),
      { signal },
    ),
  predictCurrent: (city: string) =>
    json<PredictionResponse>("/predict/current", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city }),
    }),
  archiveRows: (file: string) =>
    json<Record<string, (number | null)[]>>("/" + file),
  predict: (city: string, observation_date: string) =>
    json<PredictionResponse>("/predict/historical", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city, observation_date }),
    }),
};
