import type {
  ApiErrorResponse,
  BackendStatus,
  FeatureSchema,
  TrainingReport,
  WeatherObservation,
  PredictionResponse,
} from "./types";
const base = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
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
  status: () => json<BackendStatus>("/status"),
  schema: () => json<FeatureSchema>("/dataset/schema"),
  csv: async () => (await request("/dataset/download")).text(),
  report: () => json<TrainingReport>("/models/report"),
  observation: (city: string, date: string, signal: AbortSignal) =>
    json<WeatherObservation>(
      "/observations?" + new URLSearchParams({ city, date }),
      { signal },
    ),
  predict: (city: string, observation_date: string) =>
    json<PredictionResponse>("/predictions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ city, observation_date }),
    }),
};
