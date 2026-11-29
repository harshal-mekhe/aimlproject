import type {
  Catalog,
  Family,
  ExplorerResult,
  ExplorerEvidence,
} from "./explorer";
import {
  currentReference,
  issueMonth,
  type AnnualReferences,
} from "./outlookCalendar";
import type {
  Outlook,
  OutlookInfo,
  OutlookLocation,
  LeadScore,
} from "./outlook";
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
  explorerCatalog: async (signal?: AbortSignal) => {
    const catalog = await json<Catalog>(
      archiveMode ? "/explorer/catalog.json" : "/explorer/catalog",
      { signal },
    );
    const current = issueMonth(new Date());
    if (!archiveMode || catalog.issue_month === current) return catalog;
    const [year, month] = current.split("-").map(Number);
    return {
      ...catalog,
      issue_month: current,
      months: Array.from({ length: 12 }, (_, i) => ({
        lead: i + 1,
        target_month: new Date(Date.UTC(year, month + i, 1))
          .toISOString()
          .slice(0, 7),
      })),
    };
  },
  explorerResult: async (
    city: string,
    target_month: string,
    family: Family,
    signal?: AbortSignal,
  ) => {
    if (!archiveMode)
      return json<ExplorerResult>("/explorer/prediction", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ city, target_month, family }),
        signal,
      });
    const results = await json<Record<Family, ExplorerResult>>(
      "/explorer/cities/" +
        encodeURIComponent(city) +
        "/" +
        target_month.slice(5) +
        ".json",
      { signal },
    );
    const result = results[family];
    const current = issueMonth(new Date());
    if (result.issue_month === current && result.target_month === target_month)
      return result;
    const [y, m] = current.split("-").map(Number),
      [ty, tm] = target_month.split("-").map(Number);
    const lead = 12 * (ty - y) + tm - m;
    if (lead < 1 || lead > 12)
      throw Error("The monthly issue has changed. Refresh the month selector.");
    const historical = family === "clustering";
    return {
      ...result,
      issue_month: current,
      target_month,
      lead,
      issued_at: new Date().toISOString(),
      prediction_type: historical
        ? ("historical_analogues" as const)
        : ("historical_reference" as const),
      output: historical ? result.output : {},
      features: {},
      units: historical ? result.units : "mm",
      warnings: [
        historical
          ? "Historical observations grouped by the selected calendar month."
          : "The published fitted run has expired. A fresh run requires the local FastAPI application.",
      ],
    };
  },
  explorerEvidence: (family: Family, lead: number, signal?: AbortSignal) =>
    json<ExplorerEvidence>(
      archiveMode
        ? "/explorer/backtests/" + family + "/" + lead + ".json"
        : "/explorer/backtests/" + family + "/" + lead,
      { signal },
    ),
  summary: () =>
    json<DatasetSummary>(archiveMode ? "/summary.json" : "/dataset/summary"),
  outlookLocations: (signal?: AbortSignal) =>
    json<OutlookLocation[]>(
      archiveMode ? "/outlook/locations.json" : "/outlook/locations",
      { signal },
    ),
  outlookInfo: (signal?: AbortSignal) =>
    json<OutlookInfo>(
      archiveMode ? "/outlook/model-info.json" : "/outlook/model-info",
      { signal },
    ),
  outlookScores: (signal?: AbortSignal) =>
    json<{ leads: LeadScore[] }>(
      archiveMode
        ? "/outlook/backtest-results.json"
        : "/outlook/backtest-results",
      { signal },
    ),
  outlook: async (city: string, signal: AbortSignal) => {
    if (!archiveMode)
      return json<Outlook>("/outlook/12-months", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ city }),
        signal,
      });
    const name = encodeURIComponent(city) + ".json",
      saved = await json<Outlook>("/outlook/cities/" + name, { signal }),
      now = new Date();
    if (saved.forecast_origin === issueMonth(now)) return saved;
    const refs = await json<AnnualReferences>("/outlook/references/" + name, {
      signal,
    });
    return currentReference(saved, refs, now);
  },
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
