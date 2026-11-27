import { useState, useMemo, useEffect, useRef } from "react";
import {
  CloudRain,
  Search,
  CalendarDays,
  MapPin,
  FlaskConical,
  ChartLine,
  GitBranch,
  Layers3,
  ScatterChart,
  Info,
} from "lucide-react";
import { useWorkspace } from "../lib/workspace";
import type {
  Dataset,
  WeatherObservation,
  PredictionResponse,
} from "../lib/types";
import { api } from "../lib/api";
import { field, formatDate, nextDay, validDate } from "../lib/dataset";
import { PageTitle, Panel, Empty, Notice, IconBox } from "../components/UI";
import { RainfallChart } from "../components/Charts";
function localObservation(
  d: Dataset,
  city: string,
  date: string,
): WeatherObservation | null {
  const c = field(d, "city"),
    t = field(d, "date");
  if (!c || !t || !d.schema) return null;
  const row = d.rows.find((r) => r[c] === city && r[t] === date);
  if (!row) return null;
  const features = d.schema.columns.filter((f) => f.role !== "target");
  return {
    city,
    date,
    source: d.summary.source,
    values: Object.fromEntries(
      features.map((f) => [f.name, row[f.name] || null]),
    ),
    missing_features: features
      .filter((f) => f.required && !row[f.name])
      .map((f) => f.label),
    current_input_verified: false,
  };
}
const todayIndia = () =>
  new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Kolkata",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(new Date());
function verifiedResult(
  raw: PredictionResponse,
  city: string,
  date: string,
): boolean {
  const n = (v: unknown) =>
    typeof v === "number" && Number.isFinite(v) && v >= 0;
  return (
    raw.city === city &&
    raw.observation_date === date &&
    raw.prediction_date === nextDay(date) &&
    ["current", "historical"].includes(raw.mode) &&
    (!raw.regression || n(raw.regression.rainfall_mm)) &&
    (!raw.ensemble || n(raw.ensemble.rainfall_mm)) &&
    (!raw.classification ||
      (typeof raw.classification.rain === "boolean" &&
        (raw.classification.probability === undefined ||
          (n(raw.classification.probability) &&
            raw.classification.probability <= 1)))) &&
    (!raw.clustering ||
      (typeof raw.clustering.label === "string" && !!raw.clustering.label))
  );
}
export function PredictionResults({
  result,
}: {
  result: PredictionResponse | null;
}) {
  const r = result;
  return (
    <Panel title="Prediction results" extra={<CloudRain size={18} />}>
      <div className="output-grid">
        {(
          [
            [
              "Regression",
              ChartLine,
              "blue",
              r?.regression ? r.regression.rainfall_mm.toFixed(2) + " mm" : "—",
              "Next-day rainfall amount",
            ],
            [
              "Classification",
              GitBranch,
              "teal",
              r?.classification
                ? r.classification.rain
                  ? "Rain"
                  : "No Rain"
                : "—",
              r?.classification?.probability != null
                ? "Estimated rain probability " +
                  (r.classification.probability * 100).toFixed(1) +
                  "%"
                : "Next-day rain threshold · 1 mm",
            ],
            [
              "Ensemble",
              Layers3,
              "violet",
              r?.ensemble ? r.ensemble.rainfall_mm.toFixed(2) + " mm" : "—",
              "Independent next-day estimate",
            ],
            [
              "Clustering",
              ScatterChart,
              "amber",
              r?.clustering?.label ?? "—",
              "Pattern of the input observation",
            ],
          ] as const
        ).map(([k, I, c, value, note]) => (
          <div className="output-card" key={k}>
            <div className="inline-title">
              <IconBox icon={I} small color={c} />
              <h3>{k}</h3>
            </div>
            <strong>{value}</strong>
            <small>{note}</small>
          </div>
        ))}
      </div>
      {r?.classification?.probability != null && (
        <p>
          Estimated probabilities depend on model calibration on held-out
          observations.
        </p>
      )}
      {r && (
        <p>
          {r.mode === "historical"
            ? "Historical demonstration"
            : "Current prediction"}{" "}
          · {r.city} · {formatDate(r.prediction_date)}
        </p>
      )}
    </Panel>
  );
}
export function PredictionForm() {
  const { data, status, loading, report } = useWorkspace();
  const [city, setCity] = useState(""),
    [chosen, setChosen] = useState(""),
    [date, setDate] = useState(""),
    [obs, setObs] = useState<WeatherObservation | null>(null),
    [fetching, setFetching] = useState(false),
    [running, setRunning] = useState(false),
    [error, setError] = useState(""),
    [result, setResult] = useState<PredictionResponse | null>(null);
  const sequence = useRef(0);
  const selected = Boolean(data?.cities.includes(city.trim())),
    cityField = data && field(data, "city"),
    dateField = data && field(data, "date"),
    rainField = data && field(data, "rainfall");
  const history = useMemo(
    () =>
      data && cityField && dateField && selected
        ? data.rows
            .filter(
              (r) => r[cityField] === city.trim() && validDate(r[dateField]),
            )
            .sort((a, b) => a[dateField].localeCompare(b[dateField]))
        : [],
    [data, cityField, dateField, city, selected],
  );
  const target =
    date ||
    (history.length && dateField
      ? nextDay(history[history.length - 1][dateField])
      : "");
  const observed =
    target && validDate(target)
      ? new Date(Date.parse(target) - 86400000).toISOString().slice(0, 10)
      : "";
  const remote = data?.origin === "api";
  const readyModels =
    remote && Object.values(status?.models ?? {}).some(Boolean);
  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    sequence.current++;
    setResult(null);
    setError("");
    setObs(null);
    setRunning(false);
    setFetching(false);
    if (data && selected && observed) {
      if (remote) {
        setFetching(true);
        api
          .observation(city.trim(), observed, controller.signal)
          .then((o) => {
            if (active) {
              if (o.city !== city.trim() || o.date !== observed)
                throw Error(
                  "The observation does not match the selected city and date.",
                );
              setObs(o);
            }
          })
          .catch((e) => {
            if (active) setError(e.message);
          })
          .finally(() => {
            if (active) setFetching(false);
          });
      } else setObs(localObservation(data, city.trim(), observed));
    }
    return () => {
      active = false;
      controller.abort();
      sequence.current++;
    };
  }, [data, city, observed, selected, remote]);
  async function run() {
    if (!obs || !readyModels || obs.missing_features.length) return;
    const id = ++sequence.current;
    setRunning(true);
    setError("");
    setResult(null);
    try {
      const raw = await api.predict(city.trim(), observed);
      if (!verifiedResult(raw, city.trim(), observed))
        throw Error(
          "The prediction response failed validation. Check the model and observation metadata.",
        );
      if (
        raw.mode === "current" &&
        (!obs.current_input_verified || obs.date !== todayIndia())
      )
        throw Error(
          "Current-input verification failed. Request a historical demonstration for this observation.",
        );
      if (
        !raw.regression &&
        !raw.classification &&
        !raw.ensemble &&
        !raw.clustering
      )
        throw Error("Model not connected. No prediction was returned.");
      if (raw.clustering) {
        const label =
          report.clustering?.cluster_labels?.[raw.clustering.cluster_id];
        if (!label)
          throw Error("Fitted cluster label metadata is unavailable.");
        raw.clustering = { ...raw.clustering, label };
      }
      if (id === sequence.current) setResult(raw);
    } catch (e) {
      if (id === sequence.current) setError((e as Error).message);
    } finally {
      if (id === sequence.current) setRunning(false);
    }
  }
  const recent = history.filter((r) => dateField && r[dateField] <= observed);
  const recentRain =
    rainField && dateField
      ? recent
          .filter(
            (r) => r[rainField] !== "" && Number.isFinite(Number(r[rainField])),
          )
          .slice(-30)
          .map((r) => ({ name: r[dateField], value: Number(r[rainField]) }))
      : [];
  const monthly = useMemo(() => {
    if (!rainField || !dateField) return [];
    const byMonth = new Map<number, { sum: number; count: number }>();
    for (const row of history) {
      if (row[dateField] > observed || !row[rainField]) continue;
      const v = Number(row[rainField]);
      if (!Number.isFinite(v)) continue;
      const month = Number(row[dateField].slice(5, 7)),
        bin = byMonth.get(month) ?? { sum: 0, count: 0 };
      bin.sum += v;
      bin.count++;
      byMonth.set(month, bin);
    }
    return [...byMonth]
      .sort((a, b) => a[0] - b[0])
      .map(([m, b]) => ({
        name: new Intl.DateTimeFormat("en", {
          month: "short",
          timeZone: "UTC",
        }).format(new Date(Date.UTC(2000, m - 1, 1))),
        value: Number((b.sum / b.count).toFixed(2)),
      }));
  }, [rainField, dateField, history, observed]);
  const missing = obs?.missing_features ?? [];
  return (
    <div className="stack">
      <Panel title="Prediction inputs" extra={<FlaskConical size={19} />}>
        <div className="two-col">
          <label className="input-field">
            <span>
              <MapPin size={16} /> Maharashtra location
            </span>
            <div className="input-icon">
              <Search size={16} />
              <input
                type="search"
                list="locations"
                aria-label="Search supported locations"
                placeholder={
                  data?.cities.length
                    ? "Search supported locations"
                    : data
                      ? "Location field unavailable"
                      : "Dataset not connected"
                }
                disabled={!data?.cities.length}
                value={city}
                onChange={(e) => {
                  setCity(e.target.value);
                  setChosen(e.target.value);
                  setDate("");
                  setResult(null);
                }}
              />
            </div>
            <datalist id="locations">
              {data?.cities.map((c) => (
                <option key={c} value={c} />
              ))}
            </datalist>
            {selected && data?.schema?.districts?.[city] && (
              <small>District · {data.schema.districts[city]}</small>
            )}
          </label>
          <label className="input-field">
            <span>
              <CalendarDays size={16} /> Prediction date
            </span>
            <input
              type="date"
              value={target}
              disabled={!selected}
              onChange={(e) => {
                setDate(e.target.value);
                setResult(null);
              }}
            />
          </label>
        </div>
        {!data ? (
          <Notice>
            {loading
              ? "Loading dataset…"
              : "Dataset not connected. Import the master CSV in Dataset Explorer to select a location."}{" "}
            <a href="#dataset">Explore dataset</a>
          </Notice>
        ) : !data.cities.length ? (
          <Notice>
            Location features unavailable. Import the matching schema with the
            city role.
          </Notice>
        ) : chosen && !selected ? (
          <Notice>
            Unsupported location. Choose a city from the connected dataset.
          </Notice>
        ) : (
          !readyModels && (
            <Notice>
              Model not connected. Trained pipelines and a backend-managed
              dataset are required to run a prediction.
            </Notice>
          )
        )}
        {selected && observed && !fetching && !obs && !error && (
          <Notice>
            Required weather features missing. No observation is available for{" "}
            {formatDate(observed)}.
          </Notice>
        )}
        {missing.length > 0 && (
          <Notice>
            Required weather features missing · {missing.join(", ")}
          </Notice>
        )}
        {error && (
          <div className="error" role="alert">
            {error}
          </div>
        )}
        <div className="run-row">
          <span>
            {fetching
              ? "Loading observation…"
              : obs
                ? obs.current_input_verified && obs.date === todayIndia()
                  ? "Verified current input"
                  : "Historical demonstration"
                : "Awaiting a valid observation"}
          </span>
          <button
            className="btn primary"
            disabled={
              !readyModels ||
              !obs ||
              !!missing.length ||
              running ||
              fetching ||
              !selected
            }
            onClick={run}
          >
            <CloudRain size={16} />
            {running ? "Running models…" : "Run prediction"}
          </button>
        </div>
      </Panel>
      <Panel title="Input observation">
        <dl className="observation-grid">
          <div>
            <dt>Observation date</dt>
            <dd>{obs ? formatDate(obs.date) : "—"}</dd>
          </div>
          {(
            [
              "rainfall",
              "temperature",
              "humidity",
              "wind",
              "rainfall_lag",
              "rolling_rainfall",
              "season",
            ] as const
          ).map((role, i) => {
            const f =
              data?.schema?.columns.filter((c) => c.role === role) ?? [];
            return (
              <div key={role}>
                <dt>
                  {
                    [
                      "Rainfall",
                      "Temperature",
                      "Humidity",
                      "Wind",
                      "Rainfall history",
                      "Rolling rainfall",
                      "Seasonality",
                    ][i]
                  }
                </dt>
                <dd>
                  {obs && f.length
                    ? f
                        .map((x) =>
                          obs.values[x.name] == null
                            ? "—"
                            : String(obs.values[x.name]) + " " + (x.unit ?? ""),
                        )
                        .join(" / ")
                    : "—"}
                </dd>
              </div>
            );
          })}
          <div>
            <dt>Data source</dt>
            <dd>{obs?.source ?? "—"}</dd>
          </div>
        </dl>
      </Panel>
      <PredictionResults result={result} />
      <div className="two-col">
        <Panel title="Regression vs ensemble">
          <RainfallChart
            data={
              result?.regression && result.ensemble
                ? {
                    points: [
                      {
                        name: "Regression",
                        value: result.regression.rainfall_mm,
                      },
                      { name: "Ensemble", value: result.ensemble.rainfall_mm },
                    ],
                    unit: "mm",
                    valueLabel: "Rainfall (mm)",
                  }
                : undefined
            }
            empty="Awaiting both estimates"
            hint="Run both connected regression pipelines to compare their estimates in millimetres."
          />
        </Panel>
        <Panel title="Recent rainfall history">
          <RainfallChart
            data={
              recentRain.length
                ? {
                    points: recentRain,
                    valueLabel: "Rainfall (mm)",
                    xLabel:
                      "Up to 30 recorded observations through the input date",
                  }
                : undefined
            }
            kind="area"
            empty={
              data ? "Select a supported observation" : "Dataset not connected"
            }
            hint="Recorded rainfall for the selected location appears here."
          />
        </Panel>
      </div>
      <Panel title="Historical weather patterns">
        <RainfallChart
          data={
            monthly.length
              ? {
                  points: monthly,
                  valueLabel: "Mean daily rainfall (mm)",
                  xLabel: "Calendar month",
                  yLabel: "Recorded observations through the input date",
                }
              : undefined
          }
          empty={data ? "Awaiting location history" : "Dataset not connected"}
          hint="The monthly profile uses observed rainfall for the selected location through the input date."
        />
        <a className="text-link" href="#dataset">
          Open dataset explorer
        </a>
      </Panel>
    </div>
  );
}
export function PredictionPage() {
  return (
    <>
      <PageTitle
        title="Rainfall prediction"
        description="Use a verified observation to estimate the following day’s rainfall."
      />
      <PredictionForm />
      <div className="academic-note">
        <Info size={17} />
        <p>
          Historical inputs produce historical demonstrations. Current
          predictions require up-to-date, verified weather observations.
        </p>
      </div>
    </>
  );
}
