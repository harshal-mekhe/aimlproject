import { useState, type FormEvent } from "react";
import {
  Upload,
  Download,
  Database,
  Layers3,
  MapPin,
  CalendarDays,
  FileSpreadsheet,
  BookOpen,
  FileJson,
} from "lucide-react";
import { useWorkspace } from "../lib/workspace";
import {
  parseDataset,
  validateSchema,
  download,
  formatDate,
} from "../lib/dataset";
import {
  DatasetStatCard,
  Modal,
  PageTitle,
  Panel,
  Tabs,
  Notice,
} from "../components/UI";
import { DatasetTable } from "../components/DatasetTable";
import { DatasetVisuals } from "../components/DatasetVisuals";
const groups = [
  [
    "Location and date",
    "Identify each observation and keep records ordered within each city.",
  ],
  ["Rainfall", "Describe rainfall on the observation day in millimetres."],
  [
    "Temperature",
    "Capture thermal conditions associated with changes in rainfall.",
  ],
  ["Humidity", "Represent the moisture content of the air."],
  ["Atmospheric pressure", "Help describe synoptic weather conditions."],
  ["Wind", "Describe the movement of air near each location."],
  [
    "Seasonal features",
    "Represent recurring patterns such as the monsoon cycle.",
  ],
  [
    "Historical rainfall lags",
    "Use prior days’ rainfall to describe recent conditions.",
  ],
  [
    "Rolling rainfall statistics",
    "Summarize rainfall over preceding windows of observations.",
  ],
  [
    "Next-day prediction targets",
    "Provide training labels for rainfall amount and the 1 mm event. Exclude targets from input features.",
  ],
];
const prep = [
  [
    "Missing values",
    "Count empty fields at import. Apply the saved pipeline’s imputation rules fitted on training data only.",
  ],
  [
    "Duplicate removal",
    "Remove identical rows. Reject conflicting city-date observations when those roles are defined.",
  ],
  [
    "Date validation",
    "Validate mapped dates as real ISO calendar dates and preserve the order of observations.",
  ],
  [
    "Rainfall validation",
    "Reject negative observed rainfall. Zero is a valid dry-day measurement.",
  ],
  [
    "Feature engineering",
    "Derive calendar and weather features according to the training schema. Align each target to the following calendar day.",
  ],
  [
    "Rolling features",
    "Calculate rainfall lags and rolling statistics separately for each city using only information available on the observation date.",
  ],
  [
    "Chronological splitting",
    "Train on earlier dates and evaluate on held-out 2025 records. Keep observations with future targets outside the training boundary.",
  ],
  [
    "Leakage prevention",
    "Exclude future rainfall and target fields from model inputs. Fit scaling, imputation and transformations on the training split.",
  ],
];
function ImportDialog({ close }: { close: () => void }) {
  const { setData, schema } = useWorkspace();
  const [csv, setCsv] = useState<File | null>(null),
    [json, setJson] = useState<File | null>(null),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false);
  async function submit(e: FormEvent) {
    e.preventDefault();
    if (!csv) return;
    setBusy(true);
    setError("");
    try {
      let fields = schema;
      if (json) {
        const supplied = JSON.parse(await json.text());
        if (
          Array.isArray(supplied.feature_numeric) &&
          Array.isArray(supplied.feature_categorical) &&
          !supplied.columns
        ) {
          const known = new Set(schema?.columns.map((c) => c.name) ?? []);
          if (
            !schema ||
            ![
              ...supplied.feature_numeric,
              ...supplied.feature_categorical,
            ].every((f) => known.has(f))
          )
            throw Error(
              "The supervised training schema requires the matching master column definitions.",
            );
        } else fields = validateSchema(supplied);
      }
      const d = parseDataset(await csv.text(), fields, csv.name, "local");
      setData(d);
      close();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <Modal title="Import historical dataset" onClose={close}>
      <p>
        Files stay in this browser session. Add the schema to enable location
        selection, field validation and charts.
      </p>
      <form className="form-stack" onSubmit={submit}>
        <label>
          <span>
            <FileSpreadsheet size={16} /> Consolidated master CSV
          </span>
          <input
            type="file"
            accept=".csv,text/csv"
            required
            onChange={(e) => setCsv(e.target.files?.[0] ?? null)}
          />
        </label>
        <label>
          <span>
            <FileJson size={16} /> Feature schema <small>(optional)</small>
          </span>
          <input
            type="file"
            accept=".json,application/json"
            onChange={(e) => setJson(e.target.files?.[0] ?? null)}
          />
        </label>
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <button className="btn primary" disabled={!csv || busy}>
          <Upload size={16} />
          {busy ? "Validating CSV…" : "Import dataset"}
        </button>
      </form>
    </Modal>
  );
}
export function DatasetPage() {
  const { data, loading, error, retry } = useWorkspace();
  const [tab, setTab] = useState("Overview"),
    [importing, setImporting] = useState(false);
  const s = data?.summary;
  return (
    <>
      <PageTitle
        title="Dataset explorer"
        description="Inspect the consolidated historical weather dataset."
        action={
          <button
            className="btn primary"
            disabled={loading}
            onClick={() => setImporting(true)}
          >
            <Upload size={16} /> Import dataset
          </button>
        }
      />
      {loading && <Notice>Loading dataset and feature definitions…</Notice>}
      {error && (
        <Notice>
          {error}{" "}
          <button className="text-link" onClick={retry}>
            Retry connection
          </button>
        </Notice>
      )}
      <div className="section-heading">
        <h2>Dataset overview</h2>
        <span className="reference">
          <i className={"dot " + (data ? "green" : "amber")} />
          {data ? "Dataset connected" : "Awaiting dataset"}
        </span>
      </div>
      <div className="stats">
        <DatasetStatCard
          icon={Database}
          color="blue"
          value={s?.records.toLocaleString("en-US") ?? "—"}
          label="Total records"
        />
        <DatasetStatCard
          icon={Layers3}
          color="violet"
          value={String(s?.columns ?? "—")}
          label="Columns"
        />
        <DatasetStatCard
          icon={MapPin}
          color="teal"
          value={s ? String(s.locations ?? "—") : "—"}
          label="Locations"
        />
        <DatasetStatCard
          icon={CalendarDays}
          color="amber"
          value={
            s
              ? s.from && s.to
                ? s.from.slice(0, 4) + "–" + s.to.slice(0, 4)
                : "—"
              : "—"
          }
          label="Study period"
        />
      </div>
      <Tabs
        items={[
          "Overview",
          "Data preview",
          "Visualizations",
          "Feature guide",
          "Preprocessing",
        ]}
        active={tab}
        onChange={setTab}
      />
      {tab === "Overview" && (
        <Panel
          title="Consolidated master dataset"
          extra={<FileSpreadsheet size={20} />}
        >
          <div className="file-line">
            <FileSpreadsheet size={22} />
            <strong>{data?.filename ?? "aquasense_master_daily.csv"}</strong>
          </div>
          <dl className="detail-list">
            {[
              [
                "Connection",
                data
                  ? "Connected · " +
                    (data.origin === "local"
                      ? "browser import"
                      : data.origin === "archive"
                        ? "verified archive"
                        : "FastAPI")
                  : "Dataset not connected",
              ],
              ["Data source", s?.source ?? "Awaiting dataset"],
              [
                "Historical period",
                s
                  ? s.from && s.to
                    ? formatDate(s.from) + " – " + formatDate(s.to)
                    : "Date role unavailable"
                  : "Awaiting dataset",
              ],
              ["Missing values", s ? String(s.missing) : "Awaiting dataset"],
              [
                "Duplicate rows removed",
                data ? String(data.duplicates) : "Awaiting dataset",
              ],
              ...(s?.supervised_records != null
                ? [
                    [
                      "Supervised records",
                      s.supervised_records.toLocaleString("en-US"),
                    ],
                  ]
                : []),
              ...(s?.rainfall_mean_mm != null
                ? [
                    [
                      "Mean daily rainfall",
                      s.rainfall_mean_mm.toFixed(2) + " mm",
                    ],
                    [
                      "Maximum observed rainfall",
                      s.rainfall_max_mm?.toFixed(1) + " mm",
                    ],
                    [
                      "City-days with rain ≥ 1 mm",
                      s.rain_days?.toLocaleString("en-US"),
                    ],
                  ]
                : []),
              ["Prediction horizon", "Next day"],
            ].map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <p>
            Open-Meteo provides gridded weather estimates near selected city
            coordinates. District-wide measurements are outside this dataset’s
            scope.
          </p>
          <button
            className="btn secondary"
            disabled={!data}
            onClick={() => data && download(data.csv, data.filename)}
          >
            <Download size={16} /> Download master CSV
          </button>
          {data && !data.schema && (
            <Notice>
              Feature schema unavailable. Import the CSV with
              feature_schema.json to identify dates, locations and weather
              variables.
            </Notice>
          )}
        </Panel>
      )}
      {tab === "Data preview" && (
        <Panel title="Observation records">
          <DatasetTable
            key={data?.filename + String(data?.rows.length)}
            data={data}
          />
        </Panel>
      )}
      {tab === "Visualizations" && (
        <Panel title="Dataset visualizations">
          <DatasetVisuals data={data} />
        </Panel>
      )}
      {tab === "Feature guide" && (
        <Panel title="Feature information" extra={<BookOpen size={19} />}>
          <p>
            {data?.schema
              ? "Column definitions from the connected feature schema."
              : "These groups describe the project’s inputs and targets. Exact column definitions appear when feature_schema.json is connected."}
          </p>
          <div className="definition-grid">
            {data?.schema
              ? data.schema.columns.map((c) => (
                  <article key={c.name}>
                    <h3>{c.label}</h3>
                    <code>{c.name}</code>
                    <p>{c.description}</p>
                    <small>
                      {c.group} · {c.type}
                      {c.unit ? " · " + c.unit : ""}
                    </small>
                  </article>
                ))
              : groups.map(([k, v]) => (
                  <article key={k}>
                    <h3>{k}</h3>
                    <p>{v}</p>
                  </article>
                ))}
          </div>
        </Panel>
      )}
      {tab === "Preprocessing" && (
        <Panel title="Preparing data for training">
          <div className="definition-grid">
            {prep.map(([k, v]) => (
              <article key={k}>
                <h3>{k}</h3>
                <p>{v}</p>
              </article>
            ))}
          </div>
        </Panel>
      )}
      {importing && <ImportDialog close={() => setImporting(false)} />}
    </>
  );
}
