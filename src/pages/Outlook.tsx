import { useEffect, useState } from "react";
import {
  CalendarRange,
  CloudRain,
  Database,
  FlaskConical,
  MapPin,
  RefreshCw,
  Waves,
} from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  PageTitle,
  Panel,
  DatasetStatCard,
  Tabs,
  Empty,
} from "../components/UI";
import { api, archiveMode } from "../lib/api";
import type {
  Outlook,
  OutlookInfo,
  OutlookLocation,
  OutlookMonth,
  LeadScore,
} from "../lib/outlook";

const number = (v: number, digits = 1) =>
  v.toLocaleString("en-IN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
const percent = (v: number | null) =>
  v == null ? "—" : number(100 * v, 1) + "%";
const month = (v: string, short = false) =>
  new Intl.DateTimeFormat("en-GB", {
    month: "short",
    ...(short ? {} : { year: "numeric" as const }),
    timeZone: "UTC",
  }).format(new Date(v + "-01T00:00:00Z"));
const localDate = (v: string) =>
  new Intl.DateTimeFormat("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "Asia/Kolkata",
  }).format(new Date(v));
const strength = (r: OutlookMonth) =>
  r.source_type === "climatology"
    ? "Historical reference"
    : r.skill_demonstrated
      ? "Positive validation and test skill"
      : "Insufficient demonstrated skill";
function OutlookChart({ outlook }: { outlook: Outlook }) {
  const rows = outlook.months.map((r) => ({
    ...r,
    label: month(r.target_month, true),
    band: [r.reference_low_mm, r.reference_high_mm],
  }));
  return (
    <Panel
      title="Monthly rainfall totals"
      extra={<span className="soft-label">Millimetres</span>}
    >
      <div className="outlook-legend">
        <span>
          <i className="estimate-key" />
          Outlook estimate
        </span>
        <span>
          <i className="median-key" />
          Historical median
        </span>
        <span>
          <i className="range-key" />
          Historical 10th–90th percentiles
        </span>
      </div>
      <div className="outlook-chart">
        <ResponsiveContainer width="100%" height={286}>
          <ComposedChart
            data={rows}
            margin={{ top: 12, right: 12, bottom: 4, left: 0 }}
          >
            <CartesianGrid
              stroke="var(--border)"
              strokeDasharray="3 4"
              vertical={false}
            />
            <XAxis
              dataKey="label"
              fontSize={12}
              stroke="var(--muted)"
              tickLine={false}
              minTickGap={12}
            />
            <YAxis
              fontSize={12}
              width={46}
              stroke="var(--muted)"
              tickLine={false}
            />
            <Tooltip
              content={({ active, payload }) => {
                const r = payload?.[0]?.payload as OutlookMonth | undefined;
                return active && r ? (
                  <div className="outlook-tooltip">
                    <b>{month(r.target_month)}</b>
                    <div>
                      {number(r.rainfall_mm)} mm · {r.method}
                    </div>
                    <div>Median {number(r.median_mm)} mm</div>
                    <div>
                      Historical range {number(r.reference_low_mm)}–
                      {number(r.reference_high_mm)} mm
                    </div>
                    <small>{strength(r)}</small>
                  </div>
                ) : null;
              }}
            />
            <Area
              type="linear"
              dataKey="band"
              stroke="none"
              fill="#8bbbd9"
              fillOpacity={0.33}
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="median_mm"
              stroke="#148b80"
              strokeDasharray="5 4"
              strokeWidth={2.5}
              dot={false}
              isAnimationActive={false}
            />
            <Line
              type="linear"
              dataKey="rainfall_mm"
              stroke="#286cda"
              strokeWidth={2.4}
              dot={{ r: 3.2, fill: "var(--card)" }}
              isAnimationActive={false}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <p className="evidence-note">
        The band shows historical variation across complete years at this
        location. Overlapping lines indicate an estimate equal to the historical
        median.
      </p>
    </Panel>
  );
}
function Months({ outlook: o }: { outlook: Outlook }) {
  return (
    <Panel title="Month-by-month outlook">
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {[
                "Target month",
                "Lead",
                "Estimate (mm)",
                "Reference range (mm)",
                "Median (mm)",
                "Category",
                "Method and evidence",
              ].map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {o.months.map((r) => (
              <tr key={r.target_month}>
                <th>{month(r.target_month)}</th>
                <td>{r.horizon}</td>
                <td>
                  <b>{number(r.rainfall_mm)}</b>
                </td>
                <td>
                  {number(r.reference_low_mm)}–{number(r.reference_high_mm)}
                </td>
                <td>{number(r.median_mm)}</td>
                <td>{r.category}</td>
                <td>
                  {r.method}
                  <small className="cell-note">{strength(r)}</small>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="evidence-note">
        Categories compare each estimate with the lower and upper terciles of
        this city’s historical totals for the same calendar month. Tied
        thresholds limit interpretation in dry months.
      </p>
    </Panel>
  );
}
function Backtest({
  scores,
  info,
}: {
  scores: LeadScore[];
  info: OutlookInfo;
}) {
  return (
    <Panel title="Backtest by forecast lead">
      <p>
        Test targets span {info.test_period}. Each lead is evaluated on the same
        city-month outcomes. Bias is estimate minus observation. Skill is the
        percentage reduction in MAE relative to the seasonal mean.
      </p>
      <div className="table-wrap outlook-table">
        <table>
          <thead>
            <tr>
              {[
                "Lead",
                "Selected method",
                "MAE (mm)",
                "RMSE (mm)",
                "Bias (mm)",
                "Mean baseline MAE",
                "MAE skill",
                "Best validation ML · test MAE",
                "Cases",
              ].map((t) => (
                <th key={t}>{t}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {scores.map((r) => (
              <tr key={r.lead}>
                <th>{r.lead} mo</th>
                <td>{r.method}</td>
                <td>{number(r.mae, 2)}</td>
                <td>{number(r.rmse, 2)}</td>
                <td>{number(r.bias, 2)}</td>
                <td>{number(r.climatology_mae, 2)}</td>
                <td>{percent(r.skill)}</td>
                <td>
                  {r.candidate} · {number(r.candidate_mae, 2)} mm
                </td>
                <td>{r.cases}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="evidence-note">
        Historical reference bands contained {percent(info.range_test_coverage)}{" "}
        of held-out outcomes. Their percentile labels describe variation within the training archive.
      </p>
    </Panel>
  );
}
function Sources({ o }: { o: Outlook }) {
  const v = o.external;
  return (
    <Panel title="External seasonal comparison">
      <p>
        {v.source}. {v.details}
      </p>
      {v.issued_at && (
        <p className="evidence-note">
          Provider run initialized {localDate(v.issued_at)}.
        </p>
      )}
      {v.months.length > 0 ? (
        <div className="table-wrap outlook-table">
          <table>
            <thead>
              <tr>
                <th>Provider target month</th>
                <th>Ensemble-mean rainfall total (mm)</th>
              </tr>
            </thead>
            <tbody>
              {v.months.map((r) => (
                <tr key={r.target_month}>
                  <td>{month(r.target_month)}</td>
                  <td>{number(r.rainfall_mm)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : null}
      {o.months.some(
        (r) => !v.months.some((m) => m.target_month === r.target_month),
      ) && (
        <p className="evidence-note">
          Official seasonal forecast unavailable for this horizon. Uncovered
          months:{" "}
          {o.months
            .filter(
              (r) => !v.months.some((m) => m.target_month === r.target_month),
            )
            .map((r) => month(r.target_month))
            .join(", ")}
          .
        </p>
      )}
      <p className="evidence-note">
        Attribution: ECMWF and Open-Meteo, CC BY 4.0. Monthly sums are derived
        from the provider’s daily values.
      </p>
      <p className="outlook-links">
        <a
          href="https://www.ecmwf.int/en/forecasts/documentation-and-support/seasonal"
          target="_blank"
          rel="noreferrer"
        >
          ECMWF seasonal products
        </a>
        <a
          href="https://open-meteo.com/en/docs/seasonal-forecast-api"
          target="_blank"
          rel="noreferrer"
        >
          Open-Meteo seasonal API
        </a>
        <a
          href="https://open-meteo.com/en/terms"
          target="_blank"
          rel="noreferrer"
        >
          Data attribution and terms
        </a>
      </p>
    </Panel>
  );
}
function Methods({ info, o }: { info: OutlookInfo; o: Outlook }) {
  return (
    <>
      <Panel title="From daily records to monthly estimates">
        <div className="definition-grid">
          <article>
            <h3>Complete calendar months</h3>
            <p>
              Rainfall in millimetres is summed across every day at one city
              coordinate. Incomplete months are excluded. The training set
              contains {number(info.monthly_totals, 0)} complete city-months and{" "}
              {number(info.training_examples, 0)} origin–target examples.
            </p>
          </article>
          <article>
            <h3>Direct monthly horizons</h3>
            <p>
              Each example identifies the city, issue month, target month and
              lead. Features include season, coordinates, the previous month,
              3-, 6- and 12-month rainfall sums and available monthly
              climatology. Each lead uses observations available before the
              issue month.
            </p>
          </article>
          <article>
            <h3>Model selection</h3>
            <p>
              {info.candidates.join(", ")} were evaluated against seasonal mean,
              median and persistence. {info.selection_rule}
            </p>
          </article>
          <article>
            <h3>Chronological evaluation</h3>
            <p>
              Validation target blocks: {info.selection_period}. The method was
              selected before the {info.test_period} test. The final fit uses{" "}
              {info.training_period}. Years and nearby cities share seasonal
              conditions, limiting independent evidence.
            </p>
          </article>
          <article>
            <h3>How to read the range</h3>
            <p>
              {info.range_method} Monthly bounds do not give a calibrated annual
              interval.
            </p>
          </article>
          <article>
            <h3>Why long leads are difficult</h3>
            <p>
              Short-lived weather signals lose relevance months ahead. Seven
              annual cycles give limited evidence about variation in the timing
              and intensity of the monsoon. This model evaluates broad
              seasonality separately from the next-day pipelines.
            </p>
          </article>
        </div>
        <p className="outlook-links">
          <a
            href={archiveMode
              ? "/downloads/aquasense-ai-part-4.zip"
              : "https://aquasense-maharashtra-ml.builthake128.chatgpt.site/downloads/aquasense-ai-part-4.zip"}
            download
          >
            Download project, fitted model and backtest evidence
          </a>
        </p>
      </Panel>
      <Sources o={o} />
    </>
  );
}
export function OutlookPage({initialCity = ""}: {initialCity?: string} = {}) {
  const [locations, setLocations] = useState<OutlookLocation[]>([]),
    [info, setInfo] = useState<OutlookInfo | null>(null),
    [scores, setScores] = useState<LeadScore[]>([]),
    [city, setCity] = useState(initialCity),
    [o, setOutlook] = useState<Outlook | null>(null),
    [error, setError] = useState(""),
    [tab, setTab] = useState("Outlook"),
    [reload, retry] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    setError("");
    Promise.all([
      api.outlookLocations(c.signal),
      api.outlookInfo(c.signal),
      api.outlookScores(c.signal),
    ])
      .then(([ls, model, back]) => {
        if (!c.signal.aborted) {
          setLocations(ls);
          setInfo(model);
          setScores(back.leads);
          setCity((prev) =>
            ls.some((l) => l.city === prev)
              ? prev
              : (ls.find((l) => l.city === "Pune")?.city ?? ls[0]?.city ?? ""),
          );
        }
      })
      .catch((e) => {
        if (!c.signal.aborted) setError(e.message);
      });
    return () => c.abort();
  }, [reload]);
  useEffect(() => {
    if (!city) return;
    const c = new AbortController();
    setOutlook(null);
    setError("");
    api
      .outlook(city, c.signal)
      .then((v) => {
        if (!c.signal.aborted) {
          if (v.location !== city || v.months.length !== 12)
            throw Error(
              "The outlook response does not match the selected location or horizons.",
            );
          setOutlook(v);
        }
      })
      .catch((e) => {
        if (!c.signal.aborted) setError(e.message);
      });
    return () => c.abort();
  }, [city, reload]);
  return (
    <>
      <PageTitle
        title="12-Month Rainfall Outlook"
        description="Experimental monthly rainfall totals at Maharashtra city-coordinate locations."
        action={
          <span className="region">
            <FlaskConical size={15} /> Research outlook
          </span>
        }
      />
      <section className="panel outlook-controls">
        <label htmlFor="outlook-city">
          <span>
            <MapPin size={16} /> Sampling location
          </span>
          <select
            id="outlook-city"
            value={city}
            disabled={!locations.length}
            onChange={(e) => setCity(e.target.value)}
          >
            {!locations.length && <option>Loading locations…</option>}
            {locations.map((l) => (
              <option key={l.city}>{l.city}</option>
            ))}
          </select>
        </label>
        <div>
          <small>Forecast period</small>
          <strong>
            {o
              ? month(o.months[0].target_month) +
                " – " +
                month(o.months[11].target_month)
              : "—"}
          </strong>
        </div>
        <div>
          <small>Forecast origin</small>
          <strong>{o ? month(o.forecast_origin) : "—"}</strong>
        </div>
      </section>
      {error ? (
        <div role="alert" className="error">
          {error}{" "}
          <button className="text-link" onClick={() => retry((x) => x + 1)}>
            <RefreshCw size={13} /> Retry
          </button>
        </div>
      ) : !o || !info ? (
        <Empty title="Loading outlook" icon={CalendarRange}>
          Checking the fitted outlook and available monthly evidence for this
          location.
        </Empty>
      ) : (
        <>
          <p className="outlook-byline">
            {o.reference_only
              ? "Reference prepared"
              : archiveMode
                ? "Published issue"
                : "Generated"}{" "}
            {localDate(o.created_at)} · {o.model_version} · {o.origin_history}
          </p>
          <Tabs
            items={["Outlook", "Backtesting", "Method and sources"]}
            active={tab}
            onChange={setTab}
          />
          <div className="stack">
            {tab === "Backtesting" ? (
              <Backtest info={info} scores={scores} />
            ) : tab === "Method and sources" ? (
              <Methods info={info} o={o} />
            ) : (
              <>
                <div className="outlook-stats">
                  <DatasetStatCard
                    icon={CloudRain}
                    color="blue"
                    value={number(o.annual.estimated_mm, 0) + " mm"}
                    label="Estimated 12-month total"
                    note="Sum of the monthly estimates"
                  />
                  <DatasetStatCard
                    icon={Database}
                    color="violet"
                    value={
                      o.annual.historical_median_mm == null
                        ? "—"
                        : number(o.annual.historical_median_mm, 0) + " mm"
                    }
                    label="Historical 12-month median"
                    note={
                      o.annual.historical_periods +
                      " matching complete annual windows"
                    }
                  />
                  <DatasetStatCard
                    icon={Waves}
                    color="teal"
                    value={number(o.annual.monsoon_mm, 0) + " mm"}
                    label="Monsoon-month estimate"
                    note={
                      "June–September · peak in " + month(o.annual.peak_month)
                    }
                  />
                </div>
                <p className="outlook-evidence">
                  <FlaskConical size={17} />
                  <span>
                    {o.months.some((r) => r.source_type === "model")
                      ? "Forecast methods vary by lead. See the month-by-month evidence below."
                      : "The outlook uses historical baselines. The validation blocks did not establish reliable ML gains at these leads."}
                  </span>
                </p>
                <OutlookChart outlook={o} />
                <Months outlook={o} />
              </>
            )}
          </div>
          {o.warnings.map((w) => (
            <p key={w} className="evidence-note">
              {w}
            </p>
          ))}
          <div className="academic-note">
            <FlaskConical size={16} />
            <p>
              This outlook is for academic use. Use official meteorological
              guidance for operational decisions.
            </p>
          </div>
        </>
      )}
    </>
  );
}
