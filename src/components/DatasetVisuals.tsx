import { useMemo, useState } from "react";
import type { Dataset, ChartData } from "../lib/types";
import { field } from "../lib/dataset";
import { Empty } from "./UI";
import { RainfallChart } from "./Charts";
const options = [
  "Daily rainfall over time",
  "Monthly rainfall totals",
  "Rainfall distribution",
  "Temperature trends",
  "Rainfall by city",
  "Seasonal rainfall patterns",
  "Numeric correlation heatmap",
];
function aggregate(
  d: Dataset,
  kind: string,
  city: string,
): ChartData | undefined {
  const rain = field(d, "rainfall"),
    date = field(d, "date"),
    location = field(d, "city"),
    temp = field(d, "temperature"),
    season = field(d, "season");
  const measure = kind === options[3] ? temp : rain;
  const byCity = kind === options[4],
    hist = kind === options[2],
    seasonal = kind === options[5];
  if (
    !measure ||
    !location ||
    (!hist && !byCity && !seasonal && !date) ||
    (seasonal && !season)
  )
    return;
  const groups = new Map<string, { sum: number; n: number }>();
  for (const row of d.rows) {
    if (!byCity && row[location] !== city) continue;
    if (!row[measure]) continue;
    const v = Number(row[measure]);
    if (!Number.isFinite(v)) continue;
    const name = byCity
      ? row[location]
      : hist
        ? v < 1
          ? "0–<1"
          : v < 5
            ? "1–<5"
            : v < 10
              ? "5–<10"
              : v < 25
                ? "10–<25"
                : v < 50
                  ? "25–<50"
                  : "50+"
        : seasonal
          ? row[season!]
          : kind === options[1]
            ? row[date!]?.slice(0, 7)
            : row[date!];
    if (!name) continue;
    const bucket = groups.get(name) ?? { sum: 0, n: 0 };
    bucket.sum += v;
    bucket.n++;
    groups.set(name, bucket);
  }
  const entries = [...groups].sort((a, b) =>
    hist ? parseFloat(a[0]) - parseFloat(b[0]) : a[0].localeCompare(b[0]),
  );
  const label = hist
    ? "Observation count"
    : byCity || seasonal
      ? "Mean daily rainfall (mm)"
      : kind === options[3]
        ? "Temperature (" +
          (d.schema?.columns.find((c) => c.name === temp)?.unit ??
            "source units") +
          ")"
        : "Rainfall (mm)";
  return {
    points: entries.map(([name, g]) => ({
      name,
      value: hist
        ? g.n
        : byCity || seasonal
          ? Number((g.sum / g.n).toFixed(3))
          : Number(g.sum.toFixed(3)),
    })),
    valueLabel: label,
    xLabel: hist
      ? "Rainfall bin (mm)"
      : byCity
        ? "Location"
        : seasonal
          ? "Season"
          : kind === options[1]
            ? "Month"
            : "Observation date",
    yLabel: label,
  };
}
function Correlation({ data }: { data: Dataset }) {
  const matrix = useMemo(() => {
    const cols = data.schema?.columns.filter((c) => c.type === "number") ?? [];
    const values = cols.map((c) =>
      data.rows.map((r) => (r[c.name] === "" ? NaN : Number(r[c.name]))),
    );
    const corr = (a: number[], b: number[]) => {
      let n = 0,
        x = 0,
        y = 0,
        xx = 0,
        yy = 0,
        xy = 0;
      for (let i = 0; i < a.length; i++) {
        if (!Number.isFinite(a[i]) || !Number.isFinite(b[i])) continue;
        const u = a[i],
          v = b[i];
        n++;
        x += u;
        y += v;
        xx += u * u;
        yy += v * v;
        xy += u * v;
      }
      const denom = Math.sqrt((n * xx - x * x) * (n * yy - y * y));
      return n >= 2 && denom > 0
        ? Math.max(-1, Math.min(1, (n * xy - x * y) / denom))
        : null;
    };
    return {
      cols,
      values: values.map((a, i) =>
        values.map((b, j) => (j < i ? null : corr(a, b))),
      ),
    };
  }, [data]);
  if (!matrix.cols.length)
    return (
      <Empty title="Numeric fields unavailable">
        Load a schema with numeric column definitions.
      </Empty>
    );
  return (
    <>
      <p>
        Pearson correlation across all locations, using observations with both
        values present. A dash indicates insufficient variation or observations.
      </p>
      <div className="table-wrap">
        <table className="heatmap">
          <thead>
            <tr>
              <th>Field</th>
              {matrix.cols.map((c) => (
                <th key={c.name}>{c.label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.cols.map((c, i) => (
              <tr key={c.name}>
                <th>{c.label}</th>
                {matrix.cols.map((b, j) => {
                  const v = matrix.values[Math.min(i, j)][Math.max(i, j)];
                  return (
                    <td
                      key={b.name}
                      style={{
                        background:
                          v == null
                            ? "transparent"
                            : v >= 0
                              ? "rgba(30,149,126," +
                                (0.1 + Math.abs(v) * 0.32) +
                                ")"
                              : "rgba(95,92,201," +
                                (0.1 + Math.abs(v) * 0.32) +
                                ")",
                      }}
                    >
                      {v?.toFixed(2) ?? "—"}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
export function DatasetVisuals({ data }: { data: Dataset | null }) {
  const [kind, setKind] = useState(options[0]),
    [selected, setCity] = useState("");
  const city = data?.cities.includes(selected)
    ? selected
    : (data?.cities[0] ?? "");
  const result = useMemo(
    () =>
      data && kind !== options[6] ? aggregate(data, kind, city) : undefined,
    [data, kind, city],
  );
  return (
    <>
      <div className="toolbar">
        <label>
          Visualization
          <select value={kind} onChange={(e) => setKind(e.target.value)}>
            {options.map((o) => (
              <option key={o}>{o}</option>
            ))}
          </select>
        </label>
        {data && kind !== options[4] && kind !== options[6] && (
          <label>
            Location
            <select value={city} onChange={(e) => setCity(e.target.value)}>
              {data.cities.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </label>
        )}
      </div>
      {!data ? (
        <Empty>
          Connect the consolidated CSV and feature schema to explore{" "}
          {kind.toLowerCase()}.
        </Empty>
      ) : kind === options[6] ? (
        <Correlation data={data} />
      ) : (
        <RainfallChart
          data={result}
          kind={[options[0], options[3]].includes(kind) ? "area" : "bar"}
          empty="Required features unavailable"
          hint="This chart needs valid observations and the corresponding roles in feature_schema.json."
        />
      )}
    </>
  );
}
