import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import type { ReactNode } from "react";
import type {
  ExplorerResult,
  ExplorerEvidence,
  PatternOutput,
} from "../../lib/explorer";
import { Panel } from "../UI";

export const fmt = (n: number, d = 1) =>
  n.toLocaleString("en-IN", {
    maximumFractionDigits: d,
    minimumFractionDigits: d,
  });
export const monthName = (s: string) =>
  new Intl.DateTimeFormat("en-GB", {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(s + "-01T00:00:00Z"));
export function label(s: string) {
  return s.replace(/^(numeric__|category__)/, "").replaceAll("_", " ");
}
export const palette = ["#3174cf", "#168d85", "#8663b5", "#d39845"];
const axis = { fontSize: 12, fill: "var(--muted)" };
const tooltip = {
  backgroundColor: "var(--card)",
  border: "1px solid var(--border)",
  borderRadius: 8,
  color: "var(--ink)",
};

export function Figure({
  title,
  note,
  children,
}: {
  title: string;
  note: string;
  children: ReactNode;
}) {
  return (
    <Panel title={title}>
      <div className="mx-figure">{children}</div>
      <p className="mx-caption">{note}</p>
    </Panel>
  );
}
export function Bars({
  rows,
  title,
  note,
  unit = "",
  median,
}: {
  rows: { name: string; value: number; color?: string }[];
  title: string;
  note: string;
  unit?: string;
  median?: number;
}) {
  return (
    <Figure title={title} note={note}>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart
          data={rows}
          margin={{ top: 14, left: 4, right: 12, bottom: 8 }}
        >
          <CartesianGrid stroke="var(--border)" vertical={false} />
          <XAxis dataKey="name" tick={axis} interval="preserveStartEnd" />
          <YAxis tick={axis} width={48} />
          <Tooltip
            contentStyle={tooltip}
            formatter={(v) => [
              fmt(Number(v), 2) + (unit ? " " + unit : ""),
              title,
            ]}
          />
          {median != null && (
            <ReferenceLine
              y={median}
              stroke={palette[1]}
              strokeDasharray="4 4"
            />
          )}
          <Bar
            dataKey="value"
            maxBarSize={45}
            radius={[4, 4, 0, 0]}
            isAnimationActive={false}
          >
            {rows.map((r) => (
              <Cell key={r.name} fill={r.color || palette[0]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  );
}
export function HistoricalBars({
  result,
  estimate,
}: {
  result: ExplorerResult;
  estimate?: number;
}) {
  const rows = result.reference.observations.map((r) => ({
    name: String(r.year),
    value: r.rainfall_mm,
    color: "#95b6d3",
  }));
  if (estimate != null)
    rows.push({
      name: result.target_month.slice(0, 4) + " est.",
      value: estimate,
      color: palette[0],
    });
  return (
    <Bars
      title="Rainfall in the same calendar month"
      note="Bars show complete historical monthly totals. The dashed line marks their median."
      unit="mm"
      rows={rows}
      median={result.reference.median_mm}
    />
  );
}
export function BackScatter({ e }: { e: ExplorerEvidence }) {
  const data = e.scatter || [];
  if (!data.length) return null;
  return (
    <Figure
      title="Actual versus predicted rainfall"
      note="Each point is a held-out city-month at this lead. Points above the diagonal are overestimates. Axes are in mm."
    >
      <ResponsiveContainer width="100%" height={240}>
        <ScatterChart margin={{ top: 12, right: 16, bottom: 16, left: 0 }}>
          <CartesianGrid stroke="var(--border)" />
          <XAxis
            type="number"
            dataKey="actual_mm"
            name="Actual"
            tick={axis}
            label={{
              value: "Observed monthly rainfall (mm)",
              position: "insideBottom",
              offset: -12,
              fill: axis.fill,
              fontSize: 12,
            }}
            domain={[
              0,
              Math.ceil(
                Math.max(
                  ...data.flatMap((r) => [r.actual_mm, r.predicted_mm]),
                  1,
                ),
              ),
            ]}
          />
          <YAxis
            type="number"
            dataKey="predicted_mm"
            name="Predicted"
            width={52}
            tick={axis}
            domain={[
              0,
              Math.ceil(
                Math.max(
                  ...data.flatMap((r) => [r.actual_mm, r.predicted_mm]),
                  1,
                ),
              ),
            ]}
          />
          <Tooltip contentStyle={tooltip} cursor={{ strokeDasharray: "3 3" }} />
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              {
                x: Math.max(
                  ...data.flatMap((r) => [r.actual_mm, r.predicted_mm]),
                ),
                y: Math.max(
                  ...data.flatMap((r) => [r.actual_mm, r.predicted_mm]),
                ),
              },
            ]}
            stroke="#7c98a9"
            strokeDasharray="4 4"
          />
          <ZAxis range={[22, 22]} />
          <Scatter
            data={data}
            fill={palette[0]}
            fillOpacity={0.65}
            isAnimationActive={false}
          />
        </ScatterChart>
      </ResponsiveContainer>
    </Figure>
  );
}
export function ClusterScatter({ data }: { data: PatternOutput }) {
  return (
    <Figure
      title="Historical days in two dimensions"
      note={`City-level PCA projects fitted weather features onto two axes. Together they retain ${fmt(100 * data.pca_variance_ratio.reduce((a, b) => a + b, 0))}% of the variation. Stars mark the fitted centroids.`}
    >
      <ResponsiveContainer width="100%" height={245}>
        <ScatterChart margin={{ left: 0, right: 10, top: 8, bottom: 8 }}>
          <CartesianGrid stroke="var(--border)" />
          <XAxis type="number" name="PC1" dataKey="pc1" tick={axis} />
          <YAxis
            type="number"
            name="PC2"
            dataKey="pc2"
            tick={axis}
            width={42}
          />
          <ZAxis range={[24, 24]} />
          <Tooltip contentStyle={tooltip} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {data.clusters.map((c, i) => (
            <Scatter
              key={c.cluster_id}
              name={c.label}
              fill={palette[i]}
              fillOpacity={0.65}
              data={data.pca.filter((p) => p.cluster_id === c.cluster_id)}
              isAnimationActive={false}
            />
          ))}
          <Scatter
            name="Centroids"
            shape="star"
            fill="#b07622"
            data={data.clusters.map((c) => ({
              pc1: c.centroid_pc1,
              pc2: c.centroid_pc2,
            }))}
            isAnimationActive={false}
          />
        </ScatterChart>
      </ResponsiveContainer>
    </Figure>
  );
}
export function Effects({
  title,
  rows,
  note,
  unit,
}: {
  title: string;
  rows: { name: string; value: number }[];
  note: string;
  unit: string;
}) {
  const sorted = [...rows]
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 7);
  const max = Math.max(...sorted.map((r) => Math.abs(r.value)), 0.000001);
  return (
    <Panel title={title}>
      <div className="mx-effects">
        {sorted.map((r) => (
          <div className="mx-effect" key={r.name}>
            <span>{label(r.name)}</span>
            <div>
              <i
                style={{
                  width: `${(100 * Math.abs(r.value)) / max}%`,
                  background: r.value < 0 ? palette[2] : palette[1],
                }}
              />
            </div>
            <strong>
              {fmt(r.value, 2)} {unit}
            </strong>
          </div>
        ))}
      </div>
      <p className="mx-caption">{note}</p>
    </Panel>
  );
}

export function ClusterHistogram({ data }: { data: PatternOutput }) {
  const rows = data.clusters[0].rainfall_distribution.map((b, i) =>
    Object.fromEntries([
      ["bin", b.bin],
      ...data.clusters.map((c) => [c.label, c.rainfall_distribution[i].days]),
    ]),
  );
  return (
    <Figure
      title="Daily rainfall by historical group"
      note="Day counts use the same rainfall bins for each fitted group. Empty bins represent zero observed days."
    >
      <ResponsiveContainer width="100%" height={240}>
        <BarChart
          data={rows}
          margin={{ left: 0, right: 10, top: 8, bottom: 8 }}
        >
          <CartesianGrid stroke="var(--border)" vertical={false} />
          <XAxis dataKey="bin" tick={axis} />
          <YAxis tick={axis} width={45} />
          <Tooltip contentStyle={tooltip} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {data.clusters.map((c, i) => (
            <Bar
              key={c.cluster_id}
              dataKey={c.label}
              fill={palette[i]}
              maxBarSize={34}
              radius={[3, 3, 0, 0]}
              isAnimationActive={false}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </Figure>
  );
}
