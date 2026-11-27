import {
  ResponsiveContainer,
  AreaChart,
  Area,
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ScatterChart,
  Scatter,
  Legend,
} from "recharts";
import { ChartNoAxesCombined } from "lucide-react";
import { Empty } from "./UI";
import type { ChartData } from "../lib/types";
export function RainfallChart({
  data,
  kind = "bar",
  empty = "Results unavailable",
  hint = "Connect the evaluation report to view this chart.",
}: {
  data?: ChartData;
  kind?: "bar" | "area" | "scatter";
  empty?: string;
  hint?: string;
}) {
  if (!data?.points?.length)
    return (
      <Empty title={empty} icon={ChartNoAxesCombined}>
        {hint}
      </Empty>
    );
  const xy = kind === "scatter";
  const points = data.points.filter(
    (p) => Number.isFinite(p.value) && (!xy || Number.isFinite(p.x)),
  );
  if (!points.length)
    return <Empty title="No valid observations">{hint}</Empty>;
  const common = (
    <>
      <CartesianGrid strokeDasharray="3 4" stroke="var(--border)" />
      <XAxis
        dataKey={xy ? "x" : "name"}
        type={xy ? "number" : "category"}
        fontSize={11}
        minTickGap={24}
        stroke="var(--muted)"
        tickLine={false}
      />
      <YAxis
        dataKey={xy ? "value" : undefined}
        type="number"
        fontSize={11}
        width={48}
        stroke="var(--muted)"
        tickLine={false}
      />
      <Tooltip
        contentStyle={{
          background: "var(--card)",
          border: "1px solid var(--border)",
          borderRadius: 8,
          color: "var(--ink)",
        }}
      />
    </>
  );
  const groups = Array.from(
    new Set(points.map((p) => p.group ?? data.valueLabel ?? "Observations")),
  );
  return (
    <figure className="chart">
      <ResponsiveContainer width="100%" height={270}>
        {kind === "scatter" ? (
          <ScatterChart>
            {common}
            {groups.map((g, i) => (
              <Scatter
                key={g}
                name={g}
                data={points.filter(
                  (p) => (p.group ?? data.valueLabel ?? "Observations") === g,
                )}
                fill={["#2563eb", "#0c9b8c", "#9070d7"][i % 3]}
              />
            ))}
            {groups.length > 1 && <Legend />}
          </ScatterChart>
        ) : kind === "area" ? (
          <AreaChart data={points}>
            {common}
            <Area
              dataKey="value"
              name={data.valueLabel ?? "Value"}
              fill="#4987ed"
              fillOpacity={0.15}
              stroke="#2e72df"
              strokeWidth={2}
              isAnimationActive={false}
            />
            {points.some((p) => p.series != null) && (
              <Area
                dataKey="series"
                name={data.seriesLabel || "Predicted"}
                stroke="#159a88"
                fillOpacity={0}
                strokeWidth={2}
                isAnimationActive={false}
              />
            )}
          </AreaChart>
        ) : (
          <BarChart data={points}>
            {common}
            <Bar
              dataKey="value"
              name={data.valueLabel ?? "Value"}
              fill="#4782e0"
              radius={[4, 4, 0, 0]}
              isAnimationActive={false}
            />
            {points.some((p) => p.series != null) && (
              <Bar
                dataKey="series"
                name={data.seriesLabel || "Comparison"}
                fill="#20a394"
                radius={[4, 4, 0, 0]}
              />
            )}
          </BarChart>
        )}
      </ResponsiveContainer>
      <figcaption>
        {[data.xLabel, data.yLabel || data.unit].filter(Boolean).join(" · ")}
      </figcaption>
    </figure>
  );
}
export function ClusterVisualization({ data }: { data?: ChartData }) {
  return (
    <RainfallChart
      data={data}
      kind="scatter"
      hint="PCA coordinates and cluster labels are read from the fitted pipeline’s evaluation output."
    />
  );
}
