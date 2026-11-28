import type { Outlook } from "./outlook";

export function issueMonth(now: Date) {
  const parts = new Intl.DateTimeFormat("en-GB", {
    timeZone: "Asia/Kolkata",
    year: "numeric",
    month: "2-digit",
  }).formatToParts(now);
  return (
    parts.find((p) => p.type === "year")!.value +
    "-" +
    parts.find((p) => p.type === "month")!.value
  );
}
function offset(month: string, lead: number) {
  const [y, m] = month.split("-").map(Number);
  return new Date(Date.UTC(y, m - 1 + lead, 1)).toISOString().slice(0, 7);
}
export type AnnualReferences = Record<
  string,
  { historical_periods: number; historical_median_mm: number | null }
>;
export function currentReference(
  saved: Outlook,
  annuals: AnnualReferences,
  now: Date,
): Outlook {
  const origin = issueMonth(now);
  const months = Array.from({ length: 12 }, (_, i) => {
    const target = offset(origin, i + 1),
      r = saved.months.find(
        (v) => v.target_month.slice(5) === target.slice(5),
      )!;
    const v = r.median_mm;
    return {
      baseline_mm: r.baseline_mm,
      median_mm: v,
      reference_low_mm: r.reference_low_mm,
      reference_high_mm: r.reference_high_mm,
      reference_years: r.reference_years,
      tercile_low_mm: r.tercile_low_mm,
      tercile_high_mm: r.tercile_high_mm,
      horizon: i + 1,
      target_month: target,
      rainfall_mm: v,
      method: "Seasonal median",
      source_type: "climatology" as const,
      skill_demonstrated: false,
      skill_vs_mean: null,
      category:
        r.tercile_low_mm === r.tercile_high_mm && v === r.tercile_low_mm
          ? "Tied thresholds"
          : v < r.tercile_low_mm
            ? "Below normal"
            : v > r.tercile_high_mm
              ? "Above normal"
              : "Near normal",
    };
  });
  const peak = months.reduce((a, b) =>
    a.rainfall_mm >= b.rainfall_mm ? a : b,
  );
  return {
    ...saved,
    reference_only: true,
    created_at: now.toISOString(),
    forecast_origin: origin,
    observation_cutoff: null,
    months,
    origin_history:
      "Current calendar reference from the published historical record.",
    annual: {
      ...annuals[String(Number(months[0].target_month.slice(5)))],
      estimated_mm: months.reduce((s, r) => s + r.rainfall_mm, 0),
      monsoon_mm: months
        .filter((r) => [6, 7, 8, 9].includes(Number(r.target_month.slice(5))))
        .reduce((s, r) => s + r.rainfall_mm, 0),
      peak_month: peak.target_month,
    },
    external: {
      ...saved.external,
      issued_at: null,
      months: [],
      status: "unavailable",
      details:
        "A same-issue provider forecast is unavailable in this static edition.",
    },
    warnings: [
      "The saved model issue is " +
        saved.forecast_origin +
        ". The current period displays historical seasonal medians only. The FastAPI application can check fresh inputs and provider coverage.",
    ],
  };
}
