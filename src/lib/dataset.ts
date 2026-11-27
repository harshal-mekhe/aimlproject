import Papa from "papaparse";
import type {
  FeatureSchema,
  Dataset,
  Role,
  DatasetSummary,
  Row,
} from "./types";
export const field = (data: Dataset, role: Role) =>
  data.schema?.columns.find((c) => c.role === role)?.name;
export function validateSchema(raw: unknown): FeatureSchema {
  const s = raw as FeatureSchema;
  if (
    !s ||
    !Array.isArray(s.columns) ||
    !s.columns.length ||
    s.columns.some(
      (c) =>
        !c ||
        typeof c.name !== "string" ||
        !c.name ||
        typeof c.label !== "string" ||
        typeof c.group !== "string" ||
        typeof c.description !== "string" ||
        !["number", "date", "string"].includes(c.type),
    ) ||
    new Set(s.columns.map((c) => c.name)).size !== s.columns.length
  )
    throw Error(
      "The schema needs unique column definitions with name, label, type, group and description.",
    );
  if (
    ["city", "date", "rainfall", "temperature"].some(
      (r) => s.columns.filter((c) => c.role === r).length > 1,
    )
  )
    throw Error(
      "Use one primary column for each city, date, rainfall and temperature role.",
    );
  return s;
}
export function validDate(s: string) {
  return (
    /^\d{4}-\d{2}-\d{2}$/.test(s) &&
    Number.isFinite(Date.parse(s)) &&
    new Date(s).toISOString().slice(0, 10) === s
  );
}
export function nextDay(s: string) {
  return new Date(Date.parse(s) + 86400000).toISOString().slice(0, 10);
}
export function parseDataset(
  csv: string,
  schema: FeatureSchema | null,
  filename: string,
  origin: Dataset["origin"],
): Dataset {
  const raw = Papa.parse<string[]>(csv.replace(/^\uFEFF/, ""), {
    skipEmptyLines: "greedy",
  });
  if (raw.errors.length) throw Error(raw.errors[0].message);
  const [headers, ...body] = raw.data;
  if (!headers?.length || !body.length)
    throw Error("The CSV needs a header row and at least one observation.");
  if (
    headers.some((h) => !h.trim()) ||
    new Set(headers).size !== headers.length
  )
    throw Error("Every CSV column must have a unique, non-empty name.");
  if (schema && schema.columns.some((c) => !headers.includes(c.name)))
    throw Error("The schema references columns missing from this CSV.");
  if (schema && headers.some((h) => !schema.columns.some((c) => c.name === h)))
    throw Error("The schema must describe every CSV column.");
  const seen = new Set<string>(),
    keys = new Set<string>(),
    cities = new Set<string>(),
    rows: Row[] = [];
  const role = (r: Role) => schema?.columns.find((c) => c.role === r)?.name;
  const [city, date, rain] = [role("city"), role("date"), role("rainfall")];
  let missing = 0,
    duplicates = 0,
    from: string | null = null,
    to: string | null = null;
  body.forEach((line, i) => {
    if (line.length !== headers.length)
      throw Error(
        "Column count differs from the header on row " + (i + 2) + ".",
      );
    const key = JSON.stringify(line);
    if (seen.has(key)) {
      duplicates++;
      return;
    }
    seen.add(key);
    const row = Object.fromEntries(headers.map((h, j) => [h, line[j].trim()]));
    if (
      schema?.columns.some(
        (c) =>
          row[c.name] &&
          ((c.type === "number" && !Number.isFinite(Number(row[c.name]))) ||
            (c.type === "date" && !validDate(row[c.name]))),
      )
    )
      throw Error("Invalid number or ISO date on CSV row " + (i + 2) + ".");
    if (rain && row[rain] && Number(row[rain]) < 0)
      throw Error("Rainfall must be nonnegative on row " + (i + 2) + ".");
    if (city && row[city]) cities.add(row[city]);
    if (date && row[date]) {
      const d = row[date];
      if (!validDate(d))
        throw Error("Expected a valid YYYY-MM-DD date on row " + (i + 2) + ".");
      if (!from || d < from) from = d;
      if (!to || d > to) to = d;
    }
    if (city && date && row[city] && row[date]) {
      const id = JSON.stringify([row[city], row[date]]);
      if (keys.has(id))
        throw Error(
          "Conflicting observations for " +
            row[city] +
            " on " +
            row[date] +
            ".",
        );
      keys.add(id);
    }
    missing += Object.values(row).filter((v) => v === "").length;
    rows.push(row);
  });
  const summary: DatasetSummary = {
    records: rows.length,
    columns: headers.length,
    locations: city ? cities.size : null,
    from,
    to,
    missing,
    source: schema?.source || "Imported CSV",
  };
  return {
    rows,
    headers,
    schema,
    summary,
    cities: [...cities].sort(),
    filename,
    origin,
    csv,
    duplicates,
  };
}
export function download(text: string, name: string) {
  const url = URL.createObjectURL(
    new Blob([text], { type: "text/csv;charset=utf-8;" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export const formatDate = (s: string) =>
  new Intl.DateTimeFormat("en-IN", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(s + "T00:00:00Z"));
