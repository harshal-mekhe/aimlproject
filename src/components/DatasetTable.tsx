import { useState, useMemo } from "react";
import Papa from "papaparse";
import {
  Search,
  Download,
  ArrowUpDown,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import type { Dataset } from "../lib/types";
import { download, field } from "../lib/dataset";
import { Empty } from "./UI";
export function DatasetTable({ data }: { data: Dataset | null }) {
  const [q, setQ] = useState(""),
    [page, setPage] = useState(0),
    [sort, setSort] = useState({ column: "", direction: 1 });
  const [city, setCity] = useState(""),
    [from, setFrom] = useState(""),
    [to, setTo] = useState("");
  const size = 15;
  const cityKey = data && field(data, "city"),
    dayKey = data && field(data, "date");
  const filtered = useMemo(() => {
    if (!data) return [];
    const result = data.rows.filter(
      (r) =>
        (!city || !cityKey || r[cityKey] === city) &&
        (!from || !dayKey || r[dayKey] >= from) &&
        (!to || !dayKey || r[dayKey] <= to) &&
        (!q.trim() ||
          Object.values(r).some((v) =>
            v.toLowerCase().includes(q.trim().toLowerCase()),
          )),
    );
    if (sort.column) {
      const c = sort.column;
      const num =
        data.schema?.columns.find((f) => f.name === c)?.type === "number";
      result.sort(
        (a, b) =>
          sort.direction *
          (num && a[c] && b[c]
            ? Number(a[c]) - Number(b[c])
            : a[c].localeCompare(b[c], undefined, { numeric: true })),
      );
    }
    return result;
  }, [data, q, sort, city, from, to, cityKey, dayKey]);
  if (!data)
    return (
      <Empty>
        Import the master CSV to search, sort and export actual weather
        observations.
      </Empty>
    );
  const total = Math.max(1, Math.ceil(filtered.length / size)),
    p = Math.min(page, total - 1);
  return (
    <>
      <div className="toolbar dataset-filters">
        {cityKey && (
          <label>
            Location
            <select
              value={city}
              onChange={(e) => {
                setCity(e.target.value);
                setPage(0);
              }}
            >
              <option value="">All locations</option>
              {data.cities.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </label>
        )}
        {dayKey && (
          <>
            <label>
              From
              <input
                type="date"
                value={from}
                max={to || data.summary.to || undefined}
                onChange={(e) => {
                  setFrom(e.target.value);
                  setPage(0);
                }}
              />
            </label>
            <label>
              To
              <input
                type="date"
                value={to}
                min={from || data.summary.from || undefined}
                onChange={(e) => {
                  setTo(e.target.value);
                  setPage(0);
                }}
              />
            </label>
          </>
        )}
        {(city || from || to) && (
          <button
            className="text-link"
            onClick={() => {
              setCity("");
              setFrom("");
              setTo("");
              setPage(0);
            }}
          >
            Clear filters
          </button>
        )}
      </div>
      {from && to && from > to && (
        <p className="error" role="alert">
          Choose an end date on or after the start date.
        </p>
      )}
      <div className="toolbar">
        <label className="search">
          <Search size={16} />
          <input
            aria-label="Search all records"
            value={q}
            onChange={(e) => {
              setQ(e.target.value);
              setPage(0);
            }}
            placeholder="Search all records…"
          />
        </label>
        <button
          className="btn secondary"
          disabled={!filtered.length}
          onClick={() =>
            download(
              Papa.unparse(
                { fields: data.headers, data: filtered },
                { escapeFormulae: true },
              ),
              "aquasense_filtered.csv",
            )
          }
        >
          <Download size={15} /> Export filtered CSV
        </button>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {data.headers.map((h) => (
                <th
                  key={h}
                  aria-sort={
                    sort.column === h
                      ? sort.direction === 1
                        ? "ascending"
                        : "descending"
                      : "none"
                  }
                >
                  <button
                    onClick={() => {
                      setPage(0);
                      setSort({
                        column: h,
                        direction: sort.column === h ? -sort.direction : 1,
                      });
                    }}
                  >
                    {h}
                    <ArrowUpDown size={12} />
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filtered.slice(p * size, p * size + size).map((r, i) => (
              <tr key={i}>
                {data.headers.map((h) => (
                  <td key={h}>{r[h] || "—"}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {!filtered.length && <p>No records match your search.</p>}
      <div className="pagination">
        <span>{filtered.length.toLocaleString()} matching records</span>
        <div>
          <button
            aria-label="Previous page"
            className="icon-button"
            disabled={p === 0}
            onClick={() => setPage(p - 1)}
          >
            <ChevronLeft size={16} />
          </button>
          Page {p + 1} of {total}
          <button
            aria-label="Next page"
            className="icon-button"
            disabled={p + 1 >= total}
            onClick={() => setPage(p + 1)}
          >
            <ChevronRight size={16} />
          </button>
        </div>
      </div>
    </>
  );
}
