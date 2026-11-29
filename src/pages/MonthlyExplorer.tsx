import { useEffect, useState } from "react";
import {
  CalendarDays,
  ChartNoAxesCombined,
  Check,
  ChevronDown,
  FlaskConical,
  Layers3,
  MapPin,
  ScatterChart,
  Waypoints,
} from "lucide-react";
import { PageTitle, Empty, Tabs } from "../components/UI";
import { ExplorerResults } from "../components/explorer/Results";
import { monthName } from "../components/explorer/Charts";
import { api } from "../lib/api";
import type {
  Catalog,
  ExplorerEvidence,
  ExplorerResult,
  Family,
} from "../lib/explorer";
import { OutlookPage } from "./Outlook";
import "./monthly-explorer.css";

const choices = [
  {
    key: "regression",
    title: "Regression",
    description: "Estimate monthly rainfall",
    icon: ChartNoAxesCombined,
  },
  {
    key: "classification",
    title: "Classification",
    description: "Compare rainfall categories",
    icon: Waypoints,
  },
  {
    key: "ensemble",
    title: "Ensemble Learning",
    description: "Explore tree estimates",
    icon: Layers3,
  },
  {
    key: "clustering",
    title: "Clustering",
    description: "Find historical analogues",
    icon: ScatterChart,
  },
] as const;

export function MonthlyExplorer() {
  const [catalog, setCatalog] = useState<Catalog | null>(null),
    [city, setCity] = useState(""),
    [month, setMonth] = useState(""),
    [family, setFamily] = useState<Family>("regression"),
    [view, setView] = useState("Model explorer"),
    [run, setRun] = useState<{
      result: ExplorerResult;
      evidence: ExplorerEvidence | null;
    } | null>(null),
    [catalogError, setCatalogError] = useState(""),
    [failure, setFailure] = useState(""),
    [retry, setRetry] = useState(0);
  useEffect(() => {
    const c = new AbortController();
    setCatalogError("");
    api
      .explorerCatalog(c.signal)
      .then((v) => {
        if (c.signal.aborted) return;
        setCatalog(v);
        setCity((prev) =>
          v.locations.some((l) => l.city === prev)
            ? prev
            : (v.locations.find((l) => l.city === "Pune") || v.locations[0])
                ?.city || "",
        );
        setMonth((prev) =>
          v.months.some((m) => m.target_month === prev)
            ? prev
            : v.months[0]?.target_month || "",
        );
      })
      .catch((err) => {
        if (!c.signal.aborted) setCatalogError(err.message);
      });
    return () => c.abort();
  }, [retry]);
  useEffect(() => {
    const c = new AbortController();
    setFailure("");
    setRun(null);
    if (!catalog || !city || !month || view !== "Model explorer") return;
    const lead = catalog.months.find((m) => m.target_month === month)?.lead;
    if (!lead) return;
    if (!catalog.models[family].available) {
      setFailure(
        catalog.models[family].error || "Selected artifact unavailable.",
      );
      return;
    }
    Promise.all([
      api.explorerResult(city, month, family, c.signal),
      family === "clustering"
        ? Promise.resolve(null)
        : api.explorerEvidence(family, lead, c.signal),
    ])
      .then(([result, evidence]) => {
        if (c.signal.aborted) return;
        if (
          result.city !== city ||
          result.target_month !== month ||
          result.family !== family ||
          result.lead !== lead
        )
          throw Error(
            "The returned evidence does not match the selected city, month and approach.",
          );
        setRun({ result, evidence });
      })
      .catch((err) => {
        if (!c.signal.aborted) setFailure(err.message);
      });
    return () => c.abort();
  }, [catalog, city, month, family, view, retry]);
  const lead = catalog?.months.find((m) => m.target_month === month)?.lead;
  const current =
    run &&
    run.result.family === family &&
    run.result.city === city &&
    run.result.target_month === month
      ? run
      : null;
  return (
    <div className="monthly-explorer">
      <PageTitle
        title="Monthly Rainfall Model Explorer"
        description="Explore rainfall estimates, category predictions and historical weather patterns for a Maharashtra location."
        action={
          <span className="region">
            <FlaskConical size={16} /> Experimental
          </span>
        }
      />
      <Tabs
        items={["Model explorer", "12-month outlook"]}
        active={view}
        onChange={setView}
      />
      {view === "12-month outlook" ? (
        <OutlookPage initialCity={city} />
      ) : (
        <>
          <section
            className="panel mx-controls"
            aria-label="Monthly model selection"
          >
            <div className="mx-selects">
              <label>
                <span>
                  <MapPin size={15} /> Sampling location
                </span>
                <div>
                  <select
                    aria-label="Sampling location"
                    value={city}
                    onChange={(e) => setCity(e.target.value)}
                  >
                    {catalog?.locations.map((l) => (
                      <option key={l.city}>{l.city}</option>
                    ))}
                  </select>
                  <ChevronDown size={15} />
                </div>
              </label>
              <label>
                <span>
                  <CalendarDays size={15} /> Target month
                </span>
                <div>
                  <select
                    aria-label="Target month"
                    value={month}
                    onChange={(e) => setMonth(e.target.value)}
                  >
                    {catalog?.months.map((m) => (
                      <option key={m.target_month} value={m.target_month}>
                        {monthName(m.target_month)}
                      </option>
                    ))}
                  </select>
                  <ChevronDown size={15} />
                </div>
              </label>
              <div className="mx-issue">
                <small>Forecast origin</small>
                <strong>
                  {catalog ? monthName(catalog.issue_month) : "Loading…"}
                </strong>
                <span>{lead ? `Lead ${lead} of 12` : ""}</span>
              </div>
            </div>
            <fieldset className="mx-picker">
              <legend>Model approach</legend>
              <div>
                {choices.map(({ key, title, description, icon: Icon }) => (
                  <button
                    key={key}
                    type="button"
                    className={"mx-choice mx-" + key}
                    aria-pressed={family === key}
                    onClick={() => setFamily(key)}
                  >
                    <span className="mx-choice-top">
                      <i>
                        <Icon size={20} />
                      </i>
                      {family === key && <Check size={16} />}
                    </span>
                    <strong>{title}</strong>
                    <small>{description}</small>
                  </button>
                ))}
              </div>
            </fieldset>
          </section>
          {catalogError || failure ? (
            <div className="error" role="alert">
              {catalogError || failure}{" "}
              <button
                className="text-link"
                onClick={() => setRetry((n) => n + 1)}
              >
                Retry
              </button>
            </div>
          ) : current ? (
            <ExplorerResults
              result={current.result}
              evidence={current.evidence}
            />
          ) : (
            <div role="status">
              <Empty title="Loading monthly evidence" icon={FlaskConical}>
                Retrieving the selected model, observations and evaluation.
              </Empty>
            </div>
          )}
        </>
      )}
    </div>
  );
}
