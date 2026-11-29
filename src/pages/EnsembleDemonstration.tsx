import { useState } from "react";
import { CloudRain, GitBranch, Layers3 } from "lucide-react";
import { RainfallChart } from "../components/Charts";
import {
  DatasetStatCard,
  IconBox,
  PageTitle,
  Panel,
  Tabs,
} from "../components/UI";
import { guides } from "../lib/models";
// A dated excerpt of the Pune monthly explorer export, its lead-specific test
// reports and the untouched 2025 rows from outlook/backtest_results.csv.
import run from "./ensemble-demonstration.json";

const mm = (value: number) => value.toFixed(2) + " mm";
const month = (iso: string) =>
  new Intl.DateTimeFormat("en-GB", {
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(iso + "-01T00:00:00Z"));

export function EnsembleDemonstration() {
  const [tab, setTab] = useState("Explanation");
  const [tree, setTree] = useState(0);
  const [caseIndex, setCase] = useState(6);
  const test = run.history[caseIndex];
  const difference = test.ensemble - test.actual;
  return (
    <>
      <PageTitle
        title={guides.ensemble.title}
        description="Inspect a fitted Extra Trees forest and compare its monthly rainfall estimates with held-out observations."
      />
      <section className="model-banner">
        <IconBox icon={Layers3} color="teal" />
        <div>
          <small>Monthly rainfall model</small>
          <h2>Extra Trees Regressor</h2>
        </div>
        <span className="reference">
          <i className="dot green" />
          Saved monthly run
        </span>
      </section>
      <Tabs
        items={["Explanation", "Algorithm comparison", "Evaluation charts"]}
        active={tab}
        onChange={setTab}
      />
      <div className="stack">
        {tab === "Explanation" && (
          <>
            <Panel title={run.city + " · " + month(run.target)}>
              <p>
                The {month(run.issue)} run estimated{" "}
                <strong>{mm(run.estimate)}</strong> for the whole target month,{" "}
                {run.lead} months ahead. Use the slider to inspect any of the{" "}
                {run.trees.length} fitted trees.
              </p>
              <div className="home-section">
                <label htmlFor="ensemble-tree">
                  <strong>
                    Inspect tree {tree + 1} of {run.trees.length}
                  </strong>
                </label>
                <input
                  id="ensemble-tree"
                  type="range"
                  min={1}
                  max={run.trees.length}
                  value={tree + 1}
                  onChange={(e) => setTree(Number(e.target.value) - 1)}
                  style={{
                    display: "block",
                    width: "100%",
                    marginBlock: "10px",
                    accentColor: "var(--blue)",
                  }}
                />
              </div>
              <div className="outlook-stats" aria-live="polite">
                <DatasetStatCard
                  icon={GitBranch}
                  color="teal"
                  label={"Tree " + (tree + 1)}
                  value={mm(run.trees[tree])}
                  note="Individual raw estimate"
                />
                <DatasetStatCard
                  icon={Layers3}
                  color="blue"
                  label="Ensemble estimate"
                  value={mm(run.estimate)}
                  note={run.trees.length + " trees combined"}
                />
                <DatasetStatCard
                  icon={CloudRain}
                  color="violet"
                  label="Historical median"
                  value={mm(run.median)}
                  note="Same city and calendar month"
                />
              </div>
            </Panel>
            <Panel title="How the trees reach one estimate">
              <p>
                Each tree follows randomized splits on inputs such as season,
                location and earlier rainfall totals. Its leaf estimates a
                departure from the historical monthly median. Adding the median
                gives each tree value shown above. The forest averages all{" "}
                {run.trees.length} values and floors the final rainfall estimate
                at zero.
              </p>
            </Panel>
          </>
        )}
        {tab === "Algorithm comparison" && (
          <Panel title="How did Extra Trees compare?">
            <p>
              These scores use the same {run.testCases} held-out city-months in
              2025 at lead {run.lead}. Smaller errors indicate closer estimates.
            </p>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Monthly method</th>
                    <th>MAE (mm)</th>
                    <th>RMSE (mm)</th>
                  </tr>
                </thead>
                <tbody>
                  {(
                    [
                      ["Extra Trees", run.ensemble],
                      ["Ridge regression", run.ridge],
                      ["Historical seasonal mean", run.seasonalMean],
                    ] as const
                  ).map(([name, scores]) => (
                    <tr key={name}>
                      <th>{name}</th>
                      <td>{scores.mae.toFixed(2)}</td>
                      <td>{scores.rmse.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="evidence-note">
              The seasonal mean had the lower average absolute error in this
              comparison. Averaging trees can capture nonlinear relationships,
              but performance depends on the training record and forecast lead.
            </p>
          </Panel>
        )}
        {tab === "Evaluation charts" && (
          <>
            <Panel title={"Held-out rainfall in " + run.city}>
              <label>
                2025 target month{" "}
                <select
                  value={caseIndex}
                  onChange={(e) => setCase(Number(e.target.value))}
                >
                  {run.history.map((r, i) => (
                    <option value={i} key={r.target}>
                      {month(r.target)}
                    </option>
                  ))}
                </select>
              </label>
              <p aria-live="polite">
                Extra Trees estimated <strong>{mm(test.ensemble)}</strong>. The
                archive recorded <strong>{mm(test.actual)}</strong>. The signed
                error was {difference > 0 ? "+" : ""}
                {mm(difference)}.
              </p>
              <RainfallChart
                kind="bar"
                data={{
                  points: run.history.map((r) => ({
                    name: r.target,
                    value: r.actual,
                    series: r.ensemble,
                  })),
                  valueLabel: "Archive total",
                  seriesLabel: "Extra Trees",
                  unit: "Monthly rainfall (mm)",
                }}
              />
              <p className="evidence-note">
                Blue bars show archive totals. Teal bars show the original lead-
                {run.lead} backtest estimates. Training for this held-out
                evaluation ended in December 2023.
              </p>
            </Panel>
            <Panel title="Feature importance">
              <p>
                These are the six largest shares of impurity reduction in the
                monthly forest fitted through December 2025. The ranking
                summarizes how the forest split its training data.
              </p>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Fitted input</th>
                      <th>Importance</th>
                    </tr>
                  </thead>
                  <tbody>
                    {run.importance.map((f) => (
                      <tr key={f.feature}>
                        <th>
                          {f.feature
                            .replace(/^numeric__|^category__/, "")
                            .replaceAll("_", " ")}
                        </th>
                        <td>{(100 * f.importance).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </Panel>
          </>
        )}
      </div>
      <p className="evidence-note">
        This demonstration uses the monthly ensemble. The separate next-day
        Extra Trees artifact is unavailable.
      </p>
    </>
  );
}
