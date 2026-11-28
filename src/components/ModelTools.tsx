import { useState } from "react";
import {
  GitBranch,
  TreeDeciduous,
  Layers3,
  Info,
  BookOpen,
} from "lucide-react";
import { guides } from "../lib/models";
import { Empty, Panel } from "./UI";
import { RainfallChart } from "./Charts";
import type { ModelKind, ModelMetadata } from "../lib/types";
export function ModelMetrics({
  kind,
  meta,
}: {
  kind: ModelKind;
  meta?: ModelMetadata;
}) {
  const g = guides[kind];
  const metrics = [...g.metrics];
  if (
    (kind === "regression" || kind === "ensemble") &&
    meta?.metrics?.mse !== undefined
  )
    metrics.splice(1, 0, ["mse", "MSE", "mm²"]);
  return (
    <section className="home-section">
      <div className="section-heading">
        <h2>Evaluation metrics</h2>
        <span className="reference">
          <i className={"dot " + (meta ? "green" : "amber")} />
          {meta
            ? meta.metric_source || "Measured evaluation"
            : "Metrics unavailable"}
        </span>
      </div>
      <div className="model-metrics">
        {metrics.map(([key, label, unit]) => {
          const val = meta?.metrics[key];
          return (
            <div className="stat-card" key={key}>
              <small>{label}</small>
              <strong>
                {val == null
                  ? "—"
                  : "" +
                    (unit === "%"
                      ? (val * 100).toFixed(2)
                      : Number(val.toFixed(3)).toString())}{" "}
                <em>{unit}</em>
              </strong>
              <small>
                {meta?.evaluation_set ?? "Awaiting evaluation artifacts"}
              </small>
            </div>
          );
        })}
      </div>
      {meta?.report_note && <p className="evidence-note">{meta.report_note}</p>}
      {meta?.provenance?.reference_differences?.map((d) => (
        <p className="evidence-note" key={d.metric}>
          Reference discrepancy for {d.metric}: measured{" "}
          {d.recomputed.toFixed(3)}, original approximate reference{" "}
          {d.brief_reference}. {meta.provenance?.comparability}
        </p>
      ))}
    </section>
  );
}
export function ModelExplanation({ kind }: { kind: ModelKind }) {
  const g = guides[kind];
  return (
    <>
      <div className="two-col">
        <Panel title="How it works">
          <p>{g.concept}</p>
          <h3>Training procedure</h3>
          <p>{g.training}</p>
        </Panel>
        <Panel title="Inputs and output">
          <dl className="vertical-dl">
            <dt>Input features</dt>
            <dd>{g.input}</dd>
            <dt>Model output</dt>
            <dd>{g.output}</dd>
          </dl>
          <h3>How this affects rainfall prediction</h3>
          <p>{g.impact}</p>
        </Panel>
      </div>
      {kind === "classification" && <NeighborLesson />}
      {kind === "ensemble" && <TreesLesson />}
      {kind === "clustering" && (
        <Panel title="Interpreting pattern labels">
          <p>
            Numeric cluster identifiers carry no inherent meaning. The backend
            must read the fitted model’s label mapping to describe an
            observation as relatively drier or wetter.
          </p>
        </Panel>
      )}
      <Panel title="Strengths and limitations">
        <div className="two-col">
          <div>
            <h3>Strength</h3>
            <p>{g.strength}</p>
          </div>
          <div>
            <h3>Limitation</h3>
            <p>{g.limitation}</p>
          </div>
        </div>
      </Panel>
    </>
  );
}
function NeighborLesson() {
  const [focus, setFocus] = useState(false);
  return (
    <Panel title="Inside the neighborhood">
      <div className="lesson-grid">
        <div
          className="knn-diagram"
          role="img"
          aria-label="Conceptual feature space with 21 neighbors around a query observation"
        >
          <div className={"neighborhood " + (focus ? "highlight" : "")} />
          {Array.from({ length: 21 }, (_, i) => {
            const angle = i * 2.39996,
              rad = 8 + Math.sqrt(i) * 6.7;
            return (
              <i
                key={i}
                className="neighbor-dot"
                style={{
                  left: 50 + Math.cos(angle) * rad + "%",
                  top: 50 + Math.sin(angle) * rad + "%",
                  background: i % 3 === 0 ? "#168f8d" : "#4c81d9",
                }}
              />
            );
          })}
          <b className="query-dot" />
        </div>
        <div>
          <span className="soft-label">Conceptual illustration</span>
          <h3>21 nearby training observations</h3>
          <p>
            The center diamond represents an input. The two dot colors represent
            historical class labels. Distance in the fitted feature space
            determines which examples participate in voting.
          </p>
          <button className="btn secondary" onClick={() => setFocus(!focus)}>
            {focus ? "Hide neighborhood" : "Highlight neighborhood"}
          </button>
        </div>
      </div>
    </Panel>
  );
}
function TreesLesson() {
  const [step, set] = useState(0);
  const items = [
    [
      "Feature splits",
      "Each tree considers randomized feature thresholds and recursively separates observations into smaller groups.",
    ],
    [
      "Leaf estimates",
      "An input follows a path through each tree. The terminal leaf provides that tree’s numerical estimate.",
    ],
    [
      "Combined estimate",
      "The arithmetic mean of the individual tree estimates is the Extra Trees output in millimetres.",
    ],
  ];
  return (
    <Panel title="How Extra Trees combines predictions">
      <div className="tree-steps">
        {[GitBranch, TreeDeciduous, Layers3].map((I, i) => (
          <button key={i} aria-pressed={step === i} onClick={() => set(i)}>
            <I size={22} />
            {items[i][0]}
          </button>
        ))}
      </div>
      <p aria-live="polite">{items[step][1]}</p>
      <h3>Bagging and boosting</h3>
      <p>
        Bagging averages models fitted independently to resampled training data.
        Boosting builds models in sequence, each one adjusting for the errors
        left by earlier models.
      </p>
    </Panel>
  );
}
export function ModelComparison({
  kind,
  meta,
}: {
  kind: ModelKind;
  meta?: ModelMetadata;
}) {
  const g = guides[kind];
  const [metric, setMetric] = useState(g.metrics[0][0]);
  const info = g.metrics.find((m) => m[0] === metric) ?? g.metrics[0];
  const rows = (meta?.comparison ?? []).filter((m) =>
    Number.isFinite(m.metrics[metric]),
  );
  return (
    <>
      <Panel title="Compared techniques">
        <div className="definition-grid">
          {g.methods.map(([k, v]) => (
            <article key={k}>
              <h3>{k}</h3>
              <p>{v}</p>
            </article>
          ))}
        </div>
      </Panel>
      <Panel title="Model comparison">
        <label className="select-label">
          Comparison metric
          <select value={metric} onChange={(e) => setMetric(e.target.value)}>
            {g.metrics.map(([k, l]) => (
              <option key={k} value={k}>
                {l}
              </option>
            ))}
          </select>
        </label>
        <RainfallChart
          data={
            rows.length
              ? {
                  points: rows.map((r) => ({
                    name: r.name,
                    value: r.metrics[metric] * (info[2] === "%" ? 100 : 1),
                  })),
                  valueLabel: info[1],
                  unit: info[2],
                }
              : undefined
          }
          empty="Comparison report not connected"
          hint="Per-algorithm scores appear when the training report includes comparable evaluations."
        />
        {rows.length > 0 && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Algorithm</th>
                  <th>{info[1]}</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.name}>
                    <td>{r.name}</td>
                    <td>
                      {(
                        r.metrics[metric] * (info[2] === "%" ? 100 : 1)
                      ).toFixed(3)}{" "}
                      {info[2]}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </>
  );
}
export function ConfusionMatrix({
  matrix,
}: {
  matrix?: ModelMetadata["confusion_matrix"];
}) {
  return (
    <Panel title="Confusion matrix">
      {matrix ? (
        <table>
          <caption>Held-out observations by actual and predicted class</caption>
          <thead>
            <tr>
              <th>Actual / predicted</th>
              <th>No Rain</th>
              <th>Rain</th>
            </tr>
          </thead>
          <tbody>
            {matrix.map((r, i) => (
              <tr key={i}>
                <th>{i ? "Rain" : "No Rain"}</th>
                {r.map((n, j) => (
                  <td key={j}>{n}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <Empty title="Confusion matrix unavailable" icon={BookOpen}>
          Connect the held-out evaluation counts for No Rain and Rain.
        </Empty>
      )}
      <h3>Reading classification errors</h3>
      <p>
        False positives predict Rain on a day below 1 mm. False negatives miss a
        day that reaches 1 mm. Precision measures the fraction of predicted rain
        events that occurred. Recall measures the fraction of observed rain
        events the model detected.
      </p>
      <div className="academic-note">
        <Info size={16} />
        <p>
          A model probability expresses estimated confidence. Check calibration
          on held-out data before interpreting it as an event frequency.
        </p>
      </div>
    </Panel>
  );
}
