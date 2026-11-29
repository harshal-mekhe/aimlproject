import { CloudRain, FlaskConical, Layers3, Workflow } from "lucide-react";
import { Panel } from "../UI";
import type {
  ExplorerResult,
  ExplorerEvidence,
  AmountOutput,
  CategoryOutput,
  PatternOutput,
} from "../../lib/explorer";
import {
  BackScatter,
  Bars,
  ClusterHistogram,
  ClusterScatter,
  Effects,
  HistoricalBars,
  fmt,
  monthName,
  label,
  palette,
} from "./Charts";

function Scorecard({ r, e }: { r: ExplorerResult; e: ExplorerEvidence }) {
  const cls = r.family === "classification";
  const rows = cls
    ? ([
        ["Accuracy", "accuracy"],
        ["Macro-F1", "macro_f1"],
        ["Climatology accuracy", "baseline_accuracy"],
        ["Climatology macro-F1", "baseline_macro_f1"],
      ] as const)
    : ([
        ["MAE (mm)", "mae_mm"],
        ["RMSE (mm)", "rmse_mm"],
        ["Seasonal mean MAE (mm)", "baseline_mae_mm"],
      ] as const);
  const diff = cls
    ? e.test.macro_f1 - e.test.baseline_macro_f1
    : e.test.baseline_mae_mm - e.test.mae_mm;
  return (
    <Panel
      title={`Lead ${r.lead} · chronological evaluation`}
      extra={<span className="soft-label">All locations</span>}
    >
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Measure</th>
              <th>Validation · 2022–23</th>
              <th>Held out · 2025</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, key]) => (
              <tr key={key}>
                <th>{name}</th>
                {[e.validation, e.test].map((s, i) => (
                  <td key={i}>{fmt(s[key], cls ? 3 : 2)}</td>
                ))}
              </tr>
            ))}
            <tr>
              <th>City-month cases</th>
              <td>{e.validation.n}</td>
              <td>{e.test.n}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p className="mx-caption">
        {cls
          ? "The comparison predicts the most frequent training category for each city and calendar month."
          : "The comparison uses the city’s historical calendar-month mean."}{" "}
        On the held-out set the model{" "}
        {diff === 0
          ? "matched the baseline"
          : diff > 0
            ? "improved on the baseline"
            : "performed worse than the baseline"}
        {diff !== 0
          ? " by " +
            fmt(Math.abs(diff), cls ? 3 : 2) +
            (cls ? " macro-F1" : " mm MAE")
          : ""}
        . Seven annual cycles limit the evidence for future skill.
      </p>
    </Panel>
  );
}

function ClusterAnalysis({ r, p }: { r: ExplorerResult; p: PatternOutput }) {
  return (
    <>
      <div className="mx-pair">
        <ClusterScatter data={p} />
        <Panel title="Fitted weather groups">
          <div className="mx-profiles">
            {p.clusters.map((c, i) => (
              <div key={c.cluster_id}>
                <strong style={{ color: palette[i] }}>{c.label}</strong>
                <span>
                  {c.days} days · {fmt(c.share * 100)}%
                </span>
                <small>
                  Fitted rainfall centroid{" "}
                  {fmt(c.centroid_profile.rainfall_mm, 2)} mm/day
                </small>
                <small>
                  Mean distance to centroid{" "}
                  {c.mean_distance == null
                    ? "unavailable"
                    : fmt(c.mean_distance, 2)}
                </small>
              </div>
            ))}
          </div>
          <p className="mx-caption">
            K-Means assigns each observed day to its nearest fitted centroid in
            scaled feature space. A centroid describes the group’s typical
            feature values.
          </p>
        </Panel>
      </div>
      <div className="mx-pair">
        <ClusterHistogram data={p} />
        <Panel title="Historical cluster separation">
          {p.evaluation?.metrics.silhouette != null &&
          p.evaluation?.metrics.davies_bouldin != null ? (
            <>
              <div className="mx-profiles">
                <div>
                  <strong>Silhouette</strong>
                  <span>{fmt(p.evaluation.metrics.silhouette, 3)}</span>
                </div>
                <div>
                  <strong>Davies–Bouldin</strong>
                  <span>{fmt(p.evaluation.metrics.davies_bouldin, 3)}</span>
                </div>
              </div>
              <p className="mx-caption">
                {p.evaluation.evaluation_set}. Silhouette measures within-group
                cohesion relative to separation. Lower Davies–Bouldin values
                indicate better separated groups. Both describe historical
                observations.
              </p>
            </>
          ) : (
            <p>Independent historical cluster scores are unavailable.</p>
          )}
        </Panel>
      </div>
      <div className="mx-pair">
        <Panel title="Nearest historical months">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Month</th>
                  <th>Rain (mm)</th>
                  <th>Distance</th>
                </tr>
              </thead>
              <tbody>
                {p.analogues.map((a) => (
                  <tr key={a.period}>
                    <th>{monthName(a.period)}</th>
                    <td>{fmt(a.profile.rainfall_total_mm)}</td>
                    <td>{fmt(a.distance, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mx-caption">{p.distance_method}</p>
        </Panel>
        <Bars
          title="Historical seasonal pattern"
          rows={p.seasonal_patterns.map((s) => ({
            name: s.season,
            value: s.mean_daily_rainfall_mm,
          }))}
          unit="mm/day"
          note={`Mean daily rainfall by season across complete observed months at ${r.city}.`}
        />
      </div>
      <HistoricalBars result={r} />
      <details className="mx-details">
        <summary>Fitted clustering inputs</summary>
        <p>{p.features.map(label).join(" · ")}</p>
      </details>
    </>
  );
}

function CategoryAnalysis({
  o,
  e,
}: {
  o: CategoryOutput;
  e: ExplorerEvidence;
}) {
  const labels = o.class_order;
  const selected = o.explanation.classes?.find((c) => c.label === o.label);
  return (
    <>
      <div className="mx-pair">
        <Bars
          title="Fitted class probabilities"
          unit="%"
          rows={labels.map((l, i) => ({
            name: l,
            value: o.probabilities[l] * 100,
            color: palette[i],
          }))}
          note="These probabilities are fitted monthly class scores. Their calibration on future months is unknown."
        />
        <Panel title="How the category is defined">
          <p>
            Below-normal totals fall below {fmt(o.thresholds.lower_mm, 2)} mm.
            Above-normal totals exceed {fmt(o.thresholds.upper_mm, 2)} mm. The
            boundaries and values between them belong to near normal.
          </p>
          <p className="mx-caption">
            Thresholds are the training city-month terciles. Dry months can have
            tied thresholds. The classifier returns the category with the
            highest fitted probability.
          </p>
        </Panel>
      </div>
      <div className="mx-pair">
        <Panel title="Held-out confusion matrix">
          <div className="table-wrap">
            <table className="mx-matrix">
              <thead>
                <tr>
                  <th>Actual ↓ / predicted →</th>
                  {labels.map((l) => (
                    <th key={l}>{l}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {e.confusion_matrix?.map((row, i) => (
                  <tr key={i}>
                    <th>{labels[i]}</th>
                    {row.map((v, j) => (
                      <td key={j} className={i === j ? "mx-diagonal" : ""}>
                        {v}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mx-caption">
            Counts cover the selected lead across the 24 locations in 2025.
          </p>
        </Panel>
        <Bars
          title="Observed class frequencies"
          unit="cases"
          rows={(e.class_frequency || []).map((v, i) => ({
            name: v.label,
            value: v.actual,
            color: palette[i],
          }))}
          note="Actual held-out cases in each category, using thresholds frozen before the test origins."
        />
      </div>
      {selected && (
        <Effects
          title="What shaped the selected class score"
          unit="logit"
          rows={selected.contributions.map((c) => ({
            name: c.feature,
            value: c.contribution,
          }))}
          note={`Largest absolute terms in this class’s linear score. The intercept is ${fmt(selected.intercept, 3)}. Softmax compares the scores of all three classes to produce the probabilities.`}
        />
      )}
      {o.explanation.neighbors && (
        <Panel title="Nearest fitted training examples">
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>City</th>
                  <th>Historical target</th>
                  <th>Category</th>
                  <th>Distance</th>
                </tr>
              </thead>
              <tbody>
                {o.explanation.neighbors.map((n, i) => (
                  <tr key={i}>
                    <th>{n.city}</th>
                    <td>{n.target_month}</td>
                    <td>{n.label}</td>
                    <td>{fmt(n.distance, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mx-caption">
            The fitted classifier compares encoded and scaled inputs. Closer
            neighbors receive more voting weight. Each class probability is its
            share of the total neighbor weight.
          </p>
        </Panel>
      )}
    </>
  );
}
function AmountAnalysis({
  r,
  o,
  e,
}: {
  r: ExplorerResult;
  o: AmountOutput;
  e: ExplorerEvidence;
}) {
  const ridge = r.family === "regression";
  return (
    <>
      <div className="mx-pair">
        <HistoricalBars result={r} estimate={o.rainfall_mm} />
        {ridge ? (
          <BackScatter e={e} />
        ) : (
          <Bars
            title="Ensemble and regression estimates"
            unit="mm"
            rows={[
              { name: "Extra Trees", value: o.rainfall_mm, color: palette[0] },
              { name: "Ridge", value: o.regression_mm, color: palette[1] },
              {
                name: "Median",
                value: r.reference.median_mm,
                color: "#95b6d3",
              },
            ]}
            note="Both models use the same origin and target. The historical median provides a seasonal reference."
          />
        )}
      </div>
      {ridge ? (
        <Effects
          title="Feature contributions to this estimate"
          rows={o.contributions.map((c) => ({
            name: c.feature,
            value: c.contribution_mm,
          }))}
          unit="mm"
          note={`The seven largest signed terms are shown. Each coefficient multiplies a standardized numeric or one-hot feature. All terms, the ${fmt(o.intercept_mm)} mm intercept and the ${fmt(o.baseline_mm)} mm seasonal median sum to ${fmt(o.raw_mm)} mm before flooring at zero. Ridge shrinks coefficients during fitting.`}
        />
      ) : (
        <div className="mx-pair">
          <Effects
            title="Tree feature importance"
            rows={o.feature_importance.map((c) => ({
              name: c.feature,
              value: c.importance * 100,
            }))}
            unit="%"
            note="Share of total impurity reduction across the fitted forest. This global ranking describes fitted splits and provides no causal attribution."
          />
          <Bars
            title="Individual tree estimates"
            rows={treeBins(o.tree_outputs_mm)}
            unit="trees"
            note={`The ${o.tree_count} randomized trees estimate departures from the historical median. The model averages their raw estimates, then floors the result at zero. The spread describes tree disagreement.`}
          />
        </div>
      )}
    </>
  );
}
function treeBins(values: number[]) {
  const lo = Math.min(...values),
    hi = Math.max(...values);
  if (lo === hi) return [{ name: fmt(lo), value: values.length }];
  const width = (hi - lo) / 6,
    rows = Array.from({ length: 6 }, (_, i) => ({
      name: fmt(lo + i * width, 1) + "–" + fmt(lo + (i + 1) * width, 1),
      value: 0,
    }));
  for (const v of values)
    rows[Math.min(5, Math.floor((v - lo) / width))].value++;
  return rows;
}
export function ExplorerResults({
  result: r,
  evidence: e,
}: {
  result: ExplorerResult;
  evidence: ExplorerEvidence | null;
}) {
  const cls = r.family === "classification",
    cluster = r.family === "clustering",
    fallback = r.prediction_type === "historical_reference";
  const amount = r.output as AmountOutput,
    cat = r.output as CategoryOutput,
    pat = r.output as PatternOutput;
  const value = fallback
    ? fmt(r.reference.median_mm)
    : cluster
      ? String(pat.observed_days)
      : cls
        ? cat.label
        : fmt(amount.rainfall_mm);
  const difference = amount.difference_from_median_mm;
  const familyLabel = fallback
    ? "Historical monthly median"
    : cluster
      ? "Historical analogues"
      : cls
        ? "Predicted rainfall category"
        : "Experimental monthly estimate";
  return (
    <div className="mx-results" aria-live="polite">
      <section className="mx-result-banner">
        <div>
          <div className="mx-kicker">
            {cluster ? <Workflow size={15} /> : <FlaskConical size={15} />}{" "}
            {familyLabel}
          </div>
          <h2>
            {value}{" "}
            <small>
              {fallback || (!cluster && !cls)
                ? "mm"
                : cluster
                  ? "observed days"
                  : ""}
            </small>
          </h2>
          <p>
            {r.city} · {monthName(r.target_month)} · {r.algorithm}
          </p>
        </div>
        <div className="mx-reference">
          <span>Historical monthly median</span>
          <strong>{fmt(r.reference.median_mm)} mm</strong>
          <small>
            Historical range {fmt(r.reference.low_mm)}–
            {fmt(r.reference.high_mm)} mm
          </small>
        </div>
      </section>
      {r.warnings.map((w, i) => (
        <p className="notice" key={i}>
          {w}
        </p>
      ))}
      {!fallback && !cls && !cluster && (
        <p className="mx-note">
          <CloudRain size={17} />{" "}
          {difference === 0
            ? "Matches the historical median."
            : fmt(Math.abs(difference)) +
              " mm " +
              (difference < 0 ? "below" : "above") +
              " the historical median."}{" "}
          The annual outlook uses its independently selected methods.
        </p>
      )}
      {cluster ? (
        <p className="mx-note">
          <Layers3 size={17} /> These groups describe observed days from earlier
          years in the same calendar month. The selected future month has no
          cluster assignment.
        </p>
      ) : null}
      {fallback ? (
        <HistoricalBars result={r} />
      ) : cluster ? (
        <ClusterAnalysis r={r} p={pat} />
      ) : cls && e ? (
        <>
          <CategoryAnalysis o={cat} e={e} />
          <HistoricalBars result={r} />
        </>
      ) : e ? (
        <AmountAnalysis r={r} o={amount} e={e} />
      ) : null}
      {e && <Scorecard r={r} e={e} />}
      {Object.keys(r.features).length > 0 && (
        <details className="mx-details">
          <summary>View the model’s input features</summary>
          <p>
            City, season, lead and coordinates identify the case. Rainfall lags
            and rolling totals use complete months before the issue.
            Calendar-month references come from the training archive.
          </p>
          <div className="mx-features">
            {Object.entries(r.features).map(([k, v]) => (
              <div key={k}>
                <span>{label(k)}</span>
                <strong>{typeof v === "number" ? fmt(v, 2) : v}</strong>
              </div>
            ))}
          </div>
        </details>
      )}
      <footer className="mx-provenance">
        <strong>Data and limitations</strong>
        <p>
          {r.source} {r.reference.method} This range uses{" "}
          {r.reference.observations.length} historical years. The
          city-coordinate estimates are experimental.
        </p>
        <small>
          {r.version} · Issue {r.issue_month} · Prepared{" "}
          {new Date(r.issued_at).toLocaleDateString("en-IN", {
            timeZone: "Asia/Kolkata",
          })}
        </small>
      </footer>
    </div>
  );
}
