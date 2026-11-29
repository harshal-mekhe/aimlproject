import { useState } from "react";
import { Cpu, CloudRain } from "lucide-react";
import { useWorkspace } from "../lib/workspace";
import type { ModelKind } from "../lib/types";
import { guides } from "../lib/models";
import { models } from "./Home";
import { EnsembleDemonstration } from "./EnsembleDemonstration";
import { PageTitle, Panel, Tabs, IconBox } from "../components/UI";
import {
  ModelMetrics,
  ModelExplanation,
  ModelComparison,
  ConfusionMatrix,
} from "../components/ModelTools";
import { RainfallChart, ClusterVisualization } from "../components/Charts";
const chartNames: Record<ModelKind, [string, string][]> = {
  regression: [
    ["actual_predicted", "Actual vs predicted rainfall"],
    ["residuals", "Residual errors"],
  ],
  classification: [
    ["accuracy", "Accuracy by algorithm"],
    ["macro_f1", "Macro-F1 by algorithm"],
  ],
  ensemble: [["feature_importance", "Feature importance"]],
  clustering: [
    ["distribution", "Cluster distribution"],
    ["city_distribution", "City-level cluster distribution"],
    ["characteristics", "Cluster characteristic comparison"],
    ["k_selection", "K selection and inertia"],
  ],
};
export function ModelPage({ kind }: { kind: ModelKind }) {
  const [tab, setTab] = useState("Explanation");
  const { report, status } = useWorkspace();
  if (kind === "ensemble" && !status?.models?.ensemble) {
    return <EnsembleDemonstration />;
  }
  const meta = report[kind],
    g = guides[kind],
    model = models.find((m) => m[0] === kind)!;
  return (
    <>
      <PageTitle title={g.title} description={g.description} />
      <section className="model-banner">
        <IconBox icon={model[3]} color={model[4]} />
        <div>
          <small>Selected trained model</small>
          <h2>{meta?.selected_model ?? g.selected}</h2>
        </div>
        <span className="reference">
          <i
            className={"dot " + (status?.models?.[kind] ? "green" : "amber")}
          />
          {status?.models?.[kind]
            ? status.delivery === "archive"
              ? "Saved model runs"
              : "Model connected"
            : "Model unavailable"}
        </span>
      </section>
      {status?.model_errors?.[kind] && (
        <div className="notice">
          {status.model_errors[kind]}. This model has no available outputs.
        </div>
      )}
      <ModelMetrics kind={kind} meta={meta} />
      <Tabs
        items={["Explanation", "Algorithm comparison", "Evaluation charts"]}
        active={tab}
        onChange={setTab}
      />
      <div className="stack">
        {tab === "Explanation" ? (
          <>
            <ModelExplanation kind={kind} />
            {meta?.features && (
              <Panel title="Verified model inputs">
                <p>
                  {meta.feature_schema_source} · {meta.features.length} ordered
                  features
                </p>
                <div className="feature-chips">
                  {meta.features.map((f) => (
                    <code key={f}>{f}</code>
                  ))}
                </div>
              </Panel>
            )}
            {meta?.centroid_rainfall_mm && (
              <Panel title="Fitted cluster interpretation">
                <p>
                  {meta.label_source}.{" "}
                  {Object.entries(meta.centroid_rainfall_mm)
                    .map(
                      ([k, v]) =>
                        "Cluster " +
                        k +
                        " (" +
                        meta.cluster_labels?.[k] +
                        "): " +
                        v.toFixed(2) +
                        " mm",
                    )
                    .join(" · ")}
                  .
                </p>
              </Panel>
            )}
          </>
        ) : tab === "Algorithm comparison" ? (
          <>
            <ModelComparison kind={kind} meta={meta} />
            {kind === "ensemble" && (
              <Panel title="Regression vs ensemble">
                <p>
                  Available estimates use the same 2025 target-date evaluation.
                  A dash indicates an unavailable evaluation.
                </p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>MAE (mm)</th>
                        <th>RMSE (mm)</th>
                        <th>R²</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(["regression", "ensemble"] as const).map((k) => (
                        <tr key={k}>
                          <td>{guides[k].selected}</td>
                          {guides[k].metrics.map(([key]) => (
                            <td key={key}>
                              {report[k]?.metrics[key]?.toFixed(3) ?? "—"}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </Panel>
            )}
          </>
        ) : (
          <>
            {kind === "classification" && (
              <ConfusionMatrix matrix={meta?.confusion_matrix} />
            )}{" "}
            {kind === "clustering" && (
              <Panel title="PCA cluster projection">
                <ClusterVisualization data={meta?.charts?.pca} />
              </Panel>
            )}
            {chartNames[kind].map(([key, title]) => (
              <Panel key={key} title={title}>
                <RainfallChart
                  data={meta?.charts?.[key]}
                  kind={
                    key === "actual_predicted" || key === "k_selection"
                      ? "area"
                      : key === "residuals"
                        ? "scatter"
                        : "bar"
                  }
                  hint={
                    key === "feature_importance"
                      ? "Feature importance appears only when supplied by the fitted ensemble."
                      : "Connect the evaluation artifacts to view measured results."
                  }
                />
              </Panel>
            ))}
          </>
        )}
      </div>
      <div className="model-footer">
        <Cpu size={17} />
        <span>Explore the selected model in the prediction workspace.</span>
        <a className="btn secondary" href="#prediction">
          <CloudRain size={15} /> Rainfall Prediction
        </a>
      </div>
    </>
  );
}
