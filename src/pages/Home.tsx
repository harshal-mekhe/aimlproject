import { useState } from "react";
import {
  Database,
  Network,
  CloudRain,
  FlaskConical,
  Layers3,
  MapPin,
  CalendarDays,
  Table2,
  SlidersHorizontal,
  BrainCircuit,
  ChartNoAxesCombined,
  ScanLine,
  Check,
  Sprout,
  Droplets,
  GraduationCap,
  ChartLine,
  Compass,
  Target,
  Lightbulb,
  Info,
  ScatterChart,
  GitFork,
  ArrowRight,
} from "lucide-react";
import {
  DatasetStatCard,
  IconBox,
  Modal,
  PageTitle,
  Panel,
} from "../components/UI";
import { Region } from "../components/Navigation";
import { useWorkspace } from "../lib/workspace";
export const models = [
  [
    "regression",
    "Regression",
    "Polynomial Ridge Regression",
    ChartNoAxesCombined,
    "blue",
  ],
  [
    "classification",
    "Classification",
    "K-Nearest Neighbors · K = 21",
    GitFork,
    "teal",
  ],
  ["ensemble", "Ensemble learning", "Extra Trees Regressor", Layers3, "violet"],
  ["clustering", "Clustering", "K-Means · 2 clusters", ScatterChart, "amber"],
] as const;
const steps = [
  ["Historical dataset", Database, "blue"],
  ["Data cleaning", ScanLine, "teal"],
  ["Feature engineering", SlidersHorizontal, "violet"],
  ["Machine learning", BrainCircuit, "blue"],
  ["Model evaluation", ChartNoAxesCombined, "amber"],
  ["Rainfall prediction", CloudRain, "teal"],
] as const;
export function Home() {
  const { data } = useWorkspace();
  const [show, setShow] = useState(false);
  return (
    <>
      <PageTitle
        title="Project overview"
        description="Maharashtra rainfall prediction and weather pattern analysis."
        action={<Region />}
      />
      <section className="hero">
        <div className="hero-grid" />
        <div className="hero-art">
          <img
            src="/terrain.svg"
            alt="Illustrated mountain terrain cutaway with a river and rain clouds"
          />
        </div>
        <div className="hero-copy">
          <span className="hero-eyebrow">
            <FlaskConical size={13} /> MACHINE LEARNING PROJECT
          </span>
          <h2>
            AquaSense <span>AI</span>
          </h2>
          <h3>
            Predicting Rainfall.
            <br />
            <em>Understanding Weather Patterns.</em>
          </h3>
          <p>
            Explore historical weather data and machine learning models for
            next-day rainfall prediction in Maharashtra.
          </p>
        </div>
        <div className="hero-actions">
          <a className="btn primary" href="#dataset">
            <Database size={16} /> Explore Dataset
          </a>
          <button className="btn hero-secondary" onClick={() => setShow(true)}>
            <Network size={16} /> Explore ML Models
          </button>
          <a className="btn hero-secondary" href="#prediction">
            <CloudRain size={16} /> Rainfall Prediction
          </a>
        </div>
      </section>
      <section className="home-section">
        <div className="section-heading">
          <h2>Dataset at a glance</h2>
          <span className="reference">
            <i className={"dot " + (data ? "green" : "amber")} />
            {data
              ? data.origin === "local"
                ? "Imported dataset"
                : "Verified master dataset"
              : "Awaiting dataset"}
          </span>
        </div>
        <div className="stats">
          <DatasetStatCard
            icon={Table2}
            color="blue"
            value={data?.summary.records.toLocaleString("en-US") ?? "—"}
            label="Total records"
            note="Daily weather observations"
          />
          <DatasetStatCard
            icon={Layers3}
            color="violet"
            value={String(data?.summary.columns ?? "—")}
            label="Dataset columns"
            note="Features and prediction targets"
          />
          <DatasetStatCard
            icon={MapPin}
            color="teal"
            value={data ? String(data.summary.locations ?? "—") : "—"}
            label="Locations"
            note="Selected Maharashtra cities"
          />
          <DatasetStatCard
            icon={CalendarDays}
            color="amber"
            value={
              data
                ? data.summary.from && data.summary.to
                  ? data.summary.from.slice(0, 4) +
                    "–" +
                    data.summary.to.slice(0, 4)
                  : "—"
                : "—"
            }
            label="Study period"
            note="Historical data coverage"
          />
        </div>
      </section>
      <section className="workflow panel">
        <div className="section-heading">
          <div className="inline-title">
            <Network size={19} />
            <h2>Machine learning workflow</h2>
          </div>
          <span className="soft-label">6 stages</span>
        </div>
        <div className="steps">
          {steps.map(([t, I, c], i) => (
            <div className="step" key={t}>
              <IconBox icon={I} color={c} />
              <span>{t}</span>
              {i < 5 && <ArrowRight size={17} className="step-arrow" />}
            </div>
          ))}
        </div>
      </section>
      <div className="two-col home-section">
        <Panel title="Problem statement" extra={<Target size={18} />}>
          <p>
            Develop a machine-learning-based rainfall prediction and weather
            pattern analysis system using historical weather data from selected
            Maharashtra locations, comparing regression, classification,
            ensemble learning and clustering techniques.
          </p>
          <p>
            Rainfall varies across places and seasons. Historical weather
            records help us identify relationships that can support experimental
            rainfall estimation.
          </p>
        </Panel>
        <Panel title="Why This Project Matters" extra={<Lightbulb size={18} />}>
          <p>
            An estimate in millimetres and a rain-or-no-rain decision answer
            different questions. Comparing them against held-out observations
            makes model performance easier to interpret.
          </p>
          <p>
            Grouping similar days adds context to the weather conditions behind
            each estimate.
          </p>
        </Panel>
      </div>
      <div className="two-col home-section">
        <Panel title="Project objectives">
          <ul className="check-list">
            {[
              "Collect and prepare historical weather data.",
              "Apply feature engineering.",
              "Train and compare regression techniques.",
              "Train classification models.",
              "Evaluate ensemble learning.",
              "Identify historical weather patterns using clustering.",
              "Provide an interactive rainfall prediction interface.",
            ].map((t) => (
              <li key={t}>
                <Check size={16} />
                {t}
              </li>
            ))}
          </ul>
        </Panel>
        <Panel title="Real-world applications">
          <div className="app-list">
            {(
              [
                ["Agriculture planning", Sprout],
                ["Rainfall trend analysis", ChartLine],
                ["Water resource research", Droplets],
                ["Environmental education", GraduationCap],
                ["Preliminary rainfall-related decision support", Compass],
              ] as const
            ).map(([t, I]) => (
              <div key={t}>
                <I size={17} />
                {t}
              </div>
            ))}
          </div>
        </Panel>
      </div>
      <div className="academic-note">
        <Info size={17} />
        <p>
          This experimental academic system supports learning and research. Use
          official meteorological services for forecasts and emergency warnings.
        </p>
      </div>
      {show && (
        <Modal title="Explore ML models" onClose={() => setShow(false)}>
          <div className="model-links">
            {models.map(([id, title, detail, I, c]) => (
              <a key={id} href={"#" + id} onClick={() => setShow(false)}>
                <IconBox icon={I} color={c} />
                <span>
                  <strong>{title}</strong>
                  <small>{detail}</small>
                </span>
              </a>
            ))}
          </div>
        </Modal>
      )}
    </>
  );
}
