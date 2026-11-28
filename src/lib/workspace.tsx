import {
  createContext,
  useContext,
  useState,
  useEffect,
  type ReactNode,
} from "react";
import { api, configured } from "./api";
import { parseDataset, validateSchema } from "./dataset";
import type {
  Dataset,
  TrainingReport,
  BackendStatus,
  FeatureSchema,
} from "./types";
interface State {
  data: Dataset | null;
  setData: (d: Dataset | null) => void;
  report: TrainingReport;
  status: BackendStatus | null;
  schema: FeatureSchema | null;
  loading: boolean;
  error: string;
  retry: () => void;
}
const Context = createContext<State | null>(null);
export const useWorkspace = () => useContext(Context)!;
export function Workspace({ children }: { children: ReactNode }) {
  const [data, setData] = useState<Dataset | null>(null),
    [report, setReport] = useState<TrainingReport>({}),
    [status, setStatus] = useState<BackendStatus | null>(null),
    [schema, setSchema] = useState<FeatureSchema | null>(null),
    [loading, setLoading] = useState(configured),
    [error, setError] = useState(""),
    [revision, setRevision] = useState(0);
  useEffect(() => {
    let active = true;
    async function connect() {
      if (!configured) return;
      setLoading(true);
      setError("");
      const [health, metadata, fields] = await Promise.allSettled([
        api.status(),
        api.report(),
        api.schema().then(validateSchema),
      ]);
      if (!active) return;
      setStatus(health.status === "fulfilled" ? health.value : null);
      setReport(metadata.status === "fulfilled" ? metadata.value : {});
      const s = fields.status === "fulfilled" ? fields.value : null;
      setSchema(s);
      try {
        if (health.status === "rejected")
          throw Error(
            "Backend unavailable. Check the API connection and retry.",
          );
        if (!health.value.dataset_available && health.value.dataset_error)
          throw Error(health.value.dataset_error);
        if (health.value.dataset_available) {
          const [csv, verified] = await Promise.all([api.csv(), api.summary()]);
          const imported = parseDataset(
            csv,
            s,
            "aquasense_master_daily.csv",
            health.value.delivery === "archive" ? "archive" : "api",
          );
          if (
            verified.records !== imported.summary.records ||
            verified.columns !== imported.summary.columns ||
            verified.missing !== imported.summary.missing ||
            verified.locations !== imported.summary.locations
          )
            throw Error(
              "CSV and dataset summary disagree. Check the connected dataset and column schema.",
            );
          imported.summary = { ...imported.summary, ...verified };
          if (active) setData(imported);
        } else setData((old) => (old?.origin === "local" ? old : null));
      } catch (e) {
        if (active) {
          setData((old) => (old?.origin === "local" ? old : null));
          setError((e as Error).message);
        }
      } finally {
        if (active) setLoading(false);
      }
    }
    void connect();
    return () => {
      active = false;
    };
  }, [revision]);
  return (
    <Context.Provider
      value={{
        data,
        setData,
        report,
        status,
        schema,
        loading,
        error,
        retry: () => setRevision((n) => n + 1),
      }}
    >
      {children}
    </Context.Provider>
  );
}
