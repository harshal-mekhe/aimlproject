import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .dataset_service import TARGETS

MODELS = {
    "regression": (
        "aquasense_next_day_regression.pkl",
        "Polynomial Ridge Regression",
        Ridge,
    ),
    "classification": (
        "aquasense_next_day_classification.pkl",
        "K-Nearest Neighbors, K = 21",
        KNeighborsClassifier,
    ),
    "ensemble": (
        "aquasense_next_day_ensemble.pkl",
        "Extra Trees Regressor",
        ExtraTreesRegressor,
    ),
    "clustering": (
        "aquasense_weather_clustering.pkl",
        "K-Means with 2 clusters",
        KMeans,
    ),
}


def read_features(schema):
    if "features" in schema and isinstance(schema["features"], list):
        return schema["features"]
    if "feature_numeric" in schema:
        return schema["feature_numeric"] + schema.get("feature_categorical", [])
    raise ValueError(
        "Unrecognized model-specific feature schema. Supply the original feature list."
    )


class ModelService:
    def __init__(self, directory, dataset):
        self.directory = Path(directory)
        self.pipelines, self.features, self.imputed, self.errors, self.labels = (
            {},
            {},
            {},
            {},
            {},
        )
        self.schemas, self.reports, self.label_source = {}, {}, None
        for kind, (filename, _, expected) in MODELS.items():
            try:
                if sklearn.__version__ != "1.8.0":
                    raise ValueError("This model set requires scikit-learn 1.8.0.")
                folder = self.directory / kind
                path = folder / filename
                if not path.is_file():
                    raise ValueError(f"Model file unavailable: {kind}/{filename}")
                # Fixed administrator-controlled paths only. No upload or request value selects a pickle.
                with warnings.catch_warnings():
                    warnings.simplefilter("error", InconsistentVersionWarning)
                    pipe = joblib.load(path)
                if not isinstance(pipe, Pipeline) or not isinstance(pipe[-1], expected):
                    raise ValueError(
                        "Artifact does not contain the expected fitted pipeline."
                    )
                if kind == "classification" and (
                    pipe[-1].n_neighbors != 21 or set(pipe.classes_) != {0, 1}
                ):
                    raise ValueError(
                        "Classifier must contain K=21 and fitted labels 0 and 1."
                    )
                if kind == "clustering" and pipe[-1].n_clusters != 2:
                    raise ValueError("Expected a two-cluster fitted pipeline.")
                names = list(map(str, pipe.feature_names_in_))
                if (
                    len(names) != len(set(names))
                    or set(names) & TARGETS
                    or "target_date" in names
                ):
                    raise ValueError(
                        "Duplicate inputs or future outcome in fitted input features."
                    )
                if dataset is None:
                    raise ValueError(
                        "Dataset unavailable for feature validation and smoke prediction."
                    )
                if set(names) - set(dataset.df):
                    raise ValueError(
                        "Missing required columns: "
                        + ", ".join(sorted(set(names) - set(dataset.df)))
                    )
                schema_path = folder / "feature_schema.json"
                if schema_path.exists():
                    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
                    if names != read_features(schema):
                        raise ValueError(
                            "Model-specific schema conflicts with fitted input order."
                        )
                    self.schemas[kind] = "Model-specific schema and fitted pipeline"
                elif kind != "clustering" and dataset.training_schema:
                    if names != read_features(dataset.training_schema):
                        raise ValueError(
                            "Shared supervised schema conflicts with fitted input order."
                        )
                    self.schemas[kind] = "Shared supervised schema and fitted pipeline"
                else:
                    self.schemas[kind] = "Fitted pipeline feature_names_in_"
                if kind == "clustering":
                    scaler = pipe[0].named_steps["scale"]
                    centers = scaler.inverse_transform(pipe[-1].cluster_centers_)
                    rainfall = centers[:, names.index("rainfall_mm")]
                    if not np.isfinite(rainfall).all() or rainfall[0] == rainfall[1]:
                        raise ValueError(
                            "Fitted centroids cannot identify drier and wetter conditions."
                        )
                    order = np.argsort(rainfall)
                    self.labels = {
                        str(int(order[0])): "Drier conditions",
                        str(int(order[1])): "Wetter conditions",
                    }
                    self.label_source = (
                        "Fitted cluster centroids in original rainfall units (mm)"
                    )
                    self.centroid_rainfall = {
                        str(i): float(v) for i, v in enumerate(rainfall)
                    }
                imputed = set()
                pre = pipe[0]
                if isinstance(pre, Pipeline) and isinstance(pre[0], SimpleImputer):
                    imputed.update(names)
                for _, transformer, columns in getattr(pre, "transformers_", []):
                    if isinstance(transformer, Pipeline) and isinstance(
                        transformer[0], SimpleImputer
                    ):
                        imputed.update(columns)
                self.features[kind], self.imputed[kind] = names, imputed
                row = dataset.df.dropna(subset=names).iloc[:1]
                if row.empty:
                    raise ValueError("No complete observation for smoke verification.")
                result = pipe.predict(self.frame(kind, row))
                if not np.isfinite(result).all():
                    raise ValueError("Nonfinite smoke prediction.")
                self.pipelines[kind] = pipe
            except Exception as exc:
                self.errors[kind] = str(exc)

    def frame(self, kind, rows):
        names = self.features[kind]
        missing = set(names).difference(rows)
        if missing:
            raise ValueError("Missing required features: " + ", ".join(sorted(missing)))
        frame = rows.loc[:, names].copy()
        for name in names:
            if name != "city":
                frame[name] = pd.to_numeric(frame[name], errors="raise").astype(float)
                if np.isinf(frame[name]).any():
                    raise ValueError("Invalid infinite measurement: " + name)
            if frame[name].isna().any() and name not in self.imputed[kind]:
                raise ValueError("Required feature unavailable: " + name)
        return frame

    def availability(self):
        return {k: k in self.pipelines for k in MODELS}

    def report(self, dataset):
        from .evaluation import evaluate

        for kind, model in self.pipelines.items():
            try:
                result = evaluate(kind, model, dataset.df, self.labels)
            except (ValueError, KeyError) as exc:
                result = {
                    "metrics": {},
                    "charts": {},
                    "comparison": [],
                    "evaluation_set": "Evaluation unavailable",
                    "evaluation_error": str(exc),
                }
            result.update(
                selected_model=MODELS[kind][1],
                features=self.features[kind],
                feature_schema_source=self.schemas[kind],
                sklearn_version=sklearn.__version__,
            )
            if kind == "clustering":
                result.update(
                    cluster_labels=self.labels,
                    label_source=self.label_source,
                    centroid_rainfall_mm=self.centroid_rainfall,
                )
            original = self.directory / kind / "training_report.json"
            if original.exists():
                try:
                    supplied = json.loads(original.read_text(encoding="utf-8-sig"))
                except (ValueError, OSError):
                    supplied = {}
                if not isinstance(supplied, dict):
                    supplied = {}
                metrics = supplied.get("metrics", {})
                if (
                    metrics
                    and isinstance(metrics, dict)
                    and all(
                        isinstance(v, (float, int)) and np.isfinite(v)
                        for v in metrics.values()
                    )
                ):
                    result["recomputed_metrics"] = result["metrics"]
                    result["metrics"] = metrics
                    result["evaluation_set"] = supplied.get(
                        "evaluation_set", "Original training report"
                    )
                    result["metric_source"] = "Original training report"
                    if supplied.get("comparison"):
                        result["comparison"] = supplied["comparison"]
                    diffs = [
                        f"{k}: report {v:.4g}, reevaluation {result['recomputed_metrics'][k]:.4g}"
                        for k, v in metrics.items()
                        if k in result["recomputed_metrics"]
                        and abs(v - result["recomputed_metrics"][k]) > 0.0005
                    ]
                    result["report_note"] = "Original report read. " + (
                        "Differences: " + ", ".join(diffs)
                        if diffs
                        else "Comparable scores agree within 0.0005."
                    )
                else:
                    result["report_note"] = (
                        "Original report present with an unrecognized metric format. Showing independently measured scores."
                    )
            else:
                result["report_note"] = (
                    "Original training report unavailable. Scores were recomputed from the supplied fitted pipeline and observations."
                )
            if "evaluation_error" in result:
                result["report_note"] += (
                    " Independent evaluation unavailable: " + result["evaluation_error"]
                )
            self.reports[kind] = result
        return self.reports
