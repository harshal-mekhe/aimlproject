"""Evaluate existing fitted artifacts on real records. No model is trained here."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    silhouette_score,
)
from threadpoolctl import threadpool_limits


# The project brief gives rounded historical references, not report evidence.
# Values below are used exclusively for discrepancy checks.
REFERENCES = {
    "regression": {"mae": (3.18, 2), "rmse": (7.13, 2), "r2": (0.427, 3)},
    "classification": {
        "accuracy": (0.8799, 4),
        "macro_f1": (0.869, 3),
        "rain_recall": (0.8552, 4),
    },
    "ensemble": {"mae": (3.02, 2), "rmse": (7.01, 2), "r2": (0.445, 3)},
    "clustering": {"silhouette": (0.367, 3), "davies_bouldin": (1.119, 3)},
}


def _sample(df, size):
    """Systematically sample an ordered frame with the first and last row included."""
    return df.iloc[np.linspace(0, len(df) - 1, min(len(df), size), dtype=int)]


def _features(pipeline, rows):
    names = list(pipeline.feature_names_in_)
    if set(names) & {"next_day_rainfall_mm", "next_day_rain_flag", "target_date"}:
        raise ValueError("A fitted pipeline requests a future outcome or target date.")
    return rows.loc[:, names]


def _rainfall(result, rows, prediction):
    truth = rows.next_day_rainfall_mm.to_numpy(dtype=float)
    pred = np.maximum(0.0, prediction)
    result["metrics"] = {
        "mae": float(mean_absolute_error(truth, pred)),
        "mse": float(mean_squared_error(truth, pred)),
        "rmse": float(root_mean_squared_error(truth, pred)),
        "r2": float(r2_score(truth, pred)),
    }
    result["provenance"]["rainfall_policy"] = (
        "Evaluate the displayed rainfall amount after flooring negative raw estimates at zero."
    )
    result["provenance"]["raw_negative_estimates"] = int(
        np.count_nonzero(prediction < 0)
    )
    measured = rows[["city", "target_date"]].assign(actual=truth, predicted=pred)
    chart_city = "Pune" if "Pune" in rows.city.values else sorted(rows.city.unique())[0]
    city = measured[measured.city == chart_city].sort_values("target_date")
    result["charts"]["actual_predicted"] = {
        "points": [
            {
                "name": str(row.target_date)[:10],
                "value": float(row.actual),
                "series": float(row.predicted),
            }
            for row in city.itertuples()
        ],
        "valueLabel": "Actual rainfall",
        "seriesLabel": "Predicted rainfall",
        "xLabel": f"{chart_city} · 2025 target dates",
        "yLabel": "Rainfall (mm)",
    }
    sample = _sample(measured.sort_values(["city", "target_date"]), 384)
    result["charts"]["residuals"] = {
        "points": [
            {
                "name": f"{r.city} · {str(r.target_date)[:10]}",
                "x": float(r.predicted),
                "value": float(r.actual - r.predicted),
            }
            for r in sample.itertuples()
        ],
        "xLabel": "Predicted rainfall (mm)",
        "yLabel": "Actual minus predicted (mm)",
        "valueLabel": "Residual",
    }


def _classification(result, rows, prediction):
    truth = rows.next_day_rain_flag.to_numpy(dtype=int)
    result["metrics"] = {
        "accuracy": float(accuracy_score(truth, prediction)),
        "macro_f1": float(
            f1_score(truth, prediction, average="macro", labels=[0, 1], zero_division=0)
        ),
        "rain_recall": float(
            recall_score(truth, prediction, pos_label=1, zero_division=0)
        ),
        "rain_precision": float(
            precision_score(truth, prediction, pos_label=1, zero_division=0)
        ),
    }
    result["confusion_matrix"] = confusion_matrix(
        truth, prediction, labels=[0, 1]
    ).tolist()
    for metric, title in (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")):
        result["charts"][metric] = {
            "points": [
                {"name": result["selected_model"], "value": result["metrics"][metric]}
            ],
            "valueLabel": title,
            "yLabel": f"{title} (0–1)",
        }


def _importance(result, pipeline):
    estimator = pipeline[-1]
    if not hasattr(estimator, "feature_importances_"):
        return
    names = pipeline[:-1].get_feature_names_out()
    values = estimator.feature_importances_
    if len(names) != len(values):
        raise ValueError(
            "Transformed feature names do not match fitted feature importances."
        )
    ranked = sorted(zip(names, values), key=lambda pair: -pair[1])
    result["charts"]["feature_importance"] = {
        "points": [{"name": str(k), "value": float(v)} for k, v in ranked],
        "xLabel": "Transformed feature",
        "yLabel": "Normalized impurity importance",
    }


def _clusters(result, pipeline, df, labels):
    x = _features(pipeline, df)
    groups = np.asarray(pipeline.predict(x), dtype=int)
    ids = sorted(int(i) for i in np.unique(groups))
    names = {i: str(labels.get(str(i), labels.get(i, f"Cluster {i}"))) for i in ids}
    result["cluster_labels"] = {str(i): names[i] for i in ids}
    counts = pd.crosstab(df.city.to_numpy(), groups)
    a, b = ids
    result["charts"]["distribution"] = {
        "points": [{"name": names[i], "value": int(sum(groups == i))} for i in ids],
        "valueLabel": "Observations",
        "xLabel": "All historical observations",
    }
    result["charts"]["city_distribution"] = {
        "points": [
            {
                "name": str(c),
                "value": int(counts.at[c, a]),
                "series": int(counts.at[c, b]),
            }
            for c in counts.index
        ],
        "valueLabel": names[a],
        "seriesLabel": names[b],
        "yLabel": "Observation count",
    }
    transformed = np.asarray(pipeline[:-1].transform(x), dtype=float)
    means = {i: transformed[groups == i].mean(axis=0) for i in ids}
    result["charts"]["characteristics"] = {
        "points": [
            {
                "name": str(name),
                "value": float(means[a][j]),
                "series": float(means[b][j]),
            }
            for j, name in enumerate(x.columns)
        ],
        "valueLabel": names[a],
        "seriesLabel": names[b],
        "yLabel": "Mean in fitted standardized feature space · all historical observations",
    }
    profiles = x.assign(cluster_id=groups).groupby("cluster_id").mean()
    result["cluster_profiles"] = {
        str(i): {k: float(v) for k, v in profiles.loc[i].items() if pd.notna(v)}
        for i in ids
    }

    # The supplied two-centroid model was fitted on observation dates before 2025.
    # Original scorer sample indices were not supplied. Recompute on an explicit sample.
    ordered = df[["city", "date"]].assign(position=np.arange(len(df)))
    training = ordered.loc[ordered.date < "2025-01-01"].sort_values(["city", "date"])
    sample = _sample(training, 2048)
    if len(sample) < 3:
        raise ValueError(
            "Too few pre-2025 observations for sampled clustering evaluation."
        )
    positions = sample.position.to_numpy()
    z = transformed[positions]
    assignments = groups[positions]
    result["evaluation_set"] = f"{len(z):,} sampled pre-2025 observations"
    result["metrics"] = {
        "silhouette": float(silhouette_score(z, assignments)),
        "davies_bouldin": float(davies_bouldin_score(z, assignments)),
    }
    result["provenance"].update(
        sample_size=len(z),
        population_size=len(training),
        selection="Equally spaced rows after ordering pre-2025 observations by city and date.",
        comparability="The original evaluation sample is unknown; clustering scores are sample-dependent.",
    )
    centered = z - z.mean(axis=0)
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    coordinates = centered @ basis[:2].T
    points = [
        {
            "name": f"{row.city} · {str(row.date)[:10]}",
            "x": float(xy[0]),
            "value": float(xy[1]),
            "group": names[group],
        }
        for row, xy, group in zip(sample.itertuples(), coordinates, assignments)
    ]
    result["charts"]["pca"] = {
        "points": points,
        "xLabel": "PC1 of standardized sample",
        "yLabel": "PC2",
    }


def evaluate(kind, pipeline, df, labels=None):
    """Return JSON-serializable evidence computed with this fitted pipeline."""
    selected = {
        "regression": "Polynomial Ridge Regression",
        "classification": "K-Nearest Neighbors",
        "ensemble": "Extra Trees Regressor",
        "clustering": "K-Means",
    }[kind]
    if kind == "classification":
        selected += f" (K = {pipeline[-1].n_neighbors})"
    if kind == "clustering":
        selected += f" with {pipeline[-1].n_clusters} clusters"
    result = {
        "selected_model": selected,
        "charts": {},
        "comparison": [],
        "provenance": {
            "source": "Recomputed from the supplied fitted pipeline and actual master records."
        },
    }
    # Bound native numerical parallelism on Windows laptops and shared deployments.
    with threadpool_limits(limits=2):
        if kind == "clustering":
            _clusters(result, pipeline, df, labels or {})
        else:
            target = (
                "next_day_rain_flag"
                if kind == "classification"
                else "next_day_rainfall_mm"
            )
            test = df.loc[
                df.target_date.between("2025-01-01", "2025-12-31") & df[target].notna()
            ]
            if test.empty:
                raise ValueError("No 2025 target dates with known outcomes were found.")
            prediction = np.asarray(pipeline.predict(_features(pipeline, test)))
            if not np.isfinite(prediction).all():
                raise ValueError(
                    "The fitted pipeline produced a non-finite output during evaluation."
                )
            result["evaluation_set"] = f"2025 target dates · {len(test):,} city-days"
            result["provenance"]["observations"] = len(test)
            if kind == "classification":
                _classification(result, test, prediction)
            else:
                _rainfall(result, test, prediction)
                if kind == "ensemble":
                    _importance(result, pipeline)
    result["comparison"].append({"name": selected, "metrics": dict(result["metrics"])})
    differences = []
    for key, (reference, decimals) in REFERENCES[kind].items():
        actual = result["metrics"][key]
        if abs(actual - reference) > 0.5 * 10**-decimals:
            differences.append(
                {"metric": key, "brief_reference": reference, "recomputed": actual}
            )
    result["provenance"]["reference_differences"] = differences
    return result
