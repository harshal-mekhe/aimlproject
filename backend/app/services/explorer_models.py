"""Fitted monthly model comparisons on the AquaSense direct-horizon feature set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from . import monthly_training as monthly

VERSION = "aquasense-monthly-model-explorer-v1"
CLASSES = ("Below normal", "Near normal", "Above normal")
CODES = np.arange(len(CLASSES))
ALGORITHMS = {
    "ridge": "Ridge regression",
    "extra_trees": "Extra Trees regressor",
    "knn": "Distance-weighted KNN (K = 21)",
    "logistic": "Multinomial logistic regression",
}
TIE_RULE = "Below the lower tercile = Below normal; above the upper tercile = Above normal; inclusive boundaries = Near normal. Equal terciles leave a single Near-normal boundary value."
BASELINE_RULE = "Predict the most frequent class among training-period totals for that city and calendar month, using its frozen terciles. Equal class counts favor Near normal if tied, then Below normal, then Above normal."


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _codes(actual, low, high):
    return np.where(actual < low, 0, np.where(actual > high, 2, 1)).astype(int)


def _training_labels(examples, rows):
    """Expanding terciles, from past totals only, for each historical modeling example."""
    lookup = {}
    for (city, month), group in rows.groupby(["city", rows.period.dt.month]):
        group = group.sort_values("period")
        values = group.rainfall_mm.to_numpy()
        dates = group.period.astype(int).to_numpy()
        prefixes = [
            np.quantile(values[: idx + 1], [1 / 3, 2 / 3]) for idx in range(len(values))
        ]
        lookup[city, month] = dates, np.asarray(prefixes)
    lower = np.empty(len(examples))
    upper = np.empty(len(examples))
    for (city, month), group in examples.groupby(["city", examples.target.dt.month]):
        dates, cutoffs = lookup[city, month]
        latest = dates.searchsorted(group.issue.astype(int).to_numpy(), side="left") - 1
        if (latest < 0).any():
            raise ValueError(
                "No observed training history before a label's issue month."
            )
        lower[group.index], upper[group.index] = cutoffs[latest].T
    return _codes(examples.actual_mm.to_numpy(), lower, upper)


def _class_references(rows, references):
    profiles = {}
    for (city, month), group in rows.groupby(["city", rows.period.dt.month]):
        ref = references[city, month]
        y = _codes(group.rainfall_mm, ref["tercile_low"], ref["tercile_high"])
        counts = np.bincount(y, minlength=3)
        mode = next(i for i in (1, 0, 2) if counts[i] == counts.max())
        profiles[city, month] = {"counts": counts.tolist(), "mode": mode}
    return profiles


def _classifier(method):
    pre = clone(monthly._estimators()["ridge"].named_steps["preprocess"])
    estimator = (
        KNeighborsClassifier(n_neighbors=21, weights="distance", n_jobs=1)
        if method == "knn"
        else LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    )
    return Pipeline([("preprocess", pre), ("model", estimator)])


def _classification_block(examples, rows, first, last):
    first, last = monthly._period(first), monthly._period(last)
    cutoff = first - 13
    available = rows[rows.period <= cutoff]
    train = examples[examples.target <= cutoff]
    test = examples[examples.target.between(first, last)].copy()
    references = monthly._climatologies(available)
    frequencies = _class_references(available, references)
    keys = list(zip(test.city, test.target.dt.month))
    test["climatology_mean_mm"] = [references[k]["mean"] for k in keys]
    test["climatology_median_mm"] = [references[k]["median"] for k in keys]
    test["low_mm"] = [references[k]["tercile_low"] for k in keys]
    test["high_mm"] = [references[k]["tercile_high"] for k in keys]
    test["truth"] = _codes(test.actual_mm, test.low_mm, test.high_mm)
    test["baseline"] = [frequencies[k]["mode"] for k in keys]
    # Retain explicit baseline probabilities for proper-score comparisons.
    frequencies_array = np.asarray(
        [frequencies[k]["counts"] for k in keys], dtype=float
    )
    frequencies_array /= frequencies_array.sum(axis=1, keepdims=True)
    for c in CODES:
        test[f"baseline_p{c}"] = frequencies_array[:, c]
    with threadpool_limits(limits=2):
        for name in ("knn", "logistic"):
            model = _classifier(name).fit(train[monthly.FEATURES], train.training_label)
            if not np.array_equal(model.classes_, CODES):
                raise ValueError(
                    "A temporal fit lacks one of the three rainfall categories."
                )
            proba = model.predict_proba(test[monthly.FEATURES])
            if not np.allclose(proba.sum(axis=1), 1) or (proba < 0).any():
                raise ValueError("Invalid classifier probabilities.")
            # Using fitted class order for argmax reproduces sklearn's predict tie semantics.
            test[name] = model.classes_[proba.argmax(axis=1)]
            for c in CODES:
                test[f"{name}_p{c}"] = proba[:, c]
    test["fit_cutoff"] = str(cutoff)
    test["block"] = f"{first} to {last}"
    cols = [
        "city",
        "issue",
        "target",
        "horizon",
        "actual_mm",
        "low_mm",
        "high_mm",
        "truth",
        "fit_cutoff",
        "block",
        "baseline",
        "knn",
        "logistic",
    ]
    return test[
        cols + [f"{m}_p{c}" for m in ("knn", "logistic", "baseline") for c in CODES]
    ]


def _class_metrics(frame, method):
    y = frame.truth.to_numpy(dtype=int)
    pred = frame[method].to_numpy(dtype=int)
    p = frame[[f"{method}_p{i}" for i in CODES]].to_numpy()
    conf = confusion_matrix(y, pred, labels=CODES)
    prec, rec, f1, support = precision_recall_fscore_support(
        y, pred, labels=CODES, zero_division=0
    )
    return {
        "n": len(frame),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(
            f1_score(y, pred, average="macro", labels=CODES, zero_division=0)
        ),
        "baseline_accuracy": float(accuracy_score(y, frame.baseline)),
        "baseline_macro_f1": float(
            f1_score(y, frame.baseline, labels=CODES, average="macro", zero_division=0)
        ),
        "log_loss": float(log_loss(y, p, labels=CODES)),
        "brier_multiclass": float(((p - np.eye(3)[y]) ** 2).sum(axis=1).mean()),
        "confusion_matrix": conf.tolist(),
        "class_frequency": [
            {
                "label": CLASSES[i],
                "actual": int(support[i]),
                "predicted": int(conf[:, i].sum()),
            }
            for i in CODES
        ],
        "per_class": [
            {
                "label": CLASSES[i],
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in CODES
        ],
    }


def _amount_metrics(frame, method):
    truth, pred, baseline = frame.actual_mm, frame[method], frame.seasonal_mean
    mae = float(mean_absolute_error(truth, pred))
    ref = float(mean_absolute_error(truth, baseline))
    mse = float(mean_squared_error(truth, pred))
    return {
        "n": len(frame),
        "mae_mm": mae,
        "mse_mm2": mse,
        "rmse_mm": float(np.sqrt(mse)),
        "r2": float(r2_score(truth, pred)),
        "bias_mm": float((pred - truth).mean()),
        "baseline_mae_mm": ref,
        "baseline_rmse_mm": float(np.sqrt(mean_squared_error(truth, baseline))),
        "skill_vs_mean": 1 - mae / ref if ref else None,
    }


def _scatter(frame, method):
    # One real observation per city/target at this lead, evenly spaced after sorting.
    ordered = frame.sort_values(["target", "city"])
    data = ordered.iloc[
        np.linspace(0, len(ordered) - 1, min(len(ordered), 72), dtype=int)
    ]
    return [
        {
            "city": row.city,
            "target_month": str(row.target),
            "actual_mm": float(row.actual_mm),
            "predicted_mm": float(getattr(row, method)),
        }
        for row in data.itertuples()
    ]


def _family_evidence(frame, method, classification=False):
    validation = frame[frame.split == "validation"]
    test = frame[frame.split == "untouched_test"]
    metrics = _class_metrics if classification else _amount_metrics
    by_lead = {}
    for lead in monthly.LEADS:
        held_out = test[test.horizon == lead]
        v = metrics(validation[validation.horizon == lead], method)
        t = metrics(held_out, method)
        by_lead[str(lead)] = {"validation": v, "test": t}
        if classification:
            by_lead[str(lead)].update(
                confusion_matrix=t["confusion_matrix"],
                class_frequency=t["class_frequency"],
            )
        else:
            by_lead[str(lead)]["scatter"] = _scatter(held_out, method)
    overall = {"validation": metrics(validation, method), "test": metrics(test, method)}
    return {
        "method": method,
        "algorithm": ALGORITHMS[method],
        "features": list(monthly.FEATURES),
        "overall": overall,
        "per_horizon": by_lead,
        "charts": (
            {
                "confusion_matrix": overall["test"]["confusion_matrix"],
                "class_frequency": overall["test"]["class_frequency"],
            }
            if classification
            else {
                "scatter": _scatter(test[test.horizon == 1], method),
                "scatter_horizon": 1,
            }
        ),
    }


def train_explorer(daily, outlook, outlook_report, amount_evidence):
    rows = monthly._monthly_frame(monthly.aggregate_daily(daily))
    coords = monthly._coordinates(rows)
    if (
        str(rows.period.max()) != outlook["trained_through"]
        or coords != outlook["coordinates"]
    ):
        raise ValueError("Monthly features do not match the fitted Part 4 dataset.")
    examples = monthly._examples(rows, coords).reset_index(drop=True)
    examples["training_label"] = _training_labels(examples, rows)
    validation = pd.concat(
        [
            _classification_block(examples, rows, *interval)
            for interval in monthly.VALIDATION
        ]
    )
    # Model selection is completed using the preceding temporal folds only.
    candidate_validation = {
        k: _class_metrics(validation, k) for k in ("knn", "logistic")
    }
    chosen = max(
        candidate_validation,
        key=lambda k: (
            candidate_validation[k]["macro_f1"],
            -candidate_validation[k]["log_loss"],
        ),
    )
    test = _classification_block(examples, rows, *monthly.TEST)
    if validation.target.max() >= test.issue.min():
        raise ValueError(
            "Classification selection observations overlap the final forecast origins."
        )
    validation["split"] = "validation"
    test["split"] = "untouched_test"
    evidence = pd.concat([validation, test], ignore_index=True)
    with threadpool_limits(limits=2):
        clf = _classifier(chosen).fit(
            examples[monthly.FEATURES], examples.training_label
        )
        ridge = monthly._fit(examples, {"ridge"})["ridge"]
    if "extra_trees" not in outlook["pipelines"]:
        raise ValueError(
            "The required previously fitted monthly Extra Trees artifact is unavailable."
        )
    # Verify that the previous numeric benchmark rows and new classifier cases are identical.
    keys = ["city", "issue", "target", "horizon", "split"]
    a = amount_evidence[keys + ["actual_mm"]].copy()
    b = evidence[keys + ["actual_mm"]].copy()
    for k in ("issue", "target"):
        a[k] = a[k].astype(str)
        b[k] = b[k].astype(str)
    joined = a.merge(b, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all() or not np.allclose(
        joined.actual_mm_x, joined.actual_mm_y
    ):
        raise ValueError("Monthly amount and class evaluation records differ.")
    training_ids = None
    if chosen == "knn":
        training_ids = examples[
            ["city", "issue", "target", "horizon", "training_label", "actual_mm"]
        ].copy()
        for k in ("issue", "target"):
            training_ids[k] = training_ids[k].astype(str)
    bundle = {
        "version": VERSION,
        "sklearn_version": sklearn.__version__,
        "trained_through": str(rows.period.max()),
        "feature_order": list(monthly.FEATURES),
        "ridge": ridge,
        "classifier": clf,
        "classifier_method": chosen,
        "class_order": list(CLASSES),
        "class_references": _class_references(rows, outlook["climatologies"]),
        "training_ids": training_ids,
    }
    families = {
        "regression": _family_evidence(amount_evidence, "ridge"),
        "ensemble": _family_evidence(amount_evidence, "extra_trees"),
        "classification": _family_evidence(evidence, chosen, True),
    }
    classifier_report = families["classification"]
    classifier_report.update(
        class_order=list(CLASSES),
        tie_rule=TIE_RULE,
        baseline_rule=BASELINE_RULE,
        selection_rule="Select the larger pooled validation macro-F1. Use lower validation log loss to break ties. Freeze the choice before evaluating 2025.",
        candidate_comparison={
            k: {
                "algorithm": ALGORITHMS[k],
                "validation": candidate_validation[k],
                "test": _class_metrics(test, k),
            }
            for k in candidate_validation
        },
        threshold_protocol="Create each historical training label using city-month totals observed through issue−1; freeze city-specific calendar-month terciles at each validation/test fit cutoff. The operational classifier uses terciles frozen at the final training month.",
        probability_interpretation="Uncalibrated fitted class scores. Evaluation reports held-out multiclass Brier score and log loss.",
    )
    return (
        bundle,
        {
            "version": VERSION,
            "outlook_version": outlook["version"],
            "trained_through": outlook["trained_through"],
            "sklearn_version": sklearn.__version__,
            "training_rows": len(examples),
            "locations": len(coords),
            "complete_months": len(rows),
            "time_unit": "calendar month",
            "test_range": outlook_report["test_range"],
            "folds": outlook_report["folds"],
            "families": families,
            "amount_model_policy": "Both monthly amount models learn a residual relative to the city-month seasonal median. Add the reference median, then floor the final amount at zero. Extra Trees is the saved monthly Part 4 benchmark.",
            "amount_evidence_source": "Out-of-time Part 4 predictions for these exact estimators and features. The CSV stores numeric predictions to nine significant figures.",
            "classifier_evidence_source": "New fits on disjoint temporal blocks and an untouched 2025 target-period evaluation.",
            "heldout_note": "The same observed city-month is evaluated at multiple leads; 3,456 test rows represent 288 distinct city-month outcomes.",
        },
        evidence,
    )


def load_explorer(model_directory, dataset_path):
    """Check the exact artifact lineage before loading the trusted local explorer bundle."""
    base = Path(model_directory)
    folder = base / "explorer"
    manifest = json.loads((folder / "model_version.json").read_text(encoding="utf-8"))
    if (
        manifest["version"] != VERSION
        or manifest["sklearn_version"] != sklearn.__version__
    ):
        raise ValueError("Monthly model explorer metadata/runtime version mismatch.")
    required = {"aquasense_monthly_explorer.pkl", "training_report.json"}
    for file in required:
        if sha256(folder / file) != manifest["files"][file]:
            raise ValueError(f"Explorer artifact checksum mismatch for {file}.")
    if sha256(dataset_path) != manifest["source_sha256"]:
        raise ValueError("Explorer training dataset checksum mismatch.")
    if (
        sha256(base / "outlook/aquasense_12_month_outlook.pkl")
        != manifest["outlook_sha256"]
    ):
        raise ValueError("Explorer and Part 4 monthly model checksums differ.")
    bundle = joblib.load(folder / "aquasense_monthly_explorer.pkl")
    report = json.loads((folder / "training_report.json").read_text(encoding="utf-8"))
    return bundle, report


def _terms(names, values, weights, key):
    result = [
        {
            "feature": str(name),
            "value": float(v),
            "coefficient": float(w),
            key: float(v * w),
        }
        for name, v, w in zip(names, values, weights)
    ]
    return sorted(result, key=lambda item: abs(item[key]), reverse=True)


def _explain_classifier(bundle, x, details):
    pipe = bundle["classifier"]
    proba = pipe.predict_proba(x)[0]
    result = {
        "label": CLASSES[int(pipe.classes_[proba.argmax()])],
        "class_order": list(CLASSES),
        "probabilities": {
            CLASSES[int(c)]: float(p) for c, p in zip(pipe.classes_, proba)
        },
        "method": bundle["classifier_method"],
        "algorithm": ALGORITHMS[bundle["classifier_method"]],
    }
    if not details:
        return result
    preprocess, model = pipe.steps[0][1], pipe.steps[-1][1]
    transformed = preprocess.transform(x)
    if bundle["classifier_method"] == "knn":
        distances, indices = model.kneighbors(transformed)
        neighbors = []
        for distance, idx in zip(distances[0], indices[0]):
            row = bundle["training_ids"].iloc[idx]
            neighbors.append(
                {
                    "city": str(row.city),
                    "issue_month": str(row.issue),
                    "target_month": str(row.target),
                    "horizon": int(row.horizon),
                    "label": CLASSES[int(row.training_label)],
                    "distance": float(distance),
                    "actual_mm": float(row.actual_mm),
                }
            )
        result["explanation"] = {
            "type": "neighbors",
            "neighbor_count": int(model.n_neighbors),
            "weighting": str(model.weights),
            "neighbors": neighbors,
        }
    else:
        names = preprocess.get_feature_names_out()
        logits = model.decision_function(transformed)[0]
        result["explanation"] = {
            "type": "logistic",
            "classes": [
                {
                    "label": CLASSES[int(c)],
                    "intercept": float(model.intercept_[i]),
                    "logit": float(logits[i]),
                    "contributions": _terms(
                        names, transformed[0], model.coef_[i], "contribution"
                    ),
                }
                for i, c in enumerate(model.classes_)
            ],
        }
    return result


def explain_month(
    bundle,
    outlook_bundle,
    monthly_history,
    city,
    issue_month,
    lead,
    *,
    include_details=True,
):
    """Run three models on identical, actually observed historical monthly inputs."""
    if type(lead) is not int or lead not in monthly.LEADS:
        raise ValueError("Monthly forecast lead must be an integer from 1 to 12.")
    issue = monthly._period(issue_month)
    if issue <= monthly._period(bundle["trained_through"]):
        raise ValueError(
            "Use an issue month after training ended; historical skill is in the held-out evaluation."
        )
    if city not in outlook_bundle["coordinates"]:
        raise ValueError("Unsupported city for monthly models.")
    history = monthly._monthly_frame(monthly_history)
    history = history[(history.city == city) & (history.period < issue)]
    past = dict(zip(history.period, history.rainfall_mm))
    target = issue + lead
    ref = outlook_bundle["climatologies"][city, target.month]
    features = monthly._features(
        city, outlook_bundle["coordinates"][city], issue, lead, past, ref
    )
    x = pd.DataFrame([features], columns=bundle["feature_order"])
    ridge = bundle["ridge"]
    forest = outlook_bundle["pipelines"]["extra_trees"]
    with threadpool_limits(limits=2):
        regression_raw = ref["median"] + float(ridge.predict(x)[0])
        ensemble_raw = ref["median"] + float(forest.predict(x)[0])
        classification = _explain_classifier(bundle, x, include_details)
    freq = bundle["class_references"][city, target.month]
    classification["thresholds"] = {
        "lower_mm": ref["tercile_low"],
        "upper_mm": ref["tercile_high"],
        "tied": ref["tercile_low"] == ref["tercile_high"],
        "tie_rule": TIE_RULE,
    }
    classification["historical_frequency"] = {
        CLASSES[i]: float(count / sum(freq["counts"]))
        for i, count in enumerate(freq["counts"])
    }
    classification["baseline_label"] = CLASSES[freq["mode"]]
    regression = {
        "algorithm": ALGORITHMS["ridge"],
        "raw_mm": regression_raw,
        "rainfall_mm": max(0.0, regression_raw),
    }
    ensemble = {
        "algorithm": ALGORITHMS["extra_trees"],
        "raw_mm": ensemble_raw,
        "rainfall_mm": max(0.0, ensemble_raw),
    }
    if include_details:
        pre, estimator = ridge.steps[0][1], ridge.steps[-1][1]
        names, values = pre.get_feature_names_out(), pre.transform(x)[0]
        regression.update(
            baseline_mm=ref["median"],
            intercept_mm=float(estimator.intercept_),
            alpha=float(estimator.alpha),
            contributions=_terms(names, values, estimator.coef_, "contribution_mm"),
        )
        tree_pre, trees = forest.steps[0][1], forest.steps[-1][1]
        transformed = tree_pre.transform(x)
        names = tree_pre.get_feature_names_out()
        estimates = [
            float(ref["median"] + tree.predict(transformed)[0])
            for tree in trees.estimators_
        ]
        importance = sorted(
            [
                {"feature": str(n), "importance": float(v)}
                for n, v in zip(names, trees.feature_importances_)
            ],
            key=lambda pair: pair["importance"],
            reverse=True,
        )
        ensemble.update(
            tree_count=len(estimates),
            tree_outputs_mm=estimates,
            feature_importance=importance,
            baseline_mm=ref["median"],
            tree_std_mm=float(np.std(estimates)),
            aggregation="Each tree estimates a residual. Add the historical median to each tree for display, average the raw amounts, then floor the ensemble result at zero.",
        )
    return {
        "city": city,
        "issue_month": str(issue),
        "horizon": lead,
        "target_month": str(target),
        "observation_cutoff": str(issue - 1),
        "features": features,
        "reference": dict(ref),
        "regression": regression,
        "classification": classification,
        "ensemble": ensemble,
    }
