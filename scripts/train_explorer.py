"""Fit and verify the monthly explorer models against the Part 4 artifact lineage."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.explorer_models import (
    CLASSES,
    VERSION,
    _codes,
    explain_month,
    sha256,
    train_explorer,
)
from backend.app.services.monthly_training import aggregate_daily


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def verify(bundle, restored, outlook, monthly, report, evidence):
    if _codes(np.array([0, 1, 2]), 1, 1).tolist() != [0, 1, 2]:
        raise AssertionError("Failed tied class-threshold behavior.")
    training_cut = pd.Period(bundle["trained_through"], freq="M")
    issue = str(training_cut + 1)
    city = "Pune" if "Pune" in outlook["coordinates"] else min(outlook["coordinates"])
    valid = []
    for lead in range(1, 13):
        result = explain_month(bundle, outlook, monthly, city, issue, lead)
        assert result == explain_month(restored, outlook, monthly, city, issue, lead)
        r, c, e = result["regression"], result["classification"], result["ensemble"]
        assert np.isclose(
            r["raw_mm"],
            r["baseline_mm"]
            + r["intercept_mm"]
            + sum(t["contribution_mm"] for t in r["contributions"]),
        )
        assert np.isclose(e["raw_mm"], np.mean(e["tree_outputs_mm"]))
        assert np.isclose(sum(t["importance"] for t in e["feature_importance"]), 1)
        assert all(v >= 0 for v in c["probabilities"].values()) and np.isclose(
            sum(c["probabilities"].values()), 1
        )
        assert c["label"] in CLASSES and c["label"] == max(
            c["probabilities"], key=c["probabilities"].get
        )
        exp = c["explanation"]
        if exp["type"] == "logistic":
            logits = np.asarray([t["logit"] for t in exp["classes"]])
            for t in exp["classes"]:
                assert np.isclose(
                    t["logit"],
                    t["intercept"] + sum(v["contribution"] for v in t["contributions"]),
                )
            scores = np.exp(logits - logits.max())
            assert np.allclose(
                scores / scores.sum(), [c["probabilities"][k] for k in CLASSES]
            )
        else:
            d = np.array([row["distance"] for row in exp["neighbors"]])
            weights = (d == 0).astype(float) if (d == 0).any() else 1 / d
            labels = [row["label"] for row in exp["neighbors"]]
            for label in CLASSES:
                assert np.isclose(
                    weights[np.array(labels) == label].sum() / weights.sum(),
                    c["probabilities"][label],
                )
        valid.append(result["target_month"])
    gap = monthly.loc[
        ~(monthly.city.eq(city) & monthly.month.eq(str(training_cut - 3)))
    ]
    try:
        explain_month(restored, outlook, gap, city, issue, 1)
    except ValueError as exc:
        assert "gap" in str(exc).lower()
    else:
        raise AssertionError("Fit-based explanation accepted incomplete history.")
    # Verify frozen terciles against original city-month totals for every validation and test row.
    for block, frame in evidence.groupby("block"):
        through = frame.fit_cutoff.iloc[0]
        fit = monthly[monthly.month <= through]
        thresholds = (
            fit.groupby(["city", fit.month.str[-2:].astype(int)])
            .rainfall_mm.quantile([1 / 3, 2 / 3])
            .unstack()
        )
        lows, highs = zip(
            *(
                thresholds.loc[(c, m)].tolist()
                for c, m in zip(frame.city, frame.target.dt.month)
            )
        )
        assert np.allclose(frame.low_mm, lows) and np.allclose(frame.high_mm, highs)
        assert np.array_equal(
            _codes(frame.actual_mm, np.asarray(lows), np.asarray(highs)), frame.truth
        )
        assert pd.Period(through, freq="M") < frame.issue.min()
    test = report["families"]["classification"]["overall"]["test"]
    conf = np.asarray(test["confusion_matrix"])
    assert int(conf.sum()) == test["n"] and np.isclose(
        np.trace(conf) / conf.sum(), test["accuracy"]
    )
    return {
        "reload_same_all_12_leads": True,
        "tercile_ties_verified": True,
        "missing_month_rejected": True,
        "fold_terciles_independently_verified": True,
        "confusion_matrix_reconciled": True,
        "ridge_equation_reconciled": True,
        "tree_mean_reconciled": True,
        "probabilities_reconstructed": True,
        "issue_month": issue,
        "city": city,
        "target_months": valid,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(os.getenv("AQUASENSE_DATA_DIR", ROOT / "backend/data"))
        / "aquasense_master_daily.csv",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.getenv("AQUASENSE_MODEL_DIR", ROOT / "backend/trained_models")),
    )
    args = parser.parse_args()
    base = args.model_dir / "outlook"
    path = base / "aquasense_12_month_outlook.pkl"
    prior = json.loads((base / "model_version.json").read_text(encoding="utf-8"))
    if (
        sha256(args.csv) != prior["source_sha256"]
        or sha256(path) != prior["artifact_sha256"]
    ):
        raise ValueError(
            "Training source does not match the saved monthly outlook lineage."
        )
    if prior["sklearn_version"] != sklearn.__version__:
        raise ValueError(
            "Use the same scikit-learn runtime as the saved monthly outlook."
        )
    outlook = joblib.load(path)
    old_report = json.loads((base / "training_report.json").read_text(encoding="utf-8"))
    amount = pd.read_csv(base / "backtest_results.csv")
    daily = pd.read_csv(args.csv)
    bundle, report, evidence = train_explorer(daily, outlook, old_report, amount)
    out = args.model_dir / "explorer"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)
        artifact = stage / "aquasense_monthly_explorer.pkl"
        joblib.dump(bundle, artifact, compress=3)
        report["verification"] = verify(
            bundle,
            joblib.load(artifact),
            outlook,
            aggregate_daily(daily),
            report,
            evidence,
        )
        write_json(stage / "training_report.json", report)
        evidence.to_csv(
            stage / "classification_backtest.csv", index=False, float_format="%.12g"
        )
        write_json(
            stage / "feature_schema.json",
            {
                "features": bundle["feature_order"],
                "class_order": CLASSES,
                "target": "City-specific below-, near- or above-normal total for the target calendar month.",
                "class_thresholds": report["families"]["classification"][
                    "threshold_protocol"
                ],
                "input_cutoff": "Previous completed calendar month. All 12 consecutive prior months required.",
            },
        )
        write_json(
            stage / "model_version.json",
            {
                "version": VERSION,
                "sklearn_version": sklearn.__version__,
                "source_sha256": prior["source_sha256"],
                "outlook_sha256": sha256(path),
                "outlook_backtest_sha256": sha256(base / "backtest_results.csv"),
                "files": {p.name: sha256(p) for p in stage.iterdir()},
            },
        )
        for p in stage.iterdir():
            os.replace(p, out / p.name)
    m = report["families"]["classification"]
    print(
        json.dumps(
            {
                "selected": m["method"],
                "validation": {
                    k: r["validation"]["macro_f1"]
                    for k, r in m["candidate_comparison"].items()
                },
                "test": m["overall"]["test"],
                "verification": report["verification"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
