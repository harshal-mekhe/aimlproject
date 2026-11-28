"""Train and verify the direct monthly outlook; run from the repository root."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.services.monthly_training import (
    FEATURES,
    NUMERIC,
    VERSION,
    aggregate_daily,
    predict_outlook,
    train_monthly_outlook,
)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def verify_aggregation(daily):
    """Validate calendar coverage against actual dates, including a leap February."""
    city = daily.city.iloc[0]
    feb = daily[daily.city.eq(city) & daily.date.astype(str).str.startswith("2024-02")]
    monthly = aggregate_daily(feb)
    assert len(monthly) == 1 and monthly.days.iloc[0] == 29
    assert np.isclose(monthly.rainfall_mm.iloc[0], feb.rainfall_mm.sum())
    assert aggregate_daily(feb.iloc[:-1]).empty
    missing = feb.copy()
    missing.loc[missing.index[-1], "rainfall_mm"] = np.nan
    assert aggregate_daily(missing).empty
    try:
        aggregate_daily(pd.concat([feb, feb.tail(1)]))
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("Duplicate daily observations were counted.")


def verify(bundle, loaded, monthly, report, evidence):
    city = (
        "Pune" if "Pune" in bundle["coordinates"] else sorted(bundle["coordinates"])[0]
    )
    issue = pd.Period(bundle["trained_through"], freq="M") + 1
    live = predict_outlook(bundle, monthly, city, str(issue))
    assert live == predict_outlook(loaded, monthly, city, str(issue))
    assert len(live) == 12 and live[0]["target_month"] == str(issue + 1)
    assert all(row["history_complete"] for row in live)
    # Adding actual-looking future data must not change any feature or result.
    future = monthly[monthly.city.eq(city)].tail(1).copy()
    future["month"] = str(issue + 1)
    future["days"] = (issue + 1).days_in_month
    future["rainfall_mm"] = 100001.0
    assert (
        predict_outlook(loaded, pd.concat([monthly, future]), city, str(issue)) == live
    )
    gap = monthly.loc[~(monthly.city.eq(city) & monthly.month.eq(str(issue - 6)))]
    missing = predict_outlook(loaded, gap, city, str(issue))
    assert all(
        not row["history_complete"] and row["fallback_reason"] for row in missing
    )
    assert all(row["method"] in ("seasonal_mean", "seasonal_median") for row in missing)
    stale = predict_outlook(loaded, monthly, city, str(issue + 7))
    assert all(row["fallback_reason"] for row in stale)
    for row in live + stale:
        assert (
            0 <= row["reference_low_mm"] <= row["median_mm"] <= row["reference_high_mm"]
        )
    for fold in report["folds"]:
        assert fold["fit_through"] < fold["first_issue"]
        training = monthly[monthly.month <= fold["fit_through"]]
        seasonal = training.groupby(
            ["city", training.month.str[-2:].astype(int)]
        ).rainfall_mm.mean()
        heldout = evidence[evidence.block.eq(fold["target_block"])]
        expected = [
            seasonal.at[(city, month.month)]
            for city, month in zip(heldout.city, heldout.target)
        ]
        assert np.allclose(expected, heldout.seasonal_mean)
    validation = evidence[evidence.split.eq("validation")]
    test = evidence[evidence.split.eq("untouched_test")]
    assert validation.target.max() < test.issue.min()
    assert test.target.min() == pd.Period("2025-01", freq="M")
    assert test.target.max() == pd.Period("2025-12", freq="M")
    assert (test.target.astype(int) - test.issue.astype(int)).eq(test.horizon).all()
    for key, item in report["per_horizon"].items():
        lead = test[test.horizon.eq(int(key))]
        assert np.isclose(
            (lead.actual_mm - lead.selected).abs().mean(),
            item["test"]["selected"]["mae_mm"],
        )
    # Even when all selected methods happen to be baselines, test the persisted ML pipelines.
    from backend.app.services.monthly_training import _features

    past = {
        pd.Period(r.month, freq="M"): r.rainfall_mm
        for r in monthly[monthly.city.eq(city)].itertuples()
    }
    features = [
        _features(
            city,
            bundle["coordinates"][city],
            issue,
            lead,
            past,
            bundle["climatologies"][(city, (issue + lead).month)],
        )
        for lead in range(1, 13)
    ]
    x = pd.DataFrame(features)[FEATURES]
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=2):
        for name in bundle["pipelines"]:
            assert np.array_equal(
                bundle["pipelines"][name].predict(x),
                loaded["pipelines"][name].predict(x),
            )
    return {
        "bundle_reload_predictions_identical": True,
        "ml_pipeline_reload_identical": True,
        "future_row_ignored": True,
        "hidden_gap_uses_fallback": True,
        "all_fold_climatologies_verified_against_fit_cutoff": True,
        "leap_month_nulls_duplicates_and_missing_dates_checked": True,
        "selection_finished_before_earliest_test_issue": True,
        "heldout_mae_recomputed": True,
        "complete_history_example": {"city": city, "issue": str(issue), "leads": 12},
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
        "--out",
        type=Path,
        default=Path(os.getenv("AQUASENSE_MODEL_DIR", ROOT / "backend/trained_models"))
        / "outlook",
    )
    args = parser.parse_args()
    daily = pd.read_csv(args.csv)
    monthly = aggregate_daily(daily)
    verify_aggregation(daily)
    print(
        f"Summed {len(daily):,} daily observations into {len(monthly):,} complete city-months.",
        flush=True,
    )
    bundle, report, evidence, summary = train_monthly_outlook(monthly)
    report["source_sha256"] = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    report["source_file"] = args.csv.name
    report["daily_records"] = len(daily)
    report["excluded_incomplete_city_months"] = monthly.attrs["incomplete_city_months"]
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staging = Path(tmp)
        path = staging / "aquasense_12_month_outlook.pkl"
        joblib.dump(bundle, path, compress=3)
        report["verification"] = verify(
            bundle, joblib.load(path), monthly, report, evidence
        )
        write_json(staging / "training_report.json", report)
        write_json(
            staging / "model_version.json",
            {
                "version": VERSION,
                "sklearn_version": bundle["sklearn_version"],
                "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_sha256": report["source_sha256"],
                "trained_through": bundle["trained_through"],
                "artifact_file": path.name,
            },
        )
        write_json(
            staging / "feature_schema.json",
            {
                "version": VERSION,
                "feature_order": FEATURES,
                "categorical": FEATURES[:2],
                "numeric": NUMERIC,
                "target": "Rainfall total (mm) of the complete target calendar month at the sampled city coordinate.",
                "feature_cutoff": "Last day of the month before the issue month.",
                "rolling_features": "Observed sums over the last 1, 3, 6 and 12 complete consecutive months.",
                "persistence_mm": "Most recent available completed total for the target calendar month.",
                "climatology_features": "Historical city/target-month mean and median. Computed before issue for training, frozen at fold cutoff during evaluation.",
                "cyclical_features": "Sine and cosine of 2π times calendar month divided by 12.",
                "horizon": "Direct lead 1 to 12 relative to the issue month.",
                "preprocessing": "Fitted one-hot encoding for city and target season; standard scaling for numeric features.",
            },
        )
        evidence.to_csv(
            staging / "backtest_results.csv", index=False, float_format="%.9g"
        )
        summary.to_csv(
            staging / "monthly_summary.csv", index=False, float_format="%.9g"
        )
        for artifact in staging.iterdir():
            os.replace(artifact, args.out / artifact.name)
    print(
        json.dumps(
            {
                "test": report["test_overall"]["selected"],
                "band": report["test_interval_coverage"],
                "selection": bundle["selection"],
                "verification": report["verification"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
