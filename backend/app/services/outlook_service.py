"""Twelve-month outlooks from the independently trained monthly artifact."""

import json
import hashlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn

from .monthly_training import BASELINES, aggregate_daily, predict_outlook
from .outlook_sources import recent_history, seasonal_comparison

METHOD_NAMES = {
    "ridge": "Ridge regression",
    "extra_trees": "Extra Trees",
    "hist_gradient_boosting": "Histogram gradient boosting",
    "seasonal_mean": "Seasonal mean",
    "seasonal_median": "Seasonal median",
    "seasonal_persistence": "Seasonal persistence",
}
OFFICIAL_DOCS = "https://www.ecmwf.int/en/forecasts/documentation-and-support/seasonal"


class OutlookService:
    def __init__(self, dataset, model_directory: Path):
        folder = Path(model_directory) / "outlook"
        metadata = json.loads(
            (folder / "model_version.json").read_text(encoding="utf-8")
        )
        artifact = folder / "aquasense_12_month_outlook.pkl"
        if (
            hashlib.sha256(artifact.read_bytes()).hexdigest()
            != metadata["artifact_sha256"]
        ):
            raise ValueError("Monthly model checksum mismatch.")
        if (
            hashlib.sha256(dataset.path.read_bytes()).hexdigest()
            != metadata["source_sha256"]
        ):
            raise ValueError(
                "Master dataset differs from the artifact's training data; retrain the monthly model."
            )
        self.bundle = joblib.load(artifact)
        self.report = json.loads(
            (folder / "training_report.json").read_text(encoding="utf-8")
        )
        if (
            self.bundle["sklearn_version"] != sklearn.__version__
            or self.bundle["version"] != self.report["version"]
        ):
            raise ValueError(
                "Outlook artifact, evaluation report and runtime versions must match."
            )
        self.dataset = dataset
        self.monthly = aggregate_daily(dataset.df)
        if self.monthly.empty or set(self.bundle["coordinates"]) != set(dataset.cities):
            raise ValueError(
                "The fitted monthly artifact and master CSV have different location coverage."
            )
        if self.bundle["trained_through"] != self.monthly.month.max():
            raise ValueError(
                "The master dataset period does not match the monthly artifact."
            )
        self.scores = []
        for h in range(1, 13):
            item = self.report["per_horizon"][str(h)]
            selected, mean = item["test"]["selected"], item["test"]["seasonal_mean"]
            candidate = item["best_ml_candidate"]
            self.scores.append(
                dict(
                    lead=h,
                    method=METHOD_NAMES[item["selected_method"]],
                    mae=selected["mae_mm"],
                    rmse=selected["rmse_mm"],
                    bias=selected["bias_mm"],
                    skill=selected["skill_vs_mean"],
                    cases=selected["n"],
                    range_coverage=item["reference_band_test"]["observed_coverage"],
                    climatology_mae=mean["mae_mm"],
                    climatology_rmse=mean["rmse_mm"],
                    candidate=METHOD_NAMES[candidate],
                    candidate_mae=item["test"][candidate]["mae_mm"],
                )
            )
        self.info = {
            "version": self.report["version"],
            "city_count": len(dataset.cities),
            "training_period": self.report["first_month"]
            + " – "
            + self.report["trained_through"],
            "test_period": " – ".join(self.report["test_range"]),
            "training_examples": self.report["training_examples"],
            "monthly_totals": len(self.monthly),
            "candidates": [METHOD_NAMES[k] for k in self.report["candidate_methods"]],
            "selection_rule": self.report["selection_rule"],
            "selection_period": ", ".join(
                f["target_block"]
                for f in self.report["folds"]
                if f["purpose"] == "selection"
            ),
            "range_method": self.report["range_semantics"],
            "origin_definition": self.report["issue_convention"],
            "limitations": self.report["limitations"],
            "folds": self.report["folds"],
            "trained_models": [
                METHOD_NAMES[k] for k in self.report["persisted_ml_pipelines"]
            ],
            "range_test_coverage": self.report["test_interval_coverage"][
                "observed_coverage"
            ],
        }

    def outlook(self, city, now=None, *, reference_only=False):
        self.dataset.check_city(city)
        zone = ZoneInfo("Asia/Kolkata")
        now = (now or datetime.now(zone)).astimezone(zone)
        issue = pd.Period(now.strftime("%Y-%m"), freq="M")
        cutoff = issue - 1
        historical = self.monthly[self.monthly.city == city][
            ["city", "month", "rainfall_mm"]
        ]
        history = historical
        warnings = []
        source = "Complete monthly totals from the training archive."
        need_inputs = any(
            k not in ("seasonal_mean", "seasonal_median")
            for k in self.bundle["selection"].values()
        )
        if reference_only:
            history = historical.iloc[0:0]
            source = "Seasonal references from the fitted archive."
        elif need_inputs and str(cutoff) > historical.month.max():
            try:
                latest = recent_history(self.dataset.df, city, str(issue))
                extra = pd.DataFrame(
                    {
                        "city": city,
                        "month": latest.index.astype(str),
                        "rainfall_mm": latest.to_numpy(),
                    }
                )
                history = pd.concat([historical, extra]).drop_duplicates(
                    ["city", "month"], keep="last"
                )
                source = f"Complete archive months verified through {cutoff}."
            except (ValueError, RuntimeError, OSError) as exc:
                warnings.append(str(exc))
                source = (
                    "Recent observations unavailable; seasonal references are used."
                )
        elif not need_inputs:
            source = "The selected seasonal methods use the fitted city-month reference record."
        raw = predict_outlook(self.bundle, history, city, str(issue))
        months = []
        for r in raw:
            method = r["method"]
            v = r["rainfall_mm"]
            low, high = r["tercile_low_mm"], r["tercile_high_mm"]
            category = (
                "Tied thresholds"
                if low == high and v == low
                else "Below normal"
                if v < low
                else "Above normal"
                if v > high
                else "Near normal"
            )
            months.append(
                {
                    **r,
                    "method": METHOD_NAMES[method],
                    "method_key": method,
                    "source_type": "climatology"
                    if method in BASELINES[:2]
                    else "persistence"
                    if method == BASELINES[2]
                    else "model",
                    "skill_demonstrated": method not in BASELINES
                    and (r["skill_vs_mean"] or 0) > 0,
                    "category": category,
                }
            )
        if any(
            r["fallback_reason"] and r["method_key"] != r["selected_method"]
            for r in months
        ):
            warnings.append(
                "Leads requiring recent monthly history use their seasonal fallback."
            )
        if reference_only:
            external = {
                "available": False,
                "reason": "Official seasonal forecast unavailable for this horizon.",
                "monthly_totals_mm": {},
            }
        else:
            external = seasonal_comparison(self.dataset.df, city, str(issue))
        periods = pd.Series(
            historical.rainfall_mm.to_numpy(),
            index=pd.PeriodIndex(historical.month, freq="M"),
        )
        first = issue + 1
        sums = []
        for month in periods.index[periods.index.month == first.month]:
            match = periods.reindex(pd.period_range(month, periods=12, freq="M"))
            if match.notna().all():
                sums.append(float(match.sum()))
        annual = {
            "estimated_mm": sum(r["rainfall_mm"] for r in months),
            "historical_median_mm": float(np.median(sums)) if sums else None,
            "historical_periods": len(sums),
            "monsoon_mm": sum(
                r["rainfall_mm"] for r in months if 6 <= int(r["target_month"][5:]) <= 9
            ),
            "peak_month": max(months, key=lambda r: r["rainfall_mm"])["target_month"],
        }
        provider_months = external.get("monthly_totals_mm", {})
        values = [
            {
                "target_month": r["target_month"],
                "rainfall_mm": provider_months[r["target_month"]],
            }
            for r in months
            if r["target_month"] in provider_months
        ]
        return {
            "created_at": now.isoformat(),
            "forecast_origin": str(issue),
            "observation_cutoff": str(cutoff),
            "location": city,
            "model_version": self.info["version"],
            "months": months,
            "annual": annual,
            "origin_history": source,
            "range_method": self.info["range_method"],
            "warnings": warnings,
            "evaluation": self.scores,
            "external": {
                "source": external.get("source", "ECMWF seasonal forecast"),
                "status": "available" if values else "unavailable",
                "issued_at": external.get("initialized_at"),
                "details": external.get("reason")
                or "Daily ECMWF SEAS5 ensemble-mean rainfall summed over each complete calendar month. The provider grid is coarser than the historical city sampling point.",
                "url": external.get("source_url") or OFFICIAL_DOCS,
                "months": values,
            },
        }
