from datetime import date, timedelta

import numpy as np

from ..schemas import problem
from .dataset_service import records, TARGETS
from .model_service import MODELS


def observation(row, current=False):
    data = records(row)[0]
    return {
        "city": data["city"],
        "date": data["date"],
        "source": data["source_type"],
        "values": {
            k: v for k, v in data.items() if k not in TARGETS and k != "target_date"
        },
        "missing_features": [],
        "current_input_verified": current,
    }


def predict(models, row, actual=None, current=False):
    if not models.pipelines:
        raise problem(
            503, "model_unavailable", "No validated local model is available."
        )
    day = date.fromisoformat(str(row.iloc[0]["date"]))
    target = day + timedelta(days=1)
    result = dict.fromkeys(MODELS)
    issues = dict(models.errors)
    for kind, pipe in models.pipelines.items():
        try:
            frame = models.frame(kind, row)
            value = float(pipe.predict(frame)[0])
            if not np.isfinite(value):
                raise ValueError("Nonfinite model output.")
            if kind in ("regression", "ensemble"):
                amount = max(0.0, value)
                result[kind] = {
                    "rainfall_mm": amount,
                    "raw_mm": value,
                    "error_mm": amount - actual if actual is not None else None,
                }
            elif kind == "classification":
                if value not in (0, 1):
                    raise ValueError("Invalid fitted class.")
                output = {
                    "rain": bool(value),
                    "matches_actual": (bool(value) == (actual >= 1))
                    if actual is not None
                    else None,
                }
                if hasattr(pipe, "predict_proba"):
                    p = float(
                        pipe.predict_proba(frame)[0, list(pipe.classes_).index(1)]
                    )
                    if not np.isfinite(p) or not 0 <= p <= 1:
                        raise ValueError("Invalid Rain probability.")
                    output["probability"] = p
                result[kind] = output
            else:
                key = str(int(value))
                result[kind] = {"cluster_id": key, "label": models.labels[key]}
        except (ValueError, KeyError, TypeError) as exc:
            issues[kind] = str(exc)
    if all(result[k] is None for k in MODELS):
        raise problem(
            422,
            "missing_features",
            "No usable pipeline result. " + " ".join(issues.values()),
        )
    delta = (
        result["ensemble"]["rainfall_mm"] - result["regression"]["rainfall_mm"]
        if result["ensemble"] and result["regression"]
        else None
    )
    return {
        **result,
        "city": row.iloc[0]["city"],
        "observation_date": day.isoformat(),
        "prediction_date": target.isoformat(),
        "mode": "current" if current else "historical",
        "period": "Latest completed observation"
        if current
        else "Held-out 2025 target"
        if target.year == 2025
        else "Pre-test training / validation period"
        if target.year < 2025
        else "Outside 2025 evaluation",
        "actual_rainfall_mm": actual,
        "actual_rain": actual >= 1 if actual is not None else None,
        "ensemble_minus_regression_mm": delta,
        "issues": issues,
        "observation": observation(row, current),
    }
