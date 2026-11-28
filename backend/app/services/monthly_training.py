"""Monthly rainfall outlooks with rolling-origin model selection and a locked test.

An issue month is the first unavailable month. Lead 1 is the following month.
Only totals from completed calendar months preceding the issue may enter features.
"""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits


VERSION = "aquasense-monthly-direct-v1"
LEADS = range(1, 13)
BASELINES = ("seasonal_mean", "seasonal_median", "seasonal_persistence")
CANDIDATES = ("ridge", "extra_trees", "hist_gradient_boosting")
METHODS = BASELINES + CANDIDATES
FEATURES = [
    "city",
    "target_season",
    "latitude",
    "longitude",
    "issue_year",
    "target_year",
    "issue_sin",
    "issue_cos",
    "target_sin",
    "target_cos",
    "horizon",
    "rain_1m_mm",
    "rain_3m_mm",
    "rain_6m_mm",
    "rain_12m_mm",
    "persistence_mm",
    "climatology_mean_mm",
    "climatology_median_mm",
]
NUMERIC = FEATURES[2:]
COORDS = ["latitude_requested", "longitude_requested"]
# These target blocks are disjoint, and every selection label was known by Dec 2023.
VALIDATION = [("2022-07", "2022-12"), ("2023-01", "2023-06"), ("2023-07", "2023-12")]
TEST = ("2025-01", "2025-12")
SEASONS = (
    "Winter",
    "Winter",
    "Summer",
    "Summer",
    "Summer",
    "Monsoon",
    "Monsoon",
    "Monsoon",
    "Monsoon",
    "Post-monsoon",
    "Post-monsoon",
    "Winter",
)


def _period(value):
    if isinstance(value, pd.Period):
        if value.freqstr != "M":
            raise ValueError("Expected a calendar month with monthly frequency.")
        return value
    month = pd.Period(str(value), freq="M")
    if str(month) != str(value):
        raise ValueError("Use YYYY-MM for calendar months.")
    return month


def aggregate_daily(daily):
    """Sum complete, observed city-months. An absent or null day invalidates its month."""
    required = {"city", "date", "rainfall_mm"}
    if difference := required - set(daily.columns):
        raise ValueError(f"Missing daily columns: {sorted(difference)}")
    coords = [col for col in COORDS if col in daily.columns]
    rows = daily[["city", "date", "rainfall_mm", *coords]].copy()
    if (
        rows[["city", "date"]].isna().any().any()
        or rows.city.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("City and date are required for every daily row.")
    rows["date"] = pd.to_datetime(rows.date, format="%Y-%m-%d", errors="raise")
    if not rows.date.eq(rows.date.dt.normalize()).all():
        raise ValueError("Daily observation dates must be calendar dates.")
    if rows.duplicated(["city", "date"]).any():
        raise ValueError(
            "Duplicate city-date observations prevent monthly aggregation."
        )
    rows["rainfall_mm"] = pd.to_numeric(rows.rainfall_mm, errors="raise")
    valid_values = rows.rainfall_mm.dropna()
    if not np.isfinite(valid_values).all() or valid_values.lt(0).any():
        raise ValueError("Observed daily rainfall must be finite and nonnegative.")
    for col in coords:
        rows[col] = pd.to_numeric(rows[col], errors="raise")
        if (
            not np.isfinite(rows[col]).all()
            or rows.groupby("city")[col].nunique().gt(1).any()
        ):
            raise ValueError(f"Inconsistent city coordinates in {col}.")
    rows["month"] = rows.date.dt.to_period("M")
    grouped = rows.groupby(["city", "month"], sort=True)
    result = grouped.agg(
        rainfall_mm=("rainfall_mm", "sum"), days=("rainfall_mm", "count")
    )
    for col in coords:
        result[col] = grouped[col].first()
    result = result.reset_index()
    complete = result.days.eq(result.month.dt.days_in_month)
    out = result.loc[complete].copy()
    out["month"] = out.month.astype(str)
    out.attrs["incomplete_city_months"] = int((~complete).sum())
    return out.reset_index(drop=True)


def _monthly_frame(monthly):
    rows = monthly.copy()
    required = {"city", "month", "rainfall_mm"}
    if difference := required - set(rows.columns):
        raise ValueError(f"Missing monthly columns: {sorted(difference)}")
    if (
        rows[["city", "month"]].isna().any().any()
        or rows.city.astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Monthly rows require a city and month.")
    rows["period"] = rows.month.map(_period)
    if rows.duplicated(["city", "period"]).any():
        raise ValueError("Duplicate city-month totals.")
    rows["rainfall_mm"] = pd.to_numeric(rows.rainfall_mm, errors="raise")
    if not np.isfinite(rows.rainfall_mm).all() or rows.rainfall_mm.lt(0).any():
        raise ValueError(
            "Monthly rows must contain finite, nonnegative rainfall totals."
        )
    if "days" in rows and not rows.days.eq(rows.period.dt.days_in_month).all():
        raise ValueError("Monthly input includes an incomplete calendar month.")
    return rows.sort_values(["city", "period"]).reset_index(drop=True)


def _coordinates(rows):
    if not set(COORDS).issubset(rows.columns):
        raise ValueError("Training requires requested city sampling coordinates.")
    if not np.isfinite(rows[COORDS].to_numpy(dtype=float)).all():
        raise ValueError("Training city coordinates must be finite.")
    values = rows[["city", *COORDS]].drop_duplicates()
    if values.city.duplicated().any():
        raise ValueError(
            "Each training city must identify exactly one sampling coordinate."
        )
    return {
        city: (float(lat), float(lon))
        for city, lat, lon in values.itertuples(index=False, name=None)
    }


def _reference(values):
    """An empirical historical range. Quantiles use linear interpolation."""
    quantiles = np.quantile(values, [0.1, 1 / 3, 0.5, 2 / 3, 0.9])
    return dict(
        mean=float(np.mean(values)),
        median=float(quantiles[2]),
        low=float(quantiles[0]),
        high=float(quantiles[4]),
        tercile_low=float(quantiles[1]),
        tercile_high=float(quantiles[3]),
        years=int(len(values)),
    )


def _climatologies(rows):
    return {
        (city, int(month)): _reference(group.rainfall_mm.to_numpy())
        for (city, month), group in rows.groupby(["city", rows.period.dt.month])
    }


def _features(city, coords, issue, horizon, past, reference):
    target = issue + horizon
    window = [past.get(issue - offset) for offset in range(1, 13)]
    if any(v is None for v in window):
        raise ValueError(
            "A gap in the previous 12 monthly totals prevents fitted-model inference."
        )
    # Most recent already completed occurrence of the target's calendar month.
    prior = issue - (1 + ((issue.month - target.month - 1) % 12))
    return dict(
        city=city,
        target_season=SEASONS[target.month - 1],
        latitude=coords[0],
        longitude=coords[1],
        issue_year=issue.year,
        target_year=target.year,
        issue_sin=sin(2 * pi * issue.month / 12),
        issue_cos=cos(2 * pi * issue.month / 12),
        target_sin=sin(2 * pi * target.month / 12),
        target_cos=cos(2 * pi * target.month / 12),
        horizon=horizon,
        rain_1m_mm=window[0],
        rain_3m_mm=sum(window[:3]),
        rain_6m_mm=sum(window[:6]),
        rain_12m_mm=sum(window),
        persistence_mm=past[prior],
        climatology_mean_mm=reference["mean"],
        climatology_median_mm=reference["median"],
    )


def _examples(rows, coordinates):
    records = []
    for city, group in rows.groupby("city"):
        totals = dict(zip(group.period, group.rainfall_mm))
        # At each issue the city-month climatology sees only outcomes already completed.
        observed = {m: [] for m in LEADS}
        latest_reference = {}
        for issue in pd.period_range(group.period.min(), group.period.max(), freq="M"):
            previous = issue - 1
            if previous in totals:
                observed[previous.month].append(totals[previous])
                latest_reference[previous.month] = _reference(observed[previous.month])
            if not all(issue - offset in totals for offset in range(1, 13)):
                continue
            for h in LEADS:
                target = issue + h
                if target not in totals:
                    continue
                f = _features(
                    city,
                    coordinates[city],
                    issue,
                    h,
                    totals,
                    latest_reference[target.month],
                )
                f.update(issue=issue, target=target, actual_mm=totals[target])
                records.append(f)
    return pd.DataFrame.from_records(records)


def _estimators():
    def preprocessing():
        return ColumnTransformer(
            [
                (
                    "category",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    FEATURES[:2],
                ),
                ("numeric", StandardScaler(), NUMERIC),
            ],
            sparse_threshold=0,
        )

    algorithms = {
        "ridge": Ridge(alpha=120),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=48,
            min_samples_leaf=32,
            max_depth=9,
            max_features=0.8,
            n_jobs=2,
            random_state=42,
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.06,
            max_leaf_nodes=12,
            min_samples_leaf=40,
            l2_regularization=3.0,
            early_stopping=False,
            random_state=42,
        ),
    }
    return {
        k: Pipeline([("preprocess", preprocessing()), ("model", v)])
        for k, v in algorithms.items()
    }


def _fit(examples, selected=None):
    estimators = _estimators()
    if selected is not None:
        estimators = {k: v for k, v in estimators.items() if k in selected}
    # Each direct model learns departures from the available city/target-month median.
    # No recursive, forecast-derived rainfall is fed into later leads.
    y = examples.actual_mm - examples.climatology_median_mm
    with threadpool_limits(limits=2):
        for estimator in estimators.values():
            estimator.fit(examples[FEATURES], y)
            if isinstance(estimator[-1], ExtraTreesRegressor):
                # Sequential tree accumulation makes exported predictions bit-reproducible.
                estimator[-1].set_params(n_jobs=1)
    return estimators


def _backtest_block(rows, examples, interval):
    first, last = map(_period, interval)
    cutoff = (
        first - 13
    )  # Earliest issue is first − 12; even its own month is unavailable.
    fit = examples.loc[examples.target <= cutoff]
    test = examples.loc[examples.target.between(first, last)].copy()
    if (
        fit.empty
        or test.empty
        or set(fit.horizon) != set(LEADS)
        or set(test.horizon) != set(LEADS)
    ):
        raise ValueError(
            f"Inadequate training or test coverage for {first} through {last}."
        )
    reference = _climatologies(rows.loc[rows.period <= cutoff])
    keys = zip(test.city, test.target.dt.month)
    refs = pd.DataFrame([reference[(city, m)] for city, m in keys], index=test.index)
    # Neither baseline climatologies nor model climatology features use validation outcomes.
    test["climatology_mean_mm"] = refs["mean"]
    test["climatology_median_mm"] = refs["median"]
    models = _fit(fit)
    evidence = test[["city", "issue", "target", "horizon", "actual_mm"]].copy()
    evidence["block"] = f"{first} to {last}"
    evidence["fit_cutoff"] = str(cutoff)
    evidence["seasonal_mean"] = refs["mean"]
    evidence["seasonal_median"] = refs["median"]
    evidence["seasonal_persistence"] = test.persistence_mm
    evidence["reference_low_mm"] = refs.low
    evidence["reference_high_mm"] = refs.high
    with threadpool_limits(limits=2):
        for name, model in models.items():
            evidence[name] = np.maximum(
                0, model.predict(test[FEATURES]) + refs["median"].to_numpy()
            )
    return evidence


def _scores(rows, method):
    errors = rows[method] - rows.actual_mm
    mae = float(errors.abs().mean())
    baseline_mae = float((rows.seasonal_mean - rows.actual_mm).abs().mean())
    return {
        "mae_mm": mae,
        "rmse_mm": float(np.sqrt(np.mean(errors**2))),
        "bias_mm": float(errors.mean()),
        "n": int(len(rows)),
        "skill_vs_mean": 1 - mae / baseline_mae if baseline_mae else None,
    }


def _select(validation):
    """Lock every lead's method before consulting the untouched test period."""
    selection = {}
    for lead, rows in validation.groupby("horizon"):
        aggregate = {method: _scores(rows, method) for method in METHODS}
        baseline = min(BASELINES, key=lambda name: aggregate[name]["mae_mm"])
        fallback = min(BASELINES[:2], key=lambda name: aggregate[name]["mae_mm"])
        blocks = {
            block: {name: _scores(fold, name) for name in METHODS}
            for block, fold in rows.groupby("block")
        }
        eligible = [
            name
            for name in CANDIDATES
            if aggregate[name]["mae_mm"] <= 0.95 * aggregate[baseline]["mae_mm"]
            and aggregate[name]["rmse_mm"] <= 1.03 * aggregate[baseline]["rmse_mm"]
            and all(
                block[name]["mae_mm"] < block[baseline]["mae_mm"]
                for block in blocks.values()
            )
        ]
        selected = (
            min(eligible, key=lambda name: aggregate[name]["mae_mm"])
            if eligible
            else baseline
        )
        selection[str(lead)] = {
            "selected_method": selected,
            "fallback_method": fallback,
            "strongest_baseline": baseline,
            "best_ml_candidate": min(CANDIDATES, key=lambda k: aggregate[k]["mae_mm"]),
            "validation": aggregate,
            "validation_blocks": blocks,
        }
    return selection


def _band_coverage(rows):
    captured = rows.actual_mm.between(rows.reference_low_mm, rows.reference_high_mm)
    return {
        "observed_coverage": float(captured.mean()),
        "n": int(len(rows)),
        "mean_width_mm": float((rows.reference_high_mm - rows.reference_low_mm).mean()),
    }


def _monthly_summary(rows):
    records = []
    for (city, month), group in rows.groupby(["city", rows.period.dt.month]):
        records.append(
            {
                "city": city,
                "calendar_month": int(month),
                **_reference(group.rainfall_mm),
            }
        )
    return pd.DataFrame.from_records(records)


def train_monthly_outlook(monthly):
    rows = _monthly_frame(monthly)
    coordinates = _coordinates(rows)
    examples = _examples(rows, coordinates)
    validation = pd.concat(
        [_backtest_block(rows, examples, interval) for interval in VALIDATION]
    )
    selection = _select(validation)
    # Final-test evidence is computed only after the deployment rule has been fixed.
    test = _backtest_block(rows, examples, TEST)
    for lead, evidence in test.groupby("horizon"):
        item = selection[str(lead)]
        scores = {name: _scores(evidence, name) for name in METHODS}
        scores["selected"] = dict(scores[item["selected_method"]])
        item.update(test=scores, reference_band_test=_band_coverage(evidence))
    test["selected_method"] = test.horizon.map(
        lambda h: selection[str(h)]["selected_method"]
    )
    test["selected"] = test.apply(lambda row: row[row.selected_method], axis=1)
    validation["selected_method"] = validation.horizon.map(
        lambda h: selection[str(h)]["selected_method"]
    )
    validation["selected"] = validation.apply(
        lambda row: row[row.selected_method], axis=1
    )

    # Keep the best pooled ML candidate even if validation selected baselines at every lead;
    # this makes the real fitted experimental model inspectable and reload-testable.
    chosen_ml = {v["selected_method"] for v in selection.values()} & set(CANDIDATES)
    benchmark = min(CANDIDATES, key=lambda name: _scores(validation, name)["mae_mm"])
    pipelines = _fit(examples, chosen_ml | {benchmark})
    metadata = dict(
        version=VERSION,
        trained_through=str(rows.period.max()),
        feature_order=FEATURES.copy(),
        sklearn_version=sklearn.__version__,
        locations=len(coordinates),
        complete_city_months=int(len(rows)),
        training_examples=int(len(examples)),
    )
    bundle = {
        **metadata,
        "pipelines": pipelines,
        "coordinates": coordinates,
        "climatologies": _climatologies(rows),
        "selection": {k: v["selected_method"] for k, v in selection.items()},
        "fallback_methods": {k: v["fallback_method"] for k, v in selection.items()},
        "heldout_metrics": {k: v["test"] for k, v in selection.items()},
        "reference_band_test": {
            k: v["reference_band_test"] for k, v in selection.items()
        },
    }
    fold_detail = []
    for label, records in [("selection", validation), ("untouched_test", test)]:
        for block, fold in records.groupby("block"):
            fold_detail.append(
                {
                    "purpose": label,
                    "target_block": block,
                    "fit_through": fold.fit_cutoff.iloc[0],
                    "first_issue": str(fold.issue.min()),
                    "last_issue": str(fold.issue.max()),
                    "forecast_rows": int(len(fold)),
                }
            )
    report = {
        **metadata,
        "first_month": str(rows.period.min()),
        "range_semantics": "Empirical same-city, same-calendar-month 10th–90th percentiles. Not calibrated prediction intervals.",
        "target_definition": "Total precipitation in mm in the target calendar month at a city sampling point.",
        "issue_convention": "Issue month I sees observations through I−1 and predicts I+1 through I+12.",
        "climatology_protocol": "Training examples use only pre-issue city-month history. Each validation/test block freezes its climatology at its fit cutoff. Deployment freezes its reference at the end of the training file.",
        "selection_rule": "Compare each ML candidate with the best validation-MAE baseline. Require at least 5% smaller pooled MAE, a positive MAE improvement in all three disjoint target blocks, and pooled RMSE no more than 3% worse. Otherwise use the best baseline. Ties use method declaration order.",
        "candidate_methods": list(CANDIDATES),
        "baselines": list(BASELINES),
        "candidate_target": "Linear and tree estimators learn monthly total minus expanding historical median and floor final estimates at zero.",
        "persisted_ml_pipelines": list(pipelines),
        "pooled_ml_benchmark": benchmark,
        "validation_overall": {k: _scores(validation, k) for k in METHODS},
        "test_overall": {k: _scores(test, k) for k in (*METHODS, "selected")},
        "test_range": list(TEST),
        "test_interval_coverage": _band_coverage(test),
        "per_horizon": selection,
        "folds": fold_detail,
        "limitations": [
            "Seven annual cycles per city limit tail estimates and have limited evidence about year-to-year shifts.",
            "The 2025 test contains repeated evaluations of the same city-month at different leads. These forecast rows are correlated.",
            "Different cities can experience the same regional monsoon. City counts do not equal the number of independent seasons.",
            "The final deployment pipeline is refitted through the last supplied month. Test metrics describe earlier out-of-time fits.",
            "No numerical seasonal weather-model forecasts or climate indices are used.",
        ],
    }
    validation["split"] = "validation"
    test["split"] = "untouched_test"
    return (
        bundle,
        report,
        pd.concat([validation, test], ignore_index=True),
        _monthly_summary(rows),
    )


def predict_outlook(bundle, monthly_history, city, issue_month):
    """Make a direct forecast; an incomplete trailing history uses a validated seasonal fallback."""
    issue = _period(issue_month)
    if city not in bundle["coordinates"]:
        raise ValueError("Unsupported location for the fitted monthly outlook.")
    if issue <= _period(bundle["trained_through"]):
        raise ValueError("The issue month must follow the final training month.")
    rows = _monthly_frame(monthly_history)
    history = rows.loc[(rows.city == city) & (rows.period < issue)]
    if all(c in history for c in COORDS) and not history.empty:
        latest_coords = _coordinates(history)[city]
        if not np.allclose(
            latest_coords, bundle["coordinates"][city], rtol=0, atol=1e-4
        ):
            raise ValueError(
                "Monthly input coordinates differ from the fitted location."
            )
    past = dict(zip(history.period, history.rainfall_mm))
    complete = all(issue - lag in past for lag in range(1, 13))
    last_seen = str(max(past)) if past else None
    result = []
    for lead in LEADS:
        key = str(lead)
        target = issue + lead
        ref = bundle["climatologies"][(city, target.month)]
        selected = bundle["selection"][key]
        method = selected if complete else bundle["fallback_methods"][key]
        reason = (
            None
            if complete
            else (
                f"Twelve consecutive monthly totals through {issue - 1} are unavailable. "
                "Using the validation-selected seasonal baseline."
            )
        )
        if method == "seasonal_mean":
            amount = ref["mean"]
        elif method == "seasonal_median":
            amount = ref["median"]
        else:
            row = _features(city, bundle["coordinates"][city], issue, lead, past, ref)
            if method == "seasonal_persistence":
                amount = row["persistence_mm"]
            else:
                x = pd.DataFrame([row], columns=bundle["feature_order"])
                with threadpool_limits(limits=2):
                    residual = bundle["pipelines"][method].predict(x)[0]
                amount = max(0.0, ref["median"] + float(residual))
        if not np.isfinite(amount) or amount < 0:
            raise ValueError("The monthly outlook produced an invalid rainfall total.")
        metric = bundle["heldout_metrics"][key][method]
        result.append(
            {
                "horizon": lead,
                "target_month": str(target),
                "rainfall_mm": float(amount),
                "baseline_mm": ref["mean"],
                "median_mm": ref["median"],
                "reference_low_mm": ref["low"],
                "reference_high_mm": ref["high"],
                "tercile_low_mm": ref["tercile_low"],
                "tercile_high_mm": ref["tercile_high"],
                "reference_years": ref["years"],
                "method": method,
                "selected_method": selected,
                "fallback_reason": reason,
                "history_complete": complete,
                "history_through": last_seen,
                "skill_vs_mean": metric["skill_vs_mean"],
                "historical_mae_mm": metric["mae_mm"],
                "historical_rmse_mm": metric["rmse_mm"],
                "historical_bias_mm": metric["bias_mm"],
                "reference_band_coverage": bundle["reference_band_test"][key][
                    "observed_coverage"
                ],
            }
        )
    return result
