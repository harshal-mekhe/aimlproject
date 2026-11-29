"""Historical weather analogues and assignments for one city/calendar month.

Every classification here applies to a dated observation from the master CSV.
Monthly profiles summarize those daily assignments; K-Means never receives a
future month, a monthly forecast or a fabricated average weather observation.
"""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


MEANS = {
    "temp_mean_c": "mean_temp_c",
    "humidity_mean_pct": "mean_humidity_pct",
    "pressure_mean_hpa": "mean_pressure_hpa",
    "wind_mean_kmh": "mean_wind_kmh",
}
# Per-day quantities remove the different number of days in leap Februaries.
DISTANCE_FEATURES = (
    "mean_daily_rainfall_mm",
    "rain_day_share",
    *MEANS.values(),
)
BINS = (
    ("<1 mm", 0, 1),
    ("1–<5 mm", 1, 5),
    ("5–<10 mm", 5, 10),
    ("10–<25 mm", 10, 25),
    ("25–<50 mm", 25, 50),
    ("≥50 mm", 50, np.inf),
)
DISTANCE_METHOD = (
    "Complete observations at the selected city in the same calendar month "
    "are summarized separately for each year. The typical profile is the "
    "component-wise historical median. Distance is the root mean square "
    "of deviations from that median, divided by the population standard "
    "deviation among those years for each varying feature. Features are mean "
    "daily rainfall, fraction of days with at least 1 mm, mean temperature, "
    "humidity, sea-level pressure and wind. Lower distances mean closer "
    "historical analogues. The distance is dimensionless."
)


def _rain_distribution(series):
    return [
        {"bin": label, "days": int(((series >= low) & (series < high)).sum())}
        for label, low, high in BINS
    ]


def _monthly_profile(rows):
    rain = rows["rainfall_mm"]
    rainy = rain.ge(1)
    return {
        "rainfall_total_mm": float(rain.sum()),
        "mean_daily_rainfall_mm": float(rain.mean()),
        "rain_days": int(rainy.sum()),
        "rain_day_share": float(rainy.mean()),
        **{label: float(rows[field].mean()) for field, label in MEANS.items()},
    }


def _complete_observations(frame, city, cutoff):
    required = {"city", "date", "season", "rainfall_mm", *MEANS}
    if not required.issubset(frame.columns):
        raise ValueError(
            "Historical profile inputs missing: "
            + ", ".join(sorted(required - set(frame)))
        )
    rows = frame.loc[frame.city.eq(city)].copy()
    if rows.empty:
        raise ValueError(f"Unsupported location: {city}.")
    dates = pd.to_datetime(rows["date"], format="%Y-%m-%d", errors="raise")
    rows = rows.loc[dates.dt.date <= cutoff].copy()
    rows.index = pd.DatetimeIndex(dates.loc[rows.index], name="observed_date")
    if rows.index.has_duplicates:
        raise ValueError(f"Duplicate historical dates for {city}.")
    rows = rows.sort_index()
    periods = rows.index.to_period("M")
    complete = []
    for period, group in rows.groupby(periods):
        # Unique dates and days_in_month establish coverage including leap days.
        if len(group) != period.days_in_month or group.season.isna().any():
            continue
        weather = group[["rainfall_mm", *MEANS]].to_numpy(dtype=float)
        if np.isfinite(weather).all() and not (weather[:, 0] < 0).any():
            complete.append(period)
    return rows.loc[periods.isin(complete)]


def _analogues(selected):
    monthly = {
        str(period): _monthly_profile(group)
        for period, group in selected.groupby(selected.index.to_period("M"))
    }
    if not monthly:
        return {}, [], []
    table = pd.DataFrame.from_dict(monthly, orient="index")
    typical = table.median()
    variables = table[list(DISTANCE_FEATURES)]
    scales = variables.std(ddof=0)
    varying = scales[scales > 1e-10].index.tolist()
    if varying:
        scores = (
            (variables[varying] - typical[varying])
            .div(scales[varying])
            .pow(2)
            .mean(axis=1)
        ).pow(0.5)
    else:
        scores = pd.Series(0.0, index=table.index)
    records = [
        {
            "period": period,
            "year": int(period[:4]),
            "profile": monthly[period],
            "distance": float(distance),
            "cluster_counts": {},
        }
        for period, distance in scores.sort_values(kind="stable").items()
    ]
    return {k: float(v) for k, v in typical.items()}, records, varying


def _pca(transformed, centers):
    """One city-wide common display plane for observations and fitted centroids."""
    mean = transformed.mean(axis=0)
    centered = transformed - mean
    _, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    # Choose a consistent orientation for non-degenerate singular vectors.
    axes = components[:2].copy()
    for axis in axes:
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1
    power = singular_values**2
    total = float(power.sum())
    ratios = list(map(float, power[:2] / total)) if total else [0.0, 0.0]
    return centered @ axes.T, (centers - mean) @ axes.T, ratios


def _mean_features(group, features):
    # Raw measured profile: a null marks a field with no measured value for this cluster.
    result = group[features].mean()
    return {
        key: float(value) if pd.notna(value) else None for key, value in result.items()
    }


def _cluster_evidence(models, rows, calendar_month, result):
    pipe = models.pipelines.get("clustering") if models is not None else None
    if pipe is None:
        reason = getattr(models, "errors", {}).get(
            "clustering", "Clustering pipeline unavailable."
        )
        result["reason"] = reason
        return
    x = models.frame("clustering", rows)
    features = x.columns.tolist()
    predictions = np.asarray(pipe.predict(x), dtype=int)
    transformed = np.asarray(pipe[:-1].transform(x), dtype=float)
    distances = np.asarray(pipe[-1].transform(transformed), dtype=float)
    centers = np.asarray(pipe[-1].cluster_centers_, dtype=float)
    original_centers = pipe[0].named_steps["scale"].inverse_transform(centers)
    xy, center_xy, ratios = _pca(transformed, centers)
    ids = [str(i) for i in range(len(centers))]
    if any(key not in models.labels for key in ids):
        result["reason"] = "The fitted centroid label mapping is unavailable."
        return
    mask = rows.index.month == calendar_month
    groups = pd.Series(predictions, index=rows.index)
    for analogue in result["analogues"]:
        matches = groups.loc[
            groups.index.to_period("M") == pd.Period(analogue["period"], freq="M")
        ]
        analogue["cluster_counts"] = {
            key: int(matches.eq(int(key)).sum()) for key in ids
        }
    for season in result["seasonal_patterns"]:
        matches = groups.loc[rows.season.eq(season["season"])]
        season["cluster_counts"] = {key: int(matches.eq(int(key)).sum()) for key in ids}
    for key in ids:
        i = int(key)
        selected = mask & (predictions == i)
        g = rows.loc[selected]
        result["clusters"].append(
            {
                "cluster_id": key,
                "label": models.labels[key],
                "days": len(g),
                "share": len(g) / int(mask.sum()),
                "mean_distance": float(distances[selected, i].mean())
                if len(g)
                else None,
                "centroid_pc1": float(center_xy[i, 0]),
                "centroid_pc2": float(center_xy[i, 1]),
                "centroid_profile": dict(
                    zip(features, map(float, original_centers[i]))
                ),
                "observed_profile": _mean_features(g, features) if len(g) else {},
                "rainfall_distribution": _rain_distribution(g.rainfall_mm),
            }
        )
    for index in np.flatnonzero(mask):
        key = str(int(predictions[index]))
        result["pca"].append(
            {
                "date": rows.index[index].date().isoformat(),
                "cluster_id": key,
                "label": models.labels[key],
                "pc1": float(xy[index, 0]),
                "pc2": float(xy[index, 1]),
                "distance": float(distances[index, int(key)]),
                "centroid_distances": {k: float(distances[index, int(k)]) for k in ids},
                "rainfall_mm": float(rows.rainfall_mm.iloc[index]),
            }
        )
    result.update(
        available=True,
        pca_variance_ratio=ratios,
        centroid_label_source=models.label_source,
        pca_method="Two PCA axes of all complete historical months at this city, after the saved K-Means preprocessing. The same axes display both clusters and their fitted centers.",
        centroid_distance_method="Euclidean distance in all fitted, standardized feature dimensions. The two-dimensional projection is for visualization only.",
        features=features,
    )


def historical_patterns(
    dataset, models, city: str, calendar_month: int, *, through_date=None
) -> dict:
    """Summarize observed matches. Returns valid historical evidence even if the fitted model is offline.

    'available' refers to fitted cluster assignments; analogue profiles and the
    rainfall summaries have no dependency on that artifact. 'through_date' may
    restrict the historical evidence to an earlier cutoff for retrospective work.
    """
    if (
        isinstance(calendar_month, bool)
        or not isinstance(calendar_month, (int, np.integer))
        or calendar_month not in range(1, 13)
    ):
        raise ValueError("Calendar month must be an integer from 1 to 12.")
    completed = datetime.now(ZoneInfo("Asia/Kolkata")).date() - timedelta(days=1)
    cutoff = (
        min(date.fromisoformat(str(through_date)), completed)
        if through_date
        else completed
    )
    rows = _complete_observations(dataset.df, city, cutoff)
    selected = rows.loc[rows.index.month == calendar_month]
    typical, analogues, varying = _analogues(selected)
    result = {
        "available": False,
        "reason": None,
        "city": city,
        "calendar_month": int(calendar_month),
        "years": sorted(set(map(int, selected.index.year))),
        "observed_days": len(selected),
        "source": "Observed historical city-coordinate days from aquasense_master_daily.csv",
        "from_date": selected.index.min().date().isoformat() if len(selected) else None,
        "through_date": selected.index.max().date().isoformat()
        if len(selected)
        else None,
        "distance_method": DISTANCE_METHOD,
        "distance_features": varying,
        "typical_profile": typical,
        "analogues": analogues,
        "clusters": [],
        "pca": [],
        "pca_variance_ratio": [],
        "pca_method": None,
        "centroid_distance_method": None,
        "centroid_label_source": None,
        "features": [],
        "seasonal_patterns": [
            {
                "season": str(season),
                "days": len(group),
                "mean_daily_rainfall_mm": float(group.rainfall_mm.mean()),
                "cluster_counts": {},
            }
            for season, group in rows.groupby("season", sort=False)
        ],
        "rainfall_distribution": _rain_distribution(selected.rainfall_mm),
    }
    if selected.empty:
        result["reason"] = (
            "No complete observed city-months match this calendar month and historical cutoff."
        )
        return result
    _cluster_evidence(models, rows, calendar_month, result)
    return result
