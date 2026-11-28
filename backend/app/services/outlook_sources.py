"""External inputs for the monthly outlook, independent of daily fitted pipelines.

Open-Meteo archive: https://open-meteo.com/en/docs/historical-weather-api
Seasonal API: https://open-meteo.com/en/docs/seasonal-forecast-api
Run-watermark fields: https://open-meteo.com/en/docs/model-updates
ECMWF system: https://www.ecmwf.int/en/forecasts/documentation-and-support/seasonal
API terms: https://open-meteo.com/en/terms

The academic app uses the noncommercial Open-Meteo API. Data are attributed to
Open-Meteo and ECMWF (CC BY 4.0). The seasonal comparator is a coarse-grid,
uncorrected external ensemble mean. Never train on it or substitute it for a
monthly model prediction. The separate ECMWF quarterly 13-month product is not
the Open-Meteo seven-month SEAS5 dataset used here.
"""

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from math import cos, isfinite, radians
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

from .weather_service import ARCHIVE_URL, LOCAL_ZONE


SEASONAL_URL = "https://seasonal-api.open-meteo.com/v1/seasonal"
SEASONAL_MODEL = "ecmwf_seas5_ensemble_mean"
SEASONAL_METADATA = f"https://api.open-meteo.com/data/{SEASONAL_MODEL}/static/meta.json"
SEASONAL_DOCS = "https://open-meteo.com/en/docs/seasonal-forecast-api"
COORDS = [
    "latitude_requested",
    "longitude_requested",
    "latitude_grid",
    "longitude_grid",
]


def _issue_period(issue_month):
    issue = pd.Period(issue_month, freq="M")
    current = pd.Period(datetime.now(ZoneInfo(LOCAL_ZONE)).date(), freq="M")
    if issue > current:
        raise ValueError("The outlook issue month cannot lie in the future.")
    return issue


def _city_data(master, city):
    if not {"date", "rainfall_mm", "city", *COORDS}.issubset(master.columns):
        raise ValueError(
            "The master CSV lacks city, date, rainfall or sampling coordinates."
        )
    rows = master.loc[master["city"].eq(city)]
    if rows.empty:
        raise ValueError(f"Unsupported location: {city}.")
    points = rows[COORDS].drop_duplicates()
    if len(points) != 1 or not np.isfinite(points.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Sampling coordinates for {city} are incomplete or ambiguous."
        )
    return rows, tuple(map(float, points.iloc[0]))


def _json(url, params=None):
    try:
        response = httpx.get(url, params=params, timeout=10, follow_redirects=False)
        response.raise_for_status()
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            f"Open-Meteo data unavailable at {url.split('?')[0]}."
        ) from exc
    if not isinstance(body, dict) or body.get("error"):
        raise RuntimeError("Open-Meteo returned an invalid response.")
    return body


def _daily(payload, start, end):
    dates = pd.date_range(start, end, freq="D")
    daily, units = payload.get("daily"), payload.get("daily_units")
    if (
        payload.get("utc_offset_seconds") != 19800
        or not isinstance(daily, dict)
        or daily.get("time") != dates.strftime("%Y-%m-%d").tolist()
        or not isinstance(units, dict)
        or units.get("time") != "iso8601"
    ):
        raise RuntimeError(
            "The provider did not return the complete requested calendar in Maharashtra local time."
        )
    return dates, daily, units


def _values(daily, units, name, length, *, allow_null=False):
    values = daily.get(name)
    if units.get(name) != "mm" or not isinstance(values, list) or len(values) != length:
        raise RuntimeError(
            f"The provider did not return the requested {name} series in millimetres."
        )
    for value in values:
        if allow_null and value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            or value < 0
        ):
            raise RuntimeError(f"Missing or invalid {name} in the requested period.")
    return np.asarray(values, dtype=float)


def _grid(payload):
    point = (payload.get("latitude"), payload.get("longitude"))
    if any(
        isinstance(x, bool) or not isinstance(x, (int, float)) or not isfinite(x)
        for x in point
    ):
        raise RuntimeError("The provider did not identify its grid coordinates.")
    return point


@lru_cache(maxsize=96)
def _archive_daily(point, start, end):
    lat, lon, grid_lat, grid_lon = point
    body = _json(
        ARCHIVE_URL,
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "timezone": LOCAL_ZONE,
            "precipitation_unit": "mm",
            "daily": "rain_sum,precipitation_sum",
        },
    )
    dates, daily, units = _daily(body, start, end)
    if not np.allclose(_grid(body), [grid_lat, grid_lon], atol=0.0001, rtol=0):
        raise RuntimeError(
            "The archive grid differs from the training city’s sampled grid."
        )
    rain = _values(daily, units, "rain_sum", len(dates))
    precip = _values(daily, units, "precipitation_sum", len(dates))
    if not np.allclose(rain, precip, atol=1e-8, rtol=0):
        raise RuntimeError(
            "Archive rain and total precipitation diverge; input compatibility cannot be verified for this window."
        )
    return pd.Series(rain, index=dates, name="rainfall_mm")


def recent_history(dataset_df: pd.DataFrame, city: str, issue_month) -> pd.Series:
    """13 complete monthly totals ending *before* issue_month, on Period[M].

    Prefer the supplied master rows. Request uncovered days from the archive
    only. If either source cannot establish full coverage, raise a useful error
    so the caller can label/use its separate seasonal-reference fallback.
    """
    issue = _issue_period(issue_month)
    months = pd.period_range(issue - 13, issue - 1, freq="M")
    wanted = pd.date_range(
        months[0].start_time.date(), months[-1].end_time.date(), freq="D"
    )
    rows, point = _city_data(dataset_df, city)
    dates = pd.to_datetime(rows["date"], format="%Y-%m-%d", errors="raise")
    selected = rows.loc[dates.between(wanted[0], wanted[-1])]
    actual_dates = pd.DatetimeIndex(dates.loc[selected.index])
    if actual_dates.has_duplicates:
        raise ValueError(f"Duplicate dates in the origin window for {city}.")
    values = pd.to_numeric(selected["rainfall_mm"], errors="raise").to_numpy(
        dtype=float
    )
    if (values < 0).any() or np.isinf(values).any():
        raise ValueError("Invalid master rainfall inside the outlook origin window.")
    observed = pd.Series(values, index=actual_dates).reindex(wanted)
    missing = observed.isna()
    if missing.any():
        days = wanted[missing]
        # A single date-bounded request also covers gaps inside an incomplete master month.
        archive = _archive_daily(
            point, days[0].date().isoformat(), days[-1].date().isoformat()
        )
        observed.loc[missing] = archive.reindex(days).to_numpy()
    if not np.isfinite(observed).all():
        raise RuntimeError("The archive failed to complete the monthly origin history.")
    totals = observed.groupby(observed.index.to_period("M")).sum()
    totals.name = "rainfall_mm"
    totals.attrs.update(
        last_observed_date=wanted[-1].date().isoformat(),
        source="Master CSV and Open-Meteo Historical Archive"
        if missing.any()
        else "Master CSV",
        archive_days=int(missing.sum()),
    )
    return totals


def _utc_time(meta, field):
    stamp = meta.get(field)
    if (
        isinstance(stamp, bool)
        or not isinstance(stamp, (int, float))
        or not isfinite(stamp)
    ):
        raise RuntimeError(f"The seasonal provider lacks a valid {field}.")
    try:
        return datetime.fromtimestamp(stamp, timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise RuntimeError(
            f"The seasonal provider supplied an invalid {field}."
        ) from exc


def _run(issue, meta):
    initialized = _utc_time(meta, "last_run_initialisation_time")
    available = _utc_time(meta, "last_run_availability_time")
    end = _utc_time(meta, "data_end_time")
    expected = issue.start_time.to_pydatetime().replace(tzinfo=timezone.utc)
    if initialized != expected:
        raise RuntimeError(
            "The available SEAS5 run was initialized in a different issue month."
        )
    # Open-Meteo recommends ten minutes after availability for replica convergence.
    if available < initialized or available + timedelta(minutes=10) > datetime.now(
        timezone.utc
    ):
        raise RuntimeError(
            "This issue’s SEAS5 release has not finished becoming available."
        )
    if end <= available or meta.get("temporal_resolution_seconds") != 21600:
        raise RuntimeError(
            "The seasonal provider’s coverage or temporal-resolution metadata is incomplete."
        )
    return initialized, available, end


@lru_cache(maxsize=96)
def _seasonal_months(lat, lon, issue, initialized, available, end):
    # The release covers seven calendar months INCLUDING the initialization month.
    # data_end_time can land partway through the next month. Only full local
    # target months wholly contained in both metadata and daily data may appear.
    targets = pd.period_range(issue + 1, issue + 6, freq="M")
    zone = ZoneInfo(LOCAL_ZONE)
    full = [
        p
        for p in targets
        if (p + 1).start_time.to_pydatetime().replace(tzinfo=zone) <= end
    ]
    if not full:
        raise RuntimeError(
            "The release covers no complete future calendar month for this issue."
        )
    start = full[0].start_time.date().isoformat()
    stop = full[-1].end_time.date().isoformat()
    result = _json(
        SEASONAL_URL,
        {
            "models": SEASONAL_MODEL,
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": stop,
            "timezone": LOCAL_ZONE,
            "daily": "rain_sum",
            "precipitation_unit": "mm",
        },
    )
    dates, daily, units = _daily(result, start, stop)
    grid_lat, grid_lon = _grid(result)
    # The forecast is a coarser ~36 km SEAS5 area grid, not the training grid.
    distance = np.hypot(
        (grid_lat - lat) * 111.32, (grid_lon - lon) * 111.32 * cos(radians(lat))
    )
    if distance > 55:
        raise RuntimeError(
            "The seasonal grid lies outside a plausible neighborhood of the city point."
        )
    vals = pd.Series(
        _values(daily, units, "rain_sum", len(dates), allow_null=True), index=dates
    )
    month_totals = {}
    for p, chunk in vals.groupby(vals.index.to_period("M")):
        if len(chunk) == p.days_in_month and chunk.notna().all():
            month_totals[str(p)] = float(chunk.sum())
    if not month_totals:
        raise RuntimeError(
            "SEAS5 daily rainfall is incomplete for every covered target month."
        )
    if _run(issue, _json(SEASONAL_METADATA)) != (initialized, available, end):
        raise RuntimeError(
            "SEAS5 changed release while reading this comparison. Retry after the update."
        )
    return grid_lat, grid_lon, month_totals


def seasonal_comparison(dataset_df: pd.DataFrame, city: str, issue_month) -> dict:
    """Return an external same-issue comparison or explicit unavailability.

    Keys in monthly_totals_mm are calendar target month strings (YYYY-MM).
    Missing months lie beyond verified complete coverage or contain missing data.
    """
    issue = _issue_period(issue_month)
    _, point = _city_data(dataset_df, city)
    summary = {
        "available": False,
        "model": "ECMWF SEAS5 ensemble mean",
        "source": "ECMWF via Open-Meteo",
        "source_url": SEASONAL_DOCS,
        "issue_month": str(issue),
        "initialized_at": None,
        "available_at": None,
        "grid_latitude": None,
        "grid_longitude": None,
        "monthly_totals_mm": {},
        "reason": None,
    }
    try:
        initialized, released, end = _run(issue, _json(SEASONAL_METADATA))
        summary.update(
            initialized_at=initialized.isoformat(), available_at=released.isoformat()
        )
        glat, glon, totals = _seasonal_months(
            *point[:2], issue, initialized, released, end
        )
        summary.update(
            available=True,
            grid_latitude=glat,
            grid_longitude=glon,
            monthly_totals_mm=dict(totals),
        )
    except RuntimeError as exc:
        summary["reason"] = str(exc)
    return summary
