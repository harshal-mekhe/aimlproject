"""Acquire complete daily Open-Meteo archive inputs at a trained sampling point.

A current observation is the most recently completed local day in Maharashtra.
The following calendar day is its prediction date. Availability is checked for
each point and date. No forecasts or older observations fill archive gaps.
"""

from datetime import date, datetime, timedelta
from functools import lru_cache
from math import cos, isfinite, pi, sin
from zoneinfo import ZoneInfo

import httpx
import numpy as np
import pandas as pd

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
LOCAL_ZONE = "Asia/Kolkata"
DAYS = 14

# (Archive variable, original master CSV header, archive response unit).
DAILY_FIELDS = (
    ("rain_sum", "rainfall_mm", "mm"),
    ("temperature_2m_max", "temp_max_c", "°C"),
    ("temperature_2m_min", "temp_min_c", "°C"),
    ("temperature_2m_mean", "temp_mean_c", "°C"),
    ("relative_humidity_2m_mean", "humidity_mean_pct", "%"),
    ("pressure_msl_mean", "pressure_mean_hpa", "hPa"),
    ("wind_speed_10m_mean", "wind_mean_kmh", "km/h"),
    ("wind_speed_10m_max", "wind_max_kmh", "km/h"),
    ("cloud_cover_mean", "cloud_cover_mean_pct", "%"),
    ("et0_fao_evapotranspiration", "et0_mm", "mm"),
    ("shortwave_radiation_sum", "solar_radiation_mj_m2", "MJ/m²"),
    ("precipitation_hours", "precipitation_hours", "h"),
)


def latest_completed_day() -> date:
    return datetime.now(ZoneInfo(LOCAL_ZONE)).date() - timedelta(days=1)


@lru_cache(maxsize=48)
def _window(
    lat: float, lon: float, grid_lat: float, grid_lon: float, end: date
) -> pd.DataFrame:
    """Cache only complete, validated archive windows by coordinates and date."""
    start = end - timedelta(days=DAYS - 1)
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "timezone": LOCAL_ZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "daily": ",".join([f[0] for f in DAILY_FIELDS] + ["precipitation_sum"]),
    }
    try:
        response = httpx.get(
            ARCHIVE_URL, params=params, timeout=10.0, follow_redirects=False
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise RuntimeError(
            f"Open-Meteo archive unavailable for the 14 days ending {end}."
        ) from exc

    dates = [(start + timedelta(days=i)).isoformat() for i in range(DAYS)]
    if not isinstance(payload, dict) or payload.get("utc_offset_seconds") != 19800:
        raise RuntimeError(
            "The archive did not confirm the Maharashtra local day boundary."
        )
    daily, units = payload.get("daily"), payload.get("daily_units")
    if (
        not isinstance(daily, dict)
        or daily.get("time") != dates
        or not isinstance(units, dict)
    ):
        raise RuntimeError(
            f"The archive lacks 14 consecutive daily observations through {end}."
        )
    if units.get("time") != "iso8601":
        raise RuntimeError("Archive observation dates have unsupported units.")

    for field, expected in (("latitude", grid_lat), ("longitude", grid_lon)):
        actual = payload.get(field)
        if (
            not isinstance(actual, (float, int))
            or not isfinite(actual)
            or abs(actual - expected) > 0.0001
        ):
            raise RuntimeError(
                "The archive grid coordinates differ from the trained sampling point."
            )

    series = {}
    for variable, header, unit in (
        *DAILY_FIELDS,
        ("precipitation_sum", "precipitation_sum", "mm"),
    ):
        if units.get(variable) != unit:
            raise RuntimeError(
                f"The archive did not confirm {unit} units for {variable}."
            )
        raw = daily.get(variable)
        if (
            not isinstance(raw, list)
            or len(raw) != DAYS
            or any(
                isinstance(x, bool)
                or not isinstance(x, (float, int))
                or not isfinite(x)
                for x in raw
            )
        ):
            raise RuntimeError(
                f"Incomplete archived {variable} measurements during {start} to {end}."
            )
        series[header] = raw

    # The source CSV names the variable rainfall_mm, without identifying which
    # precipitation component was archived. Accept either convention only where
    # they give identical measurements (as observed at the sampled locations).
    if not np.allclose(
        series.pop("precipitation_sum"), series["rainfall_mm"], rtol=0, atol=1e-8
    ):
        raise RuntimeError(
            "Archive rain and total precipitation differ; the training rainfall definition is ambiguous for this period."
        )
    frame = pd.DataFrame(series, index=pd.DatetimeIndex(dates, name="date"))
    if (
        (
            frame[
                [
                    "rainfall_mm",
                    "wind_mean_kmh",
                    "wind_max_kmh",
                    "solar_radiation_mj_m2",
                ]
            ]
            < 0
        )
        .any()
        .any()
    ):
        raise RuntimeError(
            "The archive contains invalid negative rainfall, wind or radiation."
        )
    if not (
        frame["humidity_mean_pct"].between(0, 100).all()
        and frame["cloud_cover_mean_pct"].between(0, 100).all()
        and frame["precipitation_hours"].between(0, 24).all()
        and (frame["temp_min_c"] <= frame["temp_max_c"]).all()
    ):
        raise RuntimeError(
            "The archive contains weather values outside the supported measurement ranges."
        )
    return frame


def _features(
    window: pd.DataFrame,
    city: str,
    lat: float,
    lon: float,
    grid_lat: float,
    grid_lon: float,
) -> pd.DataFrame:
    """Reproduce the master dataset's city-local, observation-day-inclusive windows."""
    observation_date = window.index[-1].date()
    target = observation_date + timedelta(days=1)
    month = observation_date.month
    angle = 2 * pi * target.timetuple().tm_yday / 365.25
    rain = window["rainfall_mm"]
    row = window.iloc[-1].to_dict()
    row.update(
        city=city,
        date=observation_date.isoformat(),
        target_date=target.isoformat(),
        latitude_requested=lat,
        longitude_requested=lon,
        latitude_grid=grid_lat,
        longitude_grid=grid_lon,
        source_type="Open-Meteo Historical Archive · gridded daily estimates",
        year=observation_date.year,
        month=month,
        day_of_year=observation_date.timetuple().tm_yday,
        day_of_week=observation_date.weekday(),
        season=(
            "Winter"
            if month in (12, 1, 2)
            else "Summer"
            if month <= 5
            else "Monsoon"
            if month <= 9
            else "Post-monsoon"
        ),
        is_monsoon=int(6 <= month <= 9),
        is_rainy_today=int(rain.iloc[-1] >= 1),
        temp_range_c=row["temp_max_c"] - row["temp_min_c"],
        prev_day_rainfall_mm=rain.iloc[-2],
        rain_3d_sum_mm=rain.tail(3).sum(),
        rain_7d_sum_mm=rain.tail(7).sum(),
        rain_14d_sum_mm=rain.tail(14).sum(),
        rain_7d_avg_mm=rain.tail(7).mean(),
        rainy_days_prev7d=int((rain.tail(7) >= 1).sum()),
        temp_7d_mean_c=window["temp_mean_c"].tail(7).mean(),
        humidity_7d_mean_pct=window["humidity_mean_pct"].tail(7).mean(),
        target_day_sin=sin(angle),
        target_day_cos=cos(angle),
    )
    return pd.DataFrame([row])


def get_current(master_dataframe: pd.DataFrame, city: str) -> pd.DataFrame:
    """Return one genuine latest-complete-day record, or an actionable availability error."""
    coords = [
        "latitude_requested",
        "longitude_requested",
        "latitude_grid",
        "longitude_grid",
    ]
    if not {"city", *coords}.issubset(master_dataframe.columns):
        raise ValueError(
            "The master dataset lacks the city sampling coordinates for current weather."
        )
    points = master_dataframe.loc[
        master_dataframe["city"] == city, coords
    ].drop_duplicates()
    if points.empty:
        raise ValueError(f"Unsupported location: {city}.")
    if len(points) != 1 or not np.isfinite(points.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Sampling coordinates for {city} are incomplete or ambiguous."
        )
    lat, lon, grid_lat, grid_lon = map(float, points.iloc[0])
    day = latest_completed_day()
    frame = _window(lat, lon, grid_lat, grid_lon, day)
    if day != latest_completed_day():
        raise RuntimeError(
            "The local date changed during retrieval. Request the latest completed observation again."
        )
    observation = _features(frame, city, lat, lon, grid_lat, grid_lon)
    observation.attrs["rainfall_history"] = [
        {"date": stamp.date().isoformat(), "rainfall_mm": float(amount)}
        for stamp, amount in frame["rainfall_mm"].items()
    ]
    return observation
