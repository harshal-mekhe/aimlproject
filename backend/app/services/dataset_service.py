import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..schemas import problem

TARGETS = {"next_day_rainfall_mm", "next_day_rain_flag"}
ROLES = {
    "city": "city",
    "date": "date",
    "rainfall_mm": "rainfall",
    "temp_mean_c": "temperature",
    "humidity_mean_pct": "humidity",
    "pressure_mean_hpa": "pressure",
    "wind_mean_kmh": "wind",
    "season": "season",
    "prev_day_rainfall_mm": "rainfall_lag",
    "rain_7d_sum_mm": "rolling_rainfall",
    **dict.fromkeys(TARGETS, "target"),
}
# Descriptions refer to source fields or reproducible calculations, not measured feature importance.
DESCRIPTIONS = {
    "date": "Local calendar date of the historical observation.",
    "city": "Name of the selected city-coordinate sampling location.",
    "source_type": "Weather data provenance recorded in the master file.",
    "rainfall_mm": "Accumulated precipitation at the sampled grid point for the observation day.",
    "target_date": "Calendar day immediately following the observation.",
    "next_day_rainfall_mm": "Observed next-day rainfall used only for retrospective evaluation.",
    "next_day_rain_flag": "Evaluation label indicating next-day rainfall of at least 1 mm.",
    "rainy_days_prev7d": "Count of days with at least 1 mm in the seven-day window ending on this date.",
    "target_day_sin": "Sine of the next calendar day's seasonal angle, with a 365.25-day period.",
    "target_day_cos": "Cosine of the next calendar day's seasonal angle, with a 365.25-day period.",
    "et0_mm": "Reference evapotranspiration over the observation day.",
    "is_monsoon": "Calendar indicator for the June–September monsoon.",
    "prev_day_rainfall_mm": "Rainfall on the preceding calendar day at the same location.",
}
UNITS = {"mm": "mm", "kmh": "km/h", "c": "°C", "pct": "%", "hpa": "hPa"}
MASTER = "aquasense_master_daily.csv"
SUPERVISED = "aquasense_supervised_training.csv"


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=15))


class DatasetService:
    def __init__(self, directory: Path):
        self.path = directory / MASTER
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            headers = next(csv.reader(source), [])
        if (
            not headers
            or any(not h.strip() for h in headers)
            or len(set(headers)) != len(headers)
        ):
            raise ValueError("Every master CSV column needs a unique non-empty header.")
        self.df = pd.read_csv(self.path, low_memory=False)
        schema_file = directory / "feature_schema.json"
        self.training_schema = (
            json.loads(schema_file.read_text(encoding="utf-8-sig"))
            if schema_file.exists()
            else {}
        )
        predictors = self.training_schema.get(
            "feature_numeric", []
        ) + self.training_schema.get("feature_categorical", [])
        required = {
            "city",
            "date",
            "target_date",
            "rainfall_mm",
            "latitude_requested",
            "longitude_requested",
            "source_type",
            *TARGETS,
            *predictors,
        }
        missing = required.difference(self.df.columns)
        if missing or self.df.empty:
            raise ValueError(
                f"Master dataset empty or missing required columns: {', '.join(sorted(missing))}"
            )
        if self.df[["city", "date", "rainfall_mm"]].isna().any().any():
            raise ValueError("City, date and observed rainfall are required.")
        if self.df.duplicated(["city", "date"]).any():
            raise ValueError("Duplicate city-date observations in the master CSV.")
        for column in ("date", "target_date"):
            parsed = pd.to_datetime(self.df[column], format="%Y-%m-%d", errors="raise")
            if not parsed.dt.strftime("%Y-%m-%d").eq(self.df[column]).all():
                raise ValueError(f"{column} must use YYYY-MM-DD.")
        if (
            not (pd.to_datetime(self.df.date) + pd.Timedelta(days=1))
            .dt.strftime("%Y-%m-%d")
            .eq(self.df.target_date)
            .all()
        ):
            raise ValueError("Prediction targets must refer to the next calendar day.")
        for name in set(self.training_schema.get("feature_numeric", [])) | {
            "rainfall_mm",
            *TARGETS,
        }:
            self.df[name] = pd.to_numeric(self.df[name], errors="raise")
        if (
            np.isinf(self.df.select_dtypes(include="number")).any().any()
            or (self.df.rainfall_mm < 0).any()
        ):
            raise ValueError("Nonfinite measurements or negative observed rainfall.")
        self.index = self.df.set_index(["city", "date"], drop=False).sort_index()
        following = self.index.rainfall_mm.reindex(
            pd.MultiIndex.from_frame(self.df[["city", "target_date"]])
        ).to_numpy()
        if not np.allclose(following, self.df.next_day_rainfall_mm, equal_nan=True):
            raise ValueError(
                "Next-day targets disagree with the actual following observations."
            )
        flags = np.where(np.isnan(following), np.nan, (following >= 1).astype(float))
        if not np.allclose(flags, self.df.next_day_rain_flag, equal_nan=True):
            raise ValueError("Rain-class targets disagree with the 1 mm threshold.")
        self.locations = records(
            self.df[["city", "latitude_requested", "longitude_requested"]]
            .drop_duplicates()
            .sort_values("city")
        )
        if len(self.locations) != self.df.city.nunique():
            raise ValueError("A city has inconsistent sampling coordinates.")
        self.cities = {r["city"] for r in self.locations}
        self.source = self.training_schema.get(
            "source", ", ".join(self.df.source_type.dropna().unique())
        )
        self.schema = {
            "source": self.source,
            "columns": [self.describe(n) for n in self.df.columns],
        }
        supervised = directory / SUPERVISED
        self.supervised_count = None
        if supervised.exists():
            actual = (
                pd.read_csv(supervised, low_memory=False)
                .sort_values(["city", "date"])
                .reset_index(drop=True)
            )
            expected = (
                self.df.dropna(subset=list(TARGETS))
                .sort_values(["city", "date"])
                .reset_index(drop=True)
            )
            if not expected.columns.equals(actual.columns) or len(actual) != len(
                expected
            ):
                raise ValueError(
                    "Supervised CSV must match the known-target subset of the master."
                )
            try:
                pd.testing.assert_frame_equal(
                    expected, actual, check_dtype=False, rtol=1e-10, atol=1e-10
                )
            except AssertionError as exc:
                raise ValueError(
                    "Supervised CSV contains observations inconsistent with the master."
                ) from exc
            self.supervised_count = len(actual)
        missing_counts = self.df.isna().sum()
        self.summary = {
            "records": len(self.df),
            "columns": len(self.df.columns),
            "locations": len(self.locations),
            "from": self.df.date.min(),
            "to": self.df.date.max(),
            "source": self.source,
            "missing": int(missing_counts.sum()),
            "missing_by_column": missing_counts.to_dict(),
            "duplicate_city_dates": 0,
            "supervised_records": self.supervised_count,
            "rainfall_mean_mm": float(self.df.rainfall_mm.mean()),
            "rainfall_max_mm": float(self.df.rainfall_mm.max()),
            "rain_days": int((self.df.rainfall_mm >= 1).sum()),
        }

    def describe(self, name):
        label = name.replace("_", " ").capitalize()
        numeric = pd.api.types.is_numeric_dtype(self.df[name])
        unit = UNITS.get(name.split("_")[-1])
        if name == "solar_radiation_mj_m2":
            unit = "MJ/m²"
        group = "Weather observations"
        if name in TARGETS:
            group = "Next-day prediction targets"
        elif name.endswith(("_sum_mm", "_avg_mm")) or "7d" in name:
            group = "Rolling statistics"
        elif name.startswith("prev_day"):
            group = "Historical rainfall lags"
        elif name in ("city", "date") or name.startswith(("latitude", "longitude")):
            group = "Location and date"
        elif name in (
            "season",
            "is_monsoon",
            "month",
            "year",
            "day_of_year",
            "day_of_week",
        ) or name.startswith("target_day"):
            group = "Seasonal features"
        elif name.startswith("wind"):
            group = "Wind"
        elif name.startswith("temp"):
            group = "Temperature"
        elif name.startswith("humidity"):
            group = "Humidity"
        elif name.startswith("pressure"):
            group = "Atmospheric pressure"
        elif name.startswith(("rain", "precipitation", "is_rainy")):
            group = "Rainfall"
        return {
            "name": name,
            "label": label,
            "type": "date"
            if name in {"date", "target_date"}
            else "number"
            if numeric
            else "string",
            "group": group,
            "description": DESCRIPTIONS.get(
                name, f"{label} recorded in the master CSV."
            ),
            **({"role": ROLES[name]} if name in ROLES else {}),
            **({"unit": unit} if unit else {}),
        }

    def check_city(self, city):
        if city not in self.cities:
            raise problem(
                422,
                "unsupported_location",
                f"{city} is outside the trained city-coordinate coverage.",
            )

    def row(self, city, day):
        self.check_city(city)
        key = (city, str(day))
        if key not in self.index.index:
            raise problem(
                404, "missing_features", f"No weather observation for {city} on {day}."
            )
        return self.index.loc[[key]].reset_index(drop=True)

    def outcome(self, city, day):
        key = (city, str(date.fromisoformat(str(day)) + timedelta(days=1)))
        return (
            float(self.index.at[key, "rainfall_mm"])
            if key in self.index.index
            else None
        )

    def charts(self, city=None):
        if city:
            self.check_city(city)
        d = self.df if not city else self.df[self.df.city == city]

        def grouped(key, op):
            agg = d.groupby(key).rainfall_mm.agg(op)
            return [{"name": str(k), "value": float(v)} for k, v in agg.items()]

        daily = d.sort_values(["city", "date"])
        levels = pd.cut(d.rainfall_mm, [0, 1, 5, 10, 25, 50, np.inf], right=False)
        return {
            "daily": records(daily[["city", "date", "rainfall_mm"]]),
            "monthly_totals": records(
                d.assign(month=d.date.str[:7])
                .groupby(["city", "month"], as_index=False)
                .rainfall_mm.sum()
            ),
            "temperature": records(daily[["city", "date", "temp_mean_c"]])
            if "temp_mean_c" in d
            else [],
            "distribution": [
                {"name": str(k), "value": int(v)}
                for k, v in levels.value_counts(sort=False).items()
            ],
            "city_mean_daily": grouped("city", "mean"),
            "season_mean_daily": grouped("season", "mean") if "season" in d else [],
            "correlations": json.loads(
                d.select_dtypes(include="number").corr().to_json()
            ),
        }
