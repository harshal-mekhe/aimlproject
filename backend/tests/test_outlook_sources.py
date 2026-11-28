"""Offline tests use actual master rows. Set AQUASENSE_TEST_NETWORK=1 for live checks."""

import os
import unittest
from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from backend.app.config import Settings
from backend.app.services import outlook_sources as sources


class MonthlySources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_csv(
            Settings.from_environment().data_dir / "aquasense_master_daily.csv"
        )
        cls.pune = cls.df.loc[cls.df.city.eq("Pune")].copy()
        cls.point = tuple(cls.pune.iloc[0][sources.COORDS].astype(float))

    def setUp(self):
        sources._archive_daily.cache_clear()
        sources._seasonal_months.cache_clear()

    def test_cutoff_and_monthly_sums_are_exact(self):
        expected = self.pune.copy()
        expected.index = pd.to_datetime(expected.date)
        expected = (
            expected.loc["2024-10-01":"2025-10-31", "rainfall_mm"].resample("MS").sum()
        )
        with patch.object(
            sources, "_json", side_effect=AssertionError("Unneeded network access")
        ):
            actual = sources.recent_history(self.pune, "Pune", "2025-11")
        self.assertEqual(
            actual.index.astype(str).tolist(), expected.index.strftime("%Y-%m").tolist()
        )
        np.testing.assert_allclose(actual, expected)
        self.assertEqual(actual.attrs["archive_days"], 0)

    def test_missing_day_repaired_only_from_genuine_archive_row(self):
        day = "2025-07-15"
        row = self.pune.loc[self.pune.date.eq(day)].iloc[0]
        partial = self.pune.drop(index=row.name)
        day_record = pd.Series([float(row.rainfall_mm)], index=pd.DatetimeIndex([day]))
        with patch.object(sources, "_archive_daily", return_value=day_record) as fetch:
            history = sources.recent_history(partial, "Pune", "2025-11")
        self.assertEqual(fetch.call_args.args[1:], (day, day))
        self.assertEqual(history.attrs["archive_days"], 1)
        np.testing.assert_allclose(
            history, sources.recent_history(self.pune, "Pune", "2025-11")
        )

    def test_duplicate_origin_observations_rejected(self):
        duplicate = self.pune.loc[self.pune.date.eq("2025-07-15")]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sources.recent_history(
                pd.concat([self.pune, duplicate], ignore_index=True), "Pune", "2025-11"
            )

    def test_changed_archive_grid_or_units_rejected(self):
        row = self.pune.loc[self.pune.date.eq("2025-07-15")].iloc[0]
        body = {
            "latitude": self.point[2],
            "longitude": self.point[3],
            "utc_offset_seconds": 19800,
            "daily_units": {
                "time": "iso8601",
                "rain_sum": "mm",
                "precipitation_sum": "mm",
            },
            "daily": {
                "time": [row.date],
                "rain_sum": [row.rainfall_mm],
                "precipitation_sum": [row.rainfall_mm],
            },
        }
        with patch.object(sources, "_json", return_value=body):
            body["daily_units"]["rain_sum"] = "inch"
            with self.assertRaisesRegex(RuntimeError, "millimetres"):
                sources._archive_daily(self.point, row.date, row.date)
            body["daily_units"]["rain_sum"] = "mm"
            body["latitude"] = 0.0
            with self.assertRaisesRegex(RuntimeError, "grid"):
                sources._archive_daily(self.point, row.date, row.date)

    def test_external_release_must_match_issue(self):
        # Genuine November 2026 SEAS5 ensemble-mean metadata returned by the live provider.
        meta = {
            "last_run_initialisation_time": 1793491200,
            "last_run_availability_time": 1793884014,
            "data_end_time": 1812088800,
            "temporal_resolution_seconds": 21600,
        }
        with patch.object(sources, "_json", return_value=meta):
            external = sources.seasonal_comparison(self.df, "Pune", "2025-11")
        self.assertFalse(external["available"])
        self.assertEqual(external["monthly_totals_mm"], {})
        self.assertIn("different issue month", external["reason"])

    def test_partial_ensemble_month_excluded_without_zero_imputation(self):
        # Exercise the aggregation using real CSV measurements as parser fixtures.
        # These measurements are never installed or served as provider forecasts.
        origin = pd.Period("2025-01", "M")
        init = pd.Timestamp("2025-01-01", tz="UTC").to_pydatetime()
        available = init + timedelta(days=5)
        end = pd.Timestamp("2025-04-03", tz="UTC").to_pydatetime()
        span = self.pune.loc[self.pune.date.between("2025-02-01", "2025-03-31")]
        rain = span.rainfall_mm.tolist()
        rain[0] = None
        payload = {
            "latitude": self.point[0],
            "longitude": self.point[1],
            "utc_offset_seconds": 19800,
            "daily_units": {"time": "iso8601", "rain_sum": "mm"},
            "daily": {"time": span.date.tolist(), "rain_sum": rain},
        }
        meta = {
            "last_run_initialisation_time": init.timestamp(),
            "last_run_availability_time": available.timestamp(),
            "data_end_time": end.timestamp(),
            "temporal_resolution_seconds": 21600,
        }
        with patch.object(sources, "_json", side_effect=[payload, meta]):
            totals = sources._seasonal_months(
                *self.point[:2], origin, init, available, end
            )[2]
        self.assertEqual(list(totals), ["2025-03"])
        self.assertAlmostEqual(
            totals["2025-03"],
            span.loc[span.date.str.startswith("2025-03"), "rainfall_mm"].sum(),
        )

    @unittest.skipUnless(
        os.getenv("AQUASENSE_TEST_NETWORK") == "1", "optional live Open-Meteo sources"
    )
    def test_real_current_history_and_optional_external_comparison(self):
        current = pd.Period(pd.Timestamp.now(tz="Asia/Kolkata").date(), freq="M")
        series = sources.recent_history(self.df, "Pune", current)
        self.assertEqual(len(series), 13)
        self.assertEqual(series.index[-1], current - 1)
        external = sources.seasonal_comparison(self.df, "Pune", current)
        if external["available"]:
            for month, total in external["monthly_totals_mm"].items():
                self.assertGreater(pd.Period(month, "M"), current)
                self.assertLessEqual(pd.Period(month, "M"), current + 6)
                self.assertGreaterEqual(total, 0.0)
        else:
            self.assertTrue(external["reason"])


if __name__ == "__main__":
    unittest.main()
