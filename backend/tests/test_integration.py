"""Integration tests use the real CSVs and fitted pipelines in the configured directories."""

from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
import sklearn

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.dataset_service import TARGETS
from backend.app.services.weather_service import (
    latest_completed_day,
    _features,
    DAILY_FIELDS,
)


class HistoricalIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = TestClient(cls.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_master_and_supervised(self):
        s = self.client.get("/api/dataset/summary").json()
        self.assertEqual(
            (s["records"], s["columns"], s["locations"], s["from"], s["to"]),
            (61368, 40, 24, "2019-01-01", "2025-12-31"),
        )
        self.assertEqual(s["supervised_records"], 61344)
        self.assertEqual(s["missing"], 1152)
        self.assertEqual(s["duplicate_city_dates"], 0)
        self.assertEqual(len(self.client.get("/api/locations").json()), 24)
        self.assertEqual(
            len(self.client.get("/api/dataset/columns").json()["columns"]), 40
        )

    def test_real_preview_and_charts(self):
        response = self.client.get(
            "/api/dataset/preview",
            params={
                "city": "Pune",
                "start": "2025-07-15",
                "end": "2025-07-17",
                "sort": "date",
                "direction": "desc",
                "page_size": 1,
                "page": 2,
            },
        )
        self.assertEqual(response.json()["total"], 3)
        self.assertEqual(response.json()["rows"][0]["date"], "2025-07-16")
        charts = self.client.get("/api/dataset/charts", params={"city": "Pune"}).json()
        self.assertEqual(len(charts["monthly_totals"]), 84)
        self.assertEqual(len(charts["daily"]), 2557)
        self.assertIn("rainfall_mm", charts["correlations"])
        self.assertEqual(sum(i["value"] for i in charts["distribution"]), 2557)
        self.assertEqual(
            self.client.get("/api/dataset/preview?sort=unknown").status_code, 422
        )

    def test_fitted_schema_and_versions(self):
        models = self.app.state.models
        self.assertEqual(sklearn.__version__, "1.8.0")
        for kind in ("regression", "classification", "clustering"):
            self.assertIn(kind, models.pipelines)
        for kind, pipe in models.pipelines.items():
            self.assertEqual(models.features[kind], list(pipe.feature_names_in_))
            self.assertFalse(set(models.features[kind]) & TARGETS)
        self.assertEqual(len(models.features["clustering"]), 13)
        self.assertEqual(len(models.features["regression"]), 27)
        self.assertEqual(models.pipelines["classification"][-1].n_neighbors, 21)

    def test_pune_prediction_against_independent_rows(self):
        response = self.client.post(
            "/api/predict/historical",
            json={"city": "Pune", "observation_date": "2025-07-15"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        r = response.json()
        ds = self.app.state.dataset
        row = ds.df[(ds.df.city == "Pune") & (ds.df.date == "2025-07-15")]
        actual = ds.df.loc[
            (ds.df.city == "Pune") & (ds.df.date == "2025-07-16"), "rainfall_mm"
        ].item()
        self.assertEqual(actual, r["actual_rainfall_mm"])
        self.assertEqual(r["period"], "Held-out 2025 target")
        for kind, pipe in self.app.state.models.pipelines.items():
            X = row.loc[:, pipe.feature_names_in_]
            direct = pipe.predict(X)[0]
            if kind in ("regression", "ensemble"):
                self.assertTrue(np.isfinite(direct))
                self.assertAlmostEqual(r[kind]["raw_mm"], direct)
                self.assertAlmostEqual(r[kind]["error_mm"], max(0.0, direct) - actual)
            if kind == "classification":
                self.assertEqual(r[kind]["rain"], bool(direct))
                self.assertAlmostEqual(
                    r[kind]["probability"],
                    pipe.predict_proba(X)[0, list(pipe.classes_).index(1)],
                )
            if kind == "clustering":
                self.assertEqual(r[kind]["cluster_id"], str(direct))
                self.assertEqual(
                    r[kind]["label"], self.app.state.models.labels[str(direct)]
                )
        if "ensemble" not in self.app.state.models.pipelines:
            self.assertIsNone(r["ensemble"])
            self.assertIn("ensemble", r["issues"])
        self.assertFalse(set(r["observation"]["values"]) & TARGETS)

    def test_boundary_dates_and_imputation(self):
        def run(day):
            return self.client.post(
                "/api/predict/historical",
                json={"city": "Pune", "observation_date": day},
            ).json()

        self.assertIsNone(run("2025-12-31")["actual_rainfall_mm"])
        self.assertEqual(run("2024-12-31")["period"], "Held-out 2025 target")
        self.assertEqual(
            run("2023-12-31")["period"], "Pre-test training / validation period"
        )
        self.assertIsNotNone(run("2019-01-01")["regression"])
        model = self.app.state.models
        row = self.app.state.dataset.row("Pune", "2025-07-15").drop(
            columns=["temp_mean_c"]
        )
        with self.assertRaisesRegex(ValueError, "Missing required features"):
            model.frame("regression", row)

    def test_validation_and_coverage(self):
        for day, city, status in [
            ("2025-02-30", "Pune", 422),
            ("2018-01-01", "Pune", 404),
            ("2025-07-15", "Unsupported district", 422),
        ]:
            r = self.client.post(
                "/api/predict/historical", json={"city": city, "observation_date": day}
            )
            self.assertEqual(r.status_code, status)
        self.assertEqual(
            self.client.post(
                "/api/predict/current", json={"city": "Outside dataset"}
            ).status_code,
            422,
        )
        # Availability failures must not substitute a historical row.
        with patch(
            "backend.app.main.get_current",
            side_effect=RuntimeError("Incomplete archive window"),
        ):
            r = self.client.post("/api/predict/current", json={"city": "Pune"})
            self.assertEqual(r.status_code, 503)
            self.assertIn("Incomplete", r.json()["detail"]["message"])

    def test_current_features_match_historical_reference(self):
        import pandas as pd

        ds = self.app.state.dataset
        d = ds.df.loc[ds.df.city == "Pune"].set_index("date").sort_index()
        end = "2025-07-15"
        recent = d.loc[:end].tail(14)
        window = recent[[header for _, header, _ in DAILY_FIELDS]].copy()
        window.index = pd.to_datetime(window.index)
        ref = d.loc[end]
        frame = _features(
            window,
            "Pune",
            ref.latitude_requested,
            ref.longitude_requested,
            ref.latitude_grid,
            ref.longitude_grid,
        )
        for f in self.app.state.models.features["regression"]:
            if f == "city":
                self.assertEqual(frame.iloc[0][f], "Pune")
            else:
                self.assertAlmostEqual(frame.iloc[0][f], ref[f], places=9, msg=f)

    def test_metrics_and_matrix(self):
        reports = self.client.get("/api/models").json()
        self.assertEqual(
            sum(map(sum, reports["classification"]["confusion_matrix"])), 8760
        )
        self.assertEqual(reports["classification"]["provenance"]["observations"], 8760)
        self.assertIn("pca", reports["clustering"]["charts"])
        self.assertGreater(
            len(reports["regression"]["charts"]["actual_predicted"]["points"]), 300
        )
        self.assertLess(
            reports["clustering"]["centroid_rainfall_mm"]["0"],
            reports["clustering"]["centroid_rainfall_mm"]["1"],
        )

    def test_restart_and_missing_artifacts(self):
        settings = Settings.from_environment()
        with TemporaryDirectory() as empty:
            missing = Settings(Path(empty), Path(empty), [])
            with TestClient(create_app(missing)) as c:
                self.assertFalse(c.get("/api/health").json()["dataset_available"])
                self.assertEqual(c.get("/api/dataset/summary").status_code, 503)
            with TestClient(
                create_app(Settings(settings.data_dir, Path(empty), []))
            ) as c:
                self.assertFalse(any(c.get("/api/health").json()["models"].values()))
                self.assertEqual(
                    c.post(
                        "/api/predict/historical",
                        json={"city": "Pune", "observation_date": "2025-07-15"},
                    ).status_code,
                    503,
                )
        with TestClient(create_app(settings)) as fresh:
            self.assertEqual(
                fresh.get("/api/health").json()["models"],
                self.client.get("/api/health").json()["models"],
            )
            r = fresh.post(
                "/api/predict/historical",
                json={"city": "Pune", "observation_date": "2025-07-15"},
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(
                r.json()["regression"],
                self.client.post(
                    "/api/predict/historical",
                    json={"city": "Pune", "observation_date": "2025-07-15"},
                ).json()["regression"],
            )


if __name__ == "__main__":
    unittest.main()
