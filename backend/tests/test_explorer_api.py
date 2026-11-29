"""Exercise monthly model routing, evidence and fallback with the real fitted models."""

from datetime import datetime
from unittest import TestCase
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services import monthly_explorer
from backend.app.services.explorer_models import explain_month

# The first issue after training has a complete origin window in the supplied CSV.
ISSUE = datetime(2026, 1, 2, tzinfo=ZoneInfo("Asia/Kolkata"))


class ExplorerApiTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app())
        cls.client.__enter__()
        cls.service = cls.client.app.state.explorer

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def request(self, family, month="2026-07", city="Pune"):
        with patch.object(monthly_explorer, "now_local", return_value=ISSUE):
            return self.client.post(
                "/api/explorer/prediction",
                json={
                    "family": family,
                    "target_month": month,
                    "city": city,
                },
            )

    def test_catalog_and_input_validation(self):
        with patch.object(monthly_explorer, "now_local", return_value=ISSUE):
            catalog = self.client.get("/api/explorer/catalog").json()
        self.assertEqual(len(catalog["locations"]), 24)
        self.assertEqual(catalog["months"][-1], {"target_month": "2027-01", "lead": 12})
        self.assertEqual(
            self.request("regression", city="Outside coverage").status_code, 422
        )
        self.assertEqual(self.request("ensemble", month="2027-02").status_code, 422)
        self.assertEqual(self.request("ensemble", month="2026-01").status_code, 422)
        self.assertEqual(self.request("unknown").status_code, 422)
        self.assertEqual(
            self.client.get("/api/explorer/backtests/regression/13").status_code, 422
        )

    def test_fitted_outputs_and_explanations(self):
        responses = {}
        for family in monthly_explorer.FAMILIES:
            response = self.request(family)
            self.assertEqual(response.status_code, 200, response.text[:300])
            row = response.json()
            self.assertEqual(
                (row["city"], row["issue_month"], row["target_month"], row["lead"]),
                ("Pune", "2026-01", "2026-07", 6),
            )
            self.assertEqual(len(row["reference"]["observations"]), 7)
            responses[family] = row
        ridge = responses["regression"]["output"]
        self.assertAlmostEqual(
            ridge["raw_mm"],
            ridge["baseline_mm"]
            + ridge["intercept_mm"]
            + sum(r["contribution_mm"] for r in ridge["contributions"]),
        )
        forest = responses["ensemble"]["output"]
        self.assertAlmostEqual(forest["raw_mm"], np.mean(forest["tree_outputs_mm"]))
        self.assertEqual(forest["regression_mm"], ridge["rainfall_mm"])
        classifier = responses["classification"]["output"]
        self.assertAlmostEqual(sum(classifier["probabilities"].values()), 1)
        self.assertEqual(
            classifier["label"],
            max(classifier["probabilities"], key=classifier["probabilities"].get),
        )
        self.assertEqual(
            responses["clustering"]["prediction_type"], "historical_analogues"
        )
        self.assertTrue(
            all(
                point["date"] < "2026"
                for point in responses["clustering"]["output"]["pca"]
            )
        )
        self.assertNotIn("rainfall_mm", responses["clustering"]["output"])

    def test_all_horizons_and_measured_confusion_counts(self):
        for family in monthly_explorer.FAMILIES[:3]:
            for lead in range(1, 13):
                response = self.client.get(f"/api/explorer/backtests/{family}/{lead}")
                self.assertEqual(response.status_code, 200)
                scores = response.json()
                self.assertEqual(scores["test"]["n"], 288)
                self.assertEqual(scores["validation"]["n"], 432)
                if family == "classification":
                    self.assertEqual(
                        np.sum(scores["confusion_matrix"]), scores["test"]["n"]
                    )
                    self.assertAlmostEqual(
                        np.trace(scores["confusion_matrix"]) / 288,
                        scores["test"]["accuracy"],
                    )

    def test_post_origin_observations_cannot_change_predictions(self):
        data = self.service.monthly[self.service.monthly.city == "Pune"].copy()
        # Give inference a copy of a genuine month after the permitted cutoff.
        extra = data.tail(1).assign(month="2026-03")
        args = (self.service.bundle, self.service.outlook.bundle)
        a = explain_month(*args, data, "Pune", "2026-01", 6)
        b = explain_month(*args, pd.concat([data, extra]), "Pune", "2026-01", 6)
        self.assertEqual(a, b)

    def test_missing_artifact_and_unavailable_origin(self):
        with patch.object(self.service, "bundle", None):
            self.assertEqual(self.request("regression").status_code, 503)
            self.assertEqual(self.request("clustering").status_code, 200)
        with patch.object(
            self.service,
            "inference",
            side_effect=ValueError("Incomplete monthly history."),
        ):
            result = self.request("classification").json()
            self.assertEqual(result["prediction_type"], "historical_reference")
            self.assertEqual(result["output"], {})
            self.assertIn("Incomplete", result["warnings"][0])
