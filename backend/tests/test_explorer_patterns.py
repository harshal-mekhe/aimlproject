"""Verify the evidence returned by the historical analogue service against real data."""

import json
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from backend.app.config import Settings
from backend.app.services.dataset_service import DatasetService
from backend.app.services.explorer_patterns import historical_patterns
from backend.app.services.model_service import ModelService


class HistoricalPatternTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings = Settings.from_environment()
        cls.dataset = DatasetService(settings.data_dir)
        cls.models = ModelService(settings.model_dir, cls.dataset)
        cls.reference = historical_patterns(cls.dataset, cls.models, "Pune", 10)
        cls.pune = cls.dataset.df.loc[cls.dataset.df.city.eq("Pune")].copy()
        cls.octobers = cls.pune.loc[cls.pune.date.str[5:7].eq("10")].sort_values("date")

    def test_all_assignments_match_saved_model_and_distances(self):
        result = self.reference
        self.assertTrue(result["available"])
        points = result["pca"]
        rows = self.octobers
        self.assertEqual(len(points), len(rows))
        self.assertEqual([p["date"] for p in points], rows.date.tolist())
        x = self.models.frame("clustering", rows)
        pipeline = self.models.pipelines["clustering"]
        labels = pipeline.predict(x)
        distances = pipeline.transform(x)
        self.assertEqual([p["cluster_id"] for p in points], [str(i) for i in labels])
        for idx, p in enumerate(points):
            self.assertEqual(p["label"], self.models.labels[str(labels[idx])])
            np.testing.assert_allclose(
                list(p["centroid_distances"].values()), distances[idx, :]
            )
            self.assertAlmostEqual(p["distance"], distances[idx, labels[idx]])

    def test_pca_uses_common_axes_across_the_city(self):
        july = historical_patterns(self.dataset, self.models, "Pune", 7)
        np.testing.assert_allclose(
            july["pca_variance_ratio"], self.reference["pca_variance_ratio"]
        )
        self.assertGreater(sum(july["pca_variance_ratio"]), 0)
        self.assertLessEqual(sum(july["pca_variance_ratio"]), 1)
        for a, b in zip(july["clusters"], self.reference["clusters"]):
            np.testing.assert_allclose(
                [a["centroid_pc1"], a["centroid_pc2"]],
                [b["centroid_pc1"], b["centroid_pc2"]],
            )
        json.dumps(july, allow_nan=False)

    def test_real_monthly_profiles_and_distance_ordering(self):
        result = self.reference
        years = self.octobers.groupby(self.octobers.date.str[:4])
        order = result["analogues"]
        self.assertEqual(len(order), len(years))
        fields = result["distance_features"]
        matrix = []
        for match in order:
            rows = years.get_group(str(match["year"]))
            profile = match["profile"]
            self.assertAlmostEqual(profile["rainfall_total_mm"], rows.rainfall_mm.sum())
            self.assertEqual(profile["rain_days"], rows.rainfall_mm.ge(1).sum())
            self.assertAlmostEqual(
                profile["mean_pressure_hpa"], rows.pressure_mean_hpa.mean()
            )
            self.assertEqual(sum(match["cluster_counts"].values()), len(rows))
            matrix.append([profile[k] for k in fields])
        values = np.asarray(matrix)
        midpoint = np.median(values, axis=0)
        recomputed = np.sqrt(
            np.mean(np.square((values - midpoint) / np.std(values, axis=0)), axis=1)
        )
        np.testing.assert_allclose([row["distance"] for row in order], recomputed)
        self.assertTrue((np.diff(recomputed) >= 0).all())

    def test_cluster_profiles_bins_and_seasons_conserve_observation_counts(self):
        result = self.reference
        self.assertEqual(
            sum(c["days"] for c in result["clusters"]), result["observed_days"]
        )
        self.assertEqual(
            sum(b["days"] for b in result["rainfall_distribution"]), len(self.octobers)
        )
        self.assertEqual(
            sum(s["days"] for s in result["seasonal_patterns"]), len(self.pune)
        )
        for s in result["seasonal_patterns"]:
            self.assertEqual(sum(s["cluster_counts"].values()), s["days"])
        for cluster in result["clusters"]:
            cid = cluster["cluster_id"]
            self.assertAlmostEqual(
                cluster["centroid_profile"]["rainfall_mm"],
                self.models.centroid_rainfall[cid],
            )
            self.assertEqual(
                sum(b["days"] for b in cluster["rainfall_distribution"]),
                cluster["days"],
            )
            raw_rain = [
                p["rainfall_mm"] for p in result["pca"] if p["cluster_id"] == cid
            ]
            if len(raw_rain):
                self.assertAlmostEqual(
                    cluster["observed_profile"]["rainfall_mm"], np.mean(raw_rain)
                )

    def test_partial_month_exclusion_and_historical_cutoff(self):
        shortened = SimpleNamespace(df=self.pune.loc[~self.pune.date.eq("2024-10-02")])
        partial = historical_patterns(
            shortened, None, "Pune", 10, through_date="2025-10-15"
        )
        self.assertNotIn(2024, partial["years"])
        self.assertNotIn(2025, partial["years"])
        self.assertEqual(partial["through_date"], "2023-10-31")
        leap = historical_patterns(self.dataset, None, "Pune", 2)
        self.assertEqual(leap["observed_days"], 7 * 28 + 2)

    def test_explorer_handles_unavailable_model_and_invalid_selection(self):
        no_model = historical_patterns(self.dataset, None, "Pune", 10)
        self.assertFalse(no_model["available"])
        self.assertTrue(no_model["analogues"])
        self.assertFalse(no_model["clusters"])
        self.assertFalse(no_model["pca"])
        self.assertIn("unavailable", no_model["reason"])
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            historical_patterns(self.dataset, self.models, "Unknown location", 10)
        for month in [0, 13, True, 7.5]:
            with self.assertRaisesRegex(ValueError, "Calendar month"):
                historical_patterns(self.dataset, self.models, "Pune", month)


if __name__ == "__main__":
    unittest.main()
