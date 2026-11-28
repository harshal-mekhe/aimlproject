"""Scientific and API integration checks against the supplied master and saved outlook."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.services.monthly_training import aggregate_daily, predict_outlook


class MonthlyOutlookIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = TestClient(cls.app)
        cls.client.__enter__()
        cls.service = cls.app.state.outlook

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_real_totals_complete_months(self):
        ds = self.app.state.dataset
        days = ds.df.loc[(ds.df.city == "Pune") & ds.df.date.str.startswith("2024-02")]
        self.assertEqual(len(days), 29)
        monthly = aggregate_daily(days)
        self.assertAlmostEqual(monthly.rainfall_mm.item(), days.rainfall_mm.sum())
        self.assertTrue(aggregate_daily(days.iloc[1:]).empty)
        with self.assertRaises(ValueError):
            aggregate_daily(pd.concat([days, days.iloc[:1]]))
        unavailable = days.copy()
        unavailable.loc[days.index[0], "rainfall_mm"] = np.nan
        self.assertTrue(aggregate_daily(unavailable).empty)

    def test_fold_evidence_direct_targets_and_climatology(self):
        folder = Settings.from_environment().model_dir / "outlook"
        evidence = pd.read_csv(folder / "backtest_results.csv")
        actual = self.service.monthly.set_index(["city", "month"]).rainfall_mm
        for (split, cutoff), frame in evidence.groupby(["split", "fit_cutoff"]):
            self.assertTrue(frame.issue.min() > cutoff)
            self.assertTrue(frame.target.min() > frame.issue.min())
            self.assertEqual(set(frame.horizon), set(range(1, 13)))
            self.assertTrue(
                (
                    (
                        pd.PeriodIndex(frame.target, freq="M").asi8
                        - pd.PeriodIndex(frame.issue, freq="M").asi8
                    )
                    == frame.horizon
                ).all()
            )
            truth = [actual.loc[(c, m)] for c, m in zip(frame.city, frame.target)]
            np.testing.assert_allclose(frame.actual_mm, truth)
            monthly = self.service.monthly.loc[self.service.monthly.month <= cutoff]
            means = monthly.groupby(["city", monthly.month.str[-2:]]).rainfall_mm.mean()
            expected = [
                means.loc[(c, m[-2:])] for c, m in zip(frame.city, frame.target)
            ]
            np.testing.assert_allclose(frame.seasonal_mean, expected)
        test = evidence[evidence.split == "untouched_test"]
        self.assertEqual(test.target.min(), "2025-01")
        self.assertEqual(test.target.max(), "2025-12")
        for h, group in test.groupby("horizon"):
            scores = self.service.scores[int(h) - 1]
            error = group.selected - group.actual_mm
            self.assertAlmostEqual(error.abs().mean(), scores["mae"], places=6)
            self.assertAlmostEqual(np.sqrt((error**2).mean()), scores["rmse"], places=6)

    def test_reloaded_model_and_feature_cutoff(self):
        self.assertTrue(
            self.service.report["verification"]["ml_pipeline_reload_identical"]
        )
        p = (
            Settings.from_environment().model_dir
            / "outlook"
            / "aquasense_12_month_outlook.pkl"
        )
        loaded = joblib.load(p)
        clean = predict_outlook(loaded, self.service.monthly, "Pune", "2026-01")
        self.assertEqual(
            clean,
            predict_outlook(
                self.service.bundle, self.service.monthly, "Pune", "2026-01"
            ),
        )
        # A real observed month relabeled beyond the origin must never enter inputs.
        blocked = (
            self.service.monthly.loc[self.service.monthly.city == "Pune"].tail(1).copy()
        )
        blocked.loc[:, "month"] = "2026-03"
        self.assertEqual(
            clean,
            predict_outlook(
                loaded, pd.concat([self.service.monthly, blocked]), "Pune", "2026-01"
            ),
        )

    def test_all_locations_and_twelve_future_months(self):
        ls = self.client.get("/api/outlook/locations").json()
        self.assertEqual({r["city"] for r in ls}, self.app.state.dataset.cities)
        self.assertEqual(len(ls), 24)
        with (
            patch(
                "backend.app.services.outlook_service.recent_history",
                side_effect=RuntimeError("Recent archive unavailable"),
            ),
            patch(
                "backend.app.services.outlook_service.seasonal_comparison",
                return_value={
                    "monthly_totals_mm": {},
                    "reason": "No issued seasonal run",
                },
            ),
        ):
            for city in ls:
                res = self.client.post(
                    "/api/outlook/12-months", json={"city": city["city"]}
                )
                self.assertEqual(res.status_code, 200, res.text)
                body = res.json()
                self.assertEqual(len(body["months"]), 12)
                targets = (
                    pd.period_range(
                        pd.Period(body["forecast_origin"], freq="M") + 1,
                        periods=12,
                        freq="M",
                    )
                    .astype(str)
                    .tolist()
                )
                self.assertEqual(targets, [r["target_month"] for r in body["months"]])
                self.assertEqual(
                    body["annual"]["estimated_mm"],
                    sum(r["rainfall_mm"] for r in body["months"]),
                )
                self.assertTrue(
                    all(r["source_type"] == "climatology" for r in body["months"])
                )
                self.assertEqual(body["external"]["months"], [])
                self.assertTrue(all(r["reference_years"] == 7 for r in body["months"]))
        self.assertEqual(
            self.client.post(
                "/api/outlook/12-months", json={"city": "Unknown point"}
            ).status_code,
            422,
        )

    def test_metadata_and_daily_model_isolation(self):
        info = self.client.get("/api/outlook/model-info").json()
        self.assertEqual(info["monthly_totals"], 2016)
        self.assertEqual(info["training_examples"], 18864)
        scores = self.client.get("/api/outlook/backtest-results").json()
        self.assertEqual([s["lead"] for s in scores["leads"]], list(range(1, 13)))
        self.assertEqual(
            set(self.client.get("/api/health").json()["models"]),
            {"regression", "classification", "ensemble", "clustering"},
        )
        daily = self.client.post(
            "/api/predict/historical",
            json={"city": "Pune", "observation_date": "2025-07-15"},
        ).json()
        self.assertAlmostEqual(daily["regression"]["rainfall_mm"], 19.358, places=3)
