"""Light smoke-tests covering ingestion, pipeline, clustering, and tree models.

Run with: python -m unittest tests.test_smoke
(They use small synthetic inputs to keep runtime under ~30s on a laptop.)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.analytics.prediction_models import (  # noqa: E402
    build_classification_features, train_gradient_boosting, train_random_forest,
)
from src.analytics.spatial_clustering import run_dbscan  # noqa: E402
from src.analytics.temporal_analysis import temporal_report  # noqa: E402
from src.data_ingestion.synthetic_generator import generate_events  # noqa: E402
from src.utils import load_config  # noqa: E402


class SmokeTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cfg = load_config()
        cls.df = generate_events(
            n_events=4000,
            hotspots=cfg["synthetic"]["hotspots"],
            start_date="2024-01-01",
            end_date="2024-06-30",
            seed=7,
        )

    def test_generator_schema(self):
        expected = {"event_id", "timestamp", "latitude", "longitude", "severity",
                    "interference_type", "region", "source", "kp_index"}
        self.assertTrue(expected.issubset(self.df.columns))
        self.assertEqual(len(self.df), 4000)

    def test_dbscan_runs(self):
        res = run_dbscan(self.df.head(2000), eps_km=120, min_samples=15)
        self.assertGreaterEqual(res.n_clusters, 1)

    def test_temporal_report(self):
        rep = temporal_report(self.df)
        self.assertIn("daily", rep)
        self.assertGreater(len(rep["daily"]), 0)

    def test_classifiers(self):
        feats = build_classification_features(self.df, grid_deg=3.0)
        # require at least a few rows of each class
        if feats["high_risk"].nunique() < 2:
            self.skipTest("Degenerate target in tiny synthetic sample")
        _, rf = train_random_forest(feats)
        _, gb = train_gradient_boosting(feats)
        self.assertGreater(rf.accuracy, 0.5)
        self.assertGreater(gb.accuracy, 0.5)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
