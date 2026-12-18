import json
import os
import unittest
import numpy as np
import pandas as pd
import server


class TestVsaPipeline(unittest.TestCase):
    def test_compute_features_handles_zero_spread(self):
        n = 120
        df = pd.DataFrame({
            "time": pd.date_range("2026-12-01", periods=n, freq="5min"),
            "open": np.linspace(2600, 2650, n),
            "high": np.linspace(2600, 2650, n),
            "low": np.linspace(2600, 2650, n),
            "close": np.linspace(2600, 2650, n),
            "tick_volume": np.full(n, 100),
        })
        out = server.compute_features(df)
        for col in server.FEATS:
            self.assertIn(col, out.columns)
        self.assertEqual(len(out), n)

    def test_calibrate_threshold_single_class_fallback(self):
        n = 120
        df = pd.DataFrame({
            "time": pd.date_range("2026-12-01", periods=n, freq="1h"),
            "open": np.linspace(2600, 2620, n),
            "high": np.linspace(2602, 2622, n),
            "low": np.linspace(2598, 2618, n),
            "close": np.linspace(2601, 2621, n),
            "tick_volume": np.random.RandomState(0).randint(50, 500, n),
        })
        df = server.compute_features(df).dropna(subset=server.FEATS).copy()
        df["y"] = 0
        thresh = server._calibrate_threshold(df)
        self.assertEqual(thresh, 0.25)

    def test_labels_csv_integrity(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        lab = pd.read_csv(os.path.join(root, "my_labels_all.csv"))
        self.assertListEqual(list(lab.columns), ["tf", "time"])
        self.assertEqual(len(lab), len(lab.drop_duplicates()))
        self.assertTrue(set(lab.tf.unique()).issubset(set(server.TFS.keys())))

    def test_site_snapshots_valid_json(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        site_dir = os.path.join(root, "site")
        for tf in ["M1", "M3", "M5", "M15"]:
            with open(os.path.join(site_dir, f"data_{tf}.json")) as f:
                candles = json.load(f)
            self.assertGreater(len(candles), 100)
            self.assertIn("close", candles[0])
            with open(os.path.join(site_dir, f"model_{tf}.json")) as f:
                markers = json.load(f)
            self.assertIsInstance(markers, list)


if __name__ == "__main__":
    unittest.main()
