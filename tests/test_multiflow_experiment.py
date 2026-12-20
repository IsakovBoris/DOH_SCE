"""Synthetic protocol checks; no test fixture is a scientific observation."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from doh_detection.multiflow_experiment import (
    DEFAULTS, _validate_config, aggregate_frozen_scores, bootstrap_capture_metrics, comparison_exposure,
    paired_capture_bootstrap, run_comparison, synthetic_fixture, threshold_at_alert_budget,
)


class FakeAutoencoder:
    """Fast deterministic stand-in to isolate protocol invariants from TF numerics."""
    def __init__(self, **kwargs): self.kwargs = kwargs
    def fit(self, train, selection):
        np.testing.assert_array_equal(train, selection)
        self.train_mean = np.mean(train, axis=0)
        return self
    def score_samples(self, x): return np.mean((np.asarray(x) - self.train_mean) ** 2, axis=1)
    def save(self, path):
        Path(path).mkdir()
        np.save(Path(path) / "synthetic_fake_weights.npy", self.train_mean)


class MultiflowProtocolTests(unittest.TestCase):
    def test_budget_ties_and_granularity(self):
        result = threshold_at_alert_budget([.1, .2, .2, .3], 1, 2)
        self.assertEqual(result["threshold"], .2)
        self.assertEqual(result["calibration_alerts"], 1)
        small = threshold_at_alert_budget([1., 2.], .1, 1.)
        self.assertEqual(small["calibration_alerts"], 0)
        self.assertEqual(small["one_alert_per_client_hour_granularity"], 10.)

    def test_budget_rejects_nonfinite_and_missing_exposure(self):
        for args in (([], 1), ([np.nan], 1), ([1], 0)):
            with self.subTest(args=args), self.assertRaises(ValueError): threshold_at_alert_budget(*args)

    def test_config_rejects_invalid_resources_before_training(self):
        for key, value in (("flow_epochs", 0), ("bootstrap_repetitions", -1),
                           ("target_false_alerts_per_client_hour", float("nan")),
                           ("isolation_forest_trees", -1), ("min_test_captures_per_class", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                _validate_config(dict(DEFAULTS, **{key: value}))

    def test_common_horizon_and_trailing_seconds(self):
        m = pd.DataFrame(dict(capture_start_utc=["2024-01-01T00:00:00Z"], capture_end_utc=["2024-01-01T00:01:31Z"]))
        e = comparison_exposure(m, [10, 30, 60])
        self.assertEqual(e.loc[0, "monitoring_hours"], 60 / 3600)
        self.assertEqual(e.loc[0, "excluded_trailing_seconds"], 31)
        self.assertEqual(e.loc[0, "common_horizon_quantum_seconds"], 60)
        with self.assertRaises(ValueError): comparison_exposure(m, [2.5])

    def test_mixed_whole_and_fractional_timezone_capture_bounds(self):
        manifest = pd.DataFrame(dict(
            capture_start_utc=["2024-01-01T00:00:00Z", "2024-01-01T02:00:00.125+02:00"],
            capture_end_utc=["2024-01-01T00:01:31Z", "2024-01-01T02:01:31.250+02:00"],
        ))
        exposure = comparison_exposure(manifest, [10, 30, 60])
        np.testing.assert_allclose(exposure["monitoring_hours"], [60 / 3600, 60 / 3600])
        np.testing.assert_allclose(exposure["excluded_trailing_seconds"], [31., 31.125])
        self.assertEqual(exposure.loc[1, "analysis_start"], pd.Timestamp("2024-01-01T00:00:00.125Z"))
        self.assertEqual(exposure.loc[1, "analysis_end"], pd.Timestamp("2024-01-01T00:01:00.125Z"))

    def test_empty_aggregate_windows_cannot_invent_alert_scores(self):
        windows = pd.DataFrame(dict(record_count=[0, 2], score_max=[99., .7], score_mean=[99., .4], alert_fraction=[1., .5]))
        result = aggregate_frozen_scores(windows)
        self.assertTrue(result.loc[0, ["score_max", "score_mean", "alert_fraction"]].isna().all())
        self.assertEqual(result.loc[1, "score_max"], .7)

    @staticmethod
    def metrics_table():
        rows = []
        for label in (0, 1):
            for n in range(2):
                rows.append(dict(capture_id=f"c{label}{n}", client_id="u", independent_capture_id=f"c{label}{n}",
                                 binary_label=label, monitoring_hours=1 if n == 0 else .5,
                                 alerts=(2 if n == 0 else 0), decisions=10, detected=int(n == 0),
                                 first_alert_since_monitoring_start_seconds=5. if n == 0 else np.nan))
        return pd.DataFrame(rows)

    def test_rates_use_client_hours_and_onset_metrics_are_null(self):
        result = bootstrap_capture_metrics(self.metrics_table(), repetitions=100)
        self.assertAlmostEqual(result["point"]["false_alerts_per_client_hour"], 2 / 1.5)
        self.assertEqual(result["point"]["capture_client_detection_rate"], .5)
        self.assertIsNone(result["point"]["episode_recall"])
        self.assertIsNone(result["point"]["attack_onset_detection_delay_seconds"])

    def test_one_capture_and_one_attack_family_cluster_have_no_ci(self):
        table = self.metrics_table()
        one = bootstrap_capture_metrics(table.iloc[[0]], repetitions=100)
        self.assertEqual(one["intervals"], {})
        one_attack = bootstrap_capture_metrics(table.loc[table["binary_label"].eq(0) | table["capture_id"].eq("c10")], repetitions=100)
        self.assertNotIn("capture_client_detection_rate", one_attack["intervals"])
        self.assertIn("false_alerts_per_client_hour", one_attack["intervals"])

    def test_paired_identical_methods_have_zero_differences(self):
        table = self.metrics_table()
        both = pd.concat([table.assign(method="flow"), table.assign(method="same")], ignore_index=True)
        result = paired_capture_bootstrap(both, repetitions=100)
        for value in result["comparisons"]["same"].values():
            self.assertEqual(value["difference"], 0)
            self.assertEqual(value["percentile_95_interval"], [0., 0.])

    def test_no_data_blocks_before_model_fitting(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as td:
            with patch("doh_detection.multiflow_experiment.TensorflowAutoencoder") as model:
                report = run_comparison(output_dir=Path(td) / "blocked", project_root=td)
                self.assertEqual(report["status"], "blocked")
                self.assertFalse(report["fitting_performed"])
                model.assert_not_called()

    def test_inconsistent_denormalized_labels_block_before_fitting(self):
        def wrong_labels(root, features):
            manifest, records = synthetic_fixture(root, features)
            records["binary_label"] = 1
            return manifest, records
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as td:
            with patch("doh_detection.multiflow_experiment.synthetic_fixture", wrong_labels), patch("doh_detection.multiflow_experiment.TensorflowAutoencoder") as model:
                report = run_comparison(output_dir=Path(td) / "blocked", project_root=td, synthetic_self_check=True)
                self.assertEqual(report["status"], "blocked")
                self.assertTrue(any("binary_label" in reason for reason in report["reasons"]))
                model.assert_not_called()

    def test_synthetic_e2e_train_only_scaling_and_calibration(self):
        original_fixture = synthetic_fixture
        def altered(root, features):
            manifest, records = original_fixture(root, features)
            records = records.merge(manifest[["capture_id", "client_id", "binary_label", "family", "independent_capture_id"]],
                                    on=["capture_id", "client_id"], validate="many_to_one")
            records.loc[records["split"].eq("test"), features] = 1e6
            return manifest, records
        with tempfile.TemporaryDirectory(dir=ROOT / ".runtime") as td:
            root = Path(td)
            cfg = root / "config.json"
            cfg.write_text(json.dumps(dict(bootstrap_repetitions=4, window_seconds=[30], primary_window_seconds=30)))
            with patch("doh_detection.multiflow_experiment.TensorflowAutoencoder", FakeAutoencoder):
                first = run_comparison(output_dir=root / "first", config_path=cfg, project_root=root, synthetic_self_check=True)
                with patch("doh_detection.multiflow_experiment.synthetic_fixture", altered):
                    second = run_comparison(output_dir=root / "second", config_path=cfg, project_root=root, synthetic_self_check=True)
            self.assertEqual(first["status"], "synthetic_self_check")
            self.assertFalse(first["research_data"])
            self.assertEqual(second["status"], "synthetic_self_check")
            a = joblib.load(root / "first/flow_preprocessor.joblib").named_steps["scaler"]
            b = joblib.load(root / "second/flow_preprocessor.joblib").named_steps["scaler"]
            np.testing.assert_array_equal(a.data_min_, b.data_min_)
            np.testing.assert_array_equal(a.data_max_, b.data_max_)
            self.assertEqual(json.loads((root / "first/calibration.json").read_text()), json.loads((root / "second/calibration.json").read_text()))
            windows = pd.read_parquet(root / "first/windows_30s.parquet")
            self.assertTrue(windows["record_count"].eq(0).any())
            table = pd.read_csv(root / "first/per_capture_metrics.csv")
            exposure = table.groupby("method")["monitoring_hours"].sum()
            self.assertEqual(exposure.nunique(), 1)
            bundle = joblib.load(root / "first/behavior_if_30s.joblib")
            self.assertFalse(set(bundle["features"]) & {"binary_label", "provider", "family", "capture_id", "client_id"})


if __name__ == "__main__": unittest.main()
