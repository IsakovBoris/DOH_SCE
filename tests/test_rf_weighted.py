"""Synthetic RF training/weight contracts; no research data are modified."""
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
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from doh_detection.models.random_forest import RandomForestDetector
from doh_detection.schema import FEATURE_COLUMNS
from doh_detection.train import balanced_random_forest_rows, prepare_random_forest_training, train_model


def training_frame(families=("dns2tcp", "dnscat2", "iodine")):
    names = ["normal"] * 8
    for name, count in zip(families, (12, 6, 3)):
        names += [name] * count
    frame = pd.DataFrame({"family": names}, index=np.arange(len(names)) * 7 + 100)
    frame["binary_label"] = frame.family.ne("normal").astype(int)
    frame["dataset"], frame["split"] = "CIRA", "train"
    frame["attack_status"] = np.where(frame.binary_label.eq(0), "benign", "known")
    frame["row_token"] = np.arange(len(frame))
    return frame


class WeightedTrainingTests(unittest.TestCase):
    def test_weighted_all_retains_original_order_index_and_source_values(self):
        frame = training_frame()
        before = frame.copy(deep=True)
        chosen, weights, metadata = prepare_random_forest_training(frame, 42, "weighted_all")
        pd.testing.assert_frame_equal(chosen, before)
        pd.testing.assert_frame_equal(frame, before)
        self.assertIsNot(chosen, frame)
        self.assertEqual(len(weights), len(frame))
        self.assertAlmostEqual(float(np.mean(weights)), 1)
        self.assertEqual(metadata["selected_rows"], len(frame))
        self.assertEqual(metadata["retained_fraction"], 1)
        self.assertTrue(metadata["sample_weight_used"])
        json.dumps(metadata, allow_nan=False)

    def test_weight_totals_balance_classes_and_three_unequal_attack_families(self):
        frame = training_frame()
        chosen, weights, metadata = prepare_random_forest_training(frame, 42, "weighted_all")
        half = len(frame) / 2
        for label in (0, 1):
            self.assertAlmostEqual(float(weights[chosen.binary_label.eq(label)].sum()), half)
        for family in ("dns2tcp", "dnscat2", "iodine"):
            self.assertAlmostEqual(float(weights[chosen.family.eq(family)].sum()), half / 3)
        self.assertTrue(np.isfinite(weights).all())
        self.assertTrue((weights > 0).all())

    def test_loto_two_families_and_single_present_family_have_equal_mass(self):
        for families in (("dns2tcp", "iodine"), ("dnscat2",)):
            with self.subTest(families=families):
                chosen, weights, _ = prepare_random_forest_training(training_frame(families), 43, "weighted_all")
                for family in families:
                    self.assertAlmostEqual(float(weights[chosen.family.eq(family)].sum()), len(chosen) / (2 * len(families)))

    def test_weighted_all_coverage_is_seed_independent(self):
        frame = training_frame()
        a, wa, ma = prepare_random_forest_training(frame, 42, "weighted_all")
        b, wb, mb = prepare_random_forest_training(frame, 99, "weighted_all")
        pd.testing.assert_frame_equal(a, b)
        np.testing.assert_array_equal(wa, wb)
        self.assertEqual(ma, mb)

    def test_default_sampling_is_exactly_legacy_algorithm_and_keeps_index(self):
        frame = training_frame()
        expected = balanced_random_forest_rows(frame, 42)
        chosen, weights, metadata = prepare_random_forest_training(frame, 42)
        pd.testing.assert_frame_equal(chosen, expected)
        self.assertIsNone(weights)
        self.assertEqual(metadata["sampling"], "balanced_downsample")
        self.assertEqual(metadata["selected_rows"], len(expected))
        self.assertEqual(metadata["selected_class_counts"]["0"], metadata["selected_class_counts"]["1"])
        self.assertTrue(set(chosen.index).issubset(frame.index))

    def test_external_unseen_wrong_labels_status_and_nontrain_rows_are_rejected(self):
        for field, value in (("dataset", "Tunnel-HKD"), ("family", "dnstt"),
                             ("family", 123), ("binary_label", 1),
                             ("binary_label", np.nan), ("attack_status", "unseen"),
                             ("split", "validation")):
            with self.subTest(field=field, value=value):
                frame = training_frame()
                frame[field] = frame[field].astype(object)
                frame.loc[frame.index[0], field] = value
                for sampling in ("balanced_downsample", "weighted_all"):
                    with self.assertRaises(ValueError): prepare_random_forest_training(frame, 42, sampling)
        missing = training_frame().drop(columns="dataset")
        with self.assertRaises(ValueError): prepare_random_forest_training(missing, 42, "weighted_all")
        with self.assertRaises(ValueError): prepare_random_forest_training(training_frame(), 42, "oversample")

    def test_nullable_missing_dataset_and_split_are_rejected(self):
        for name in ("dataset", "split"):
            frame = training_frame()
            frame[name] = frame[name].astype("string")
            frame.loc[frame.index[0], name] = pd.NA
            with self.assertRaises(ValueError): prepare_random_forest_training(frame, 42, "weighted_all")


class DetectorParameterTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(60, dtype=float).reshape(20, 3)
        self.y = np.array([0, 1] * 10)

    def test_parameters_and_weights_reach_real_sklearn_fit(self):
        model = RandomForestDetector(n_estimators=5, max_depth=2, max_features=.5,
                                     min_samples_leaf=2, random_state=42, n_jobs=1)
        weights = np.linspace(1, 3, len(self.x))
        with patch.object(model.estimator, "fit", wraps=model.estimator.fit) as fit:
            model.fit(self.x, self.y, sample_weight=weights)
        np.testing.assert_array_equal(fit.call_args.kwargs["sample_weight"], weights)
        params = model.estimator.get_params()
        self.assertEqual(params["max_depth"], 2)
        self.assertEqual(params["max_features"], .5)
        self.assertTrue(all(tree.tree_.max_depth <= 2 for tree in model.estimator.estimators_))
        self.assertTrue(np.isfinite(model.score_samples(self.x)).all())

    def test_default_fit_matches_previous_sklearn_configuration(self):
        model = RandomForestDetector(n_estimators=7, random_state=42, n_jobs=1).fit(self.x, self.y)
        reference = RandomForestClassifier(n_estimators=7, max_features="sqrt", min_samples_leaf=1,
                                           class_weight=None, random_state=42, n_jobs=1).fit(self.x, self.y)
        np.testing.assert_array_equal(model.score_samples(self.x), reference.predict_proba(self.x)[:, 1])

    def test_invalid_sample_weights_are_rejected(self):
        cases = [np.ones(19), np.ones((20, 1)), np.zeros(20),
                 np.array([1, 0] * 10), np.array([1] * 19 + [-1]),
                 np.array([1] * 19 + [np.nan]), np.array([1] * 19 + [np.inf]),
                 ["invalid"] * 20]
        for weights in cases:
            with self.subTest(weights=str(weights)), self.assertRaises(ValueError):
                RandomForestDetector(n_estimators=2, n_jobs=1).fit(self.x, self.y, weights)

    def test_misaligned_labels_and_single_class_are_rejected(self):
        for labels in (self.y[:-1], self.y[:, None], np.zeros(20), np.array([0, 2] * 10)):
            with self.subTest(shape=labels.shape), self.assertRaises(ValueError):
                RandomForestDetector(n_estimators=2, n_jobs=1).fit(self.x, labels)


class TrainModelWeightedIntegrationTests(unittest.TestCase):
    def test_train_model_wires_sampling_parameters_and_metadata(self):
        rows = []
        families = ("dns2tcp", "dnscat2", "iodine")
        for index in range(24):
            label = index % 2
            split = "train" if index < 12 else ("validation" if index < 20 else "test")
            row = {name: index + 1 + column / 100 for column, name in enumerate(FEATURE_COLUMNS)}
            row.update(binary_label=label, family="normal" if not label else families[(index // 2) % 3],
                       dataset="CIRA", attack_status="benign" if not label else "known",
                       session_id=f"synthetic-{index}", split=split,
                       validation_role=("selection" if index < 16 else "calibration") if split == "validation" else "not_validation")
            rows.append(row)
        parent = ROOT / ".runtime" / "tmp"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix="synthetic-weighted-rf-") as temp:
            path = Path(temp)
            split = path / "supervised_baseline_splits.parquet"
            pd.DataFrame(rows).to_parquet(split, index=False)
            config = {"models": {"random_forest": {"n_estimators": 5, "sampling": "weighted_all",
                       "max_depth": 3, "max_features": .5, "n_jobs": 1}}}
            artifact = train_model("random_forest", split_path=split, output_dir=path / "models", config=config)
            bundle = joblib.load(artifact)
            estimator = bundle["model"].estimator
            self.assertEqual(estimator.max_depth, 3)
            self.assertEqual(estimator.max_features, .5)
            self.assertEqual(bundle["train_rows_used"], 12)
            self.assertEqual(bundle["calibration_benign_rows"], 2)
            meta = bundle["model_config"]["training_preparation"]
            self.assertEqual(meta["sampling"], "weighted_all")
            self.assertEqual(meta["input_rows"], meta["selected_rows"])
            self.assertTrue(meta["sample_weight_used"])
            self.assertIsNone(bundle["model_config"]["balanced_training_rows"])
            self.assertAlmostEqual(meta["weight_totals_by_class"]["0"], meta["weight_totals_by_class"]["1"])


if __name__ == "__main__": unittest.main()
