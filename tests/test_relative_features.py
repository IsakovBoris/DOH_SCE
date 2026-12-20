"""Relative flow features retain canonical inputs and use training statistics only."""
from __future__ import annotations
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from doh_detection.preprocess import FlowPreprocessor, RELATIVE_COLUMNS
from doh_detection.schema import FEATURE_COLUMNS


def frame():
    result = pd.DataFrame({name: np.arange(4, dtype=float) + 1 for name in FEATURE_COLUMNS}, index=[4, 8, 12, 16])
    result["FlowBytesSent"] = [6., 0., 8., 0.]
    result["FlowBytesReceived"] = [3., 8., 0., 0.]
    result["Duration"] = [1., 2., 0., 0.]
    return result


class RelativeFeatureTests(unittest.TestCase):
    def test_exact_zero_cases_and_no_infinities_before_imputation(self):
        values = FlowPreprocessor("relative")._represent(frame())
        np.testing.assert_array_equal(values.sent_byte_fraction, [2 / 3, 0., 1., 0.])
        np.testing.assert_array_equal(values.out_in_byte_ratio.iloc[:2], [2., 0.])
        self.assertTrue(values.out_in_byte_ratio.iloc[2:].isna().all())
        np.testing.assert_array_equal(values.received_zero, [0., 0., 1., 1.])
        np.testing.assert_array_equal(values.duration_zero, [0., 0., 1., 1.])
        self.assertFalse(np.isinf(values.to_numpy()).any())

    def test_column_order_retains_all_29_original_values(self):
        source = frame()
        represented = FlowPreprocessor("relative")._represent(source)
        self.assertEqual(list(represented), FEATURE_COLUMNS + RELATIVE_COLUMNS)
        self.assertEqual(represented.shape[1], 33)
        pd.testing.assert_frame_equal(represented[FEATURE_COLUMNS], source)

    def test_fitting_and_transform_do_not_mutate_source(self):
        source = frame()
        original = source.copy(deep=True)
        processor = FlowPreprocessor("relative", scale=True).fit(source)
        transformed = processor.transform(source)
        pd.testing.assert_frame_equal(source, original)
        self.assertEqual(transformed.index.tolist(), source.index.tolist())
        self.assertTrue(np.isfinite(transformed.to_numpy()).all())

    def test_ratio_imputation_uses_training_median_only(self):
        train = frame()
        processor = FlowPreprocessor("relative").fit(train)
        position = processor.feature_columns_.index("out_in_byte_ratio")
        self.assertEqual(processor.imputer_.statistics_[position], 1.)
        test = frame().iloc[[2]].copy()
        test["FlowBytesSent"] = 1e20
        transformed = processor.transform(test)
        self.assertEqual(transformed.out_in_byte_ratio.iloc[0], 1.)
        self.assertEqual(processor.imputer_.statistics_[position], 1.)

    def test_scaler_is_frozen_when_test_values_change(self):
        train = frame()
        processor = FlowPreprocessor("relative", scale=True).fit(train)
        medians = processor.imputer_.statistics_.copy()
        means = processor.scaler_.mean_.copy()
        test = train.copy()
        test["FlowBytesSent"] = 1e15
        test["Duration"] = 1e10
        processor.transform(test)
        np.testing.assert_array_equal(processor.imputer_.statistics_, medians)
        np.testing.assert_array_equal(processor.scaler_.mean_, means)

    def test_relative_rejects_negative_or_missing_bytes(self):
        for field in ("FlowBytesSent", "FlowBytesReceived"):
            for value in (-1., np.nan, np.inf, -np.inf):
                with self.subTest(field=field, value=value):
                    data = frame()
                    data.loc[data.index[0], field] = value
                    with self.assertRaises(ValueError): FlowPreprocessor("relative").fit(data)

    def test_transform_also_checks_invalid_bytes(self):
        processor = FlowPreprocessor("relative").fit(frame())
        data = frame()
        data.loc[data.index[0], "FlowBytesReceived"] = -1.
        with self.assertRaisesRegex(ValueError, "nonnegative"): processor.transform(data)

    def test_large_finite_byte_counts_do_not_overflow_fraction(self):
        data = frame()
        data.loc[data.index[0], ["FlowBytesSent", "FlowBytesReceived"]] = [1e308, 1e308]
        represented = FlowPreprocessor("relative")._represent(data)
        self.assertEqual(represented.sent_byte_fraction.iloc[0], .5)
        self.assertEqual(represented.out_in_byte_ratio.iloc[0], 1.)

    def test_unrepresentable_finite_input_ratio_fails_explicitly(self):
        data = frame()
        data.loc[data.index[0], ["FlowBytesSent", "FlowBytesReceived"]] = [1e308, 1e-308]
        with self.assertRaisesRegex(ValueError, "floating-point range"):
            FlowPreprocessor("relative")._represent(data)

    def test_missing_duration_does_not_assert_nonzero_duration(self):
        data = frame()
        data.loc[data.index[0], "Duration"] = np.nan
        represented = FlowPreprocessor("relative")._represent(data)
        self.assertTrue(np.isnan(represented.duration_zero.iloc[0]))
        self.assertTrue(np.isfinite(FlowPreprocessor("relative").fit(data).transform(data).to_numpy()).all())

    def test_no_training_ratio_observations_fails_closed(self):
        data = frame()
        data["FlowBytesReceived"] = 0.
        with self.assertRaisesRegex(ValueError, "entirely missing"):
            FlowPreprocessor("relative").fit(data)

    def test_legacy_dimensions_and_permitted_negative_bytes_unchanged(self):
        for variant, dimension in (("baseline", 29), ("log_rates", 31), ("drop_rates", 27)):
            with self.subTest(variant=variant):
                data = frame()
                data.loc[data.index[0], "FlowBytesSent"] = -1.
                original = data.copy(deep=True)
                processor = FlowPreprocessor(variant).fit(data)
                self.assertEqual(processor.transform(data).shape[1], dimension)
                pd.testing.assert_frame_equal(original, data)

    def test_legacy_negative_rate_sentinel_retained(self):
        data = frame()
        data.loc[data.index[0], ["Duration", "FlowSentRate", "FlowReceivedRate"]] = [0., -1., -1.]
        values = FlowPreprocessor("relative").fit(data).transform(data)
        self.assertEqual(values.FlowSentRate.iloc[0], -1.)
        self.assertEqual(values.FlowReceivedRate.iloc[0], -1.)


if __name__ == "__main__": unittest.main()
