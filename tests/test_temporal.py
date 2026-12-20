"""Synthetic contract tests only; fixtures are never research observations."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doh_detection.temporal import (
    MANIFEST_COLUMNS, assess_temporal_readiness, fit_window_preprocessor,
    prepare_temporal_windows, select_window_model_inputs,
)


class TemporalContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "evidence.txt").write_text("SYNTHETIC UNIT TEST EVIDENCE ONLY")
        manifests, records = [], []
        for split in ("train", "validation", "test"):
            for label in (0, 1):
                cap = f"{split}-{label}"
                capture = self.root / f"{cap}.pcap"
                capture.write_bytes(cap.encode())
                meta = {name: "evidence.txt" for name in MANIFEST_COLUMNS}
                meta.update(capture_id=cap, client_id="host-A", source_dataset="unit-test",
                            provider="unit-provider", family="normal" if label == 0 else "tunnel",
                            binary_label=label, split=split, independent_capture_id=cap,
                            augmentation_origin_id=cap, augmentation_status="original_only",
                            comparison_group=split, capture_path=capture.name,
                            capture_sha256=hashlib.sha256(capture.read_bytes()).hexdigest(),
                            capture_start_utc="2024-01-01T00:00:00Z", capture_end_utc="2024-01-01T00:01:00Z",
                            timestamp_precision="subsecond", timestamp_provenance="pcap_packet",
                            traffic_regime="benign" if label == 0 else "tunnel", review_status="verified",
                            reviewed_by="synthetic-test-fixture", reviewed_at_utc="2024-01-02T00:00:00Z")
                manifests.append(meta)
                for idx, (start, end, arrival, out) in enumerate([
                    ("01.125", "01.225", "01.225", 10),
                    ("28.000", "29.000", "30.000", 1000),
                    ("44.000", "48.000", "48.000", 100),
                ]):
                    records.append(dict(flow_id=f"{cap}-{idx}", capture_id=cap, client_id="host-A",
                                        flow_start=f"2024-01-01T00:00:{start}Z", flow_end=f"2024-01-01T00:00:{end}Z",
                                        available_at=f"2024-01-01T00:00:{arrival}Z", out_bytes=out, in_bytes=5,
                                        profile_group=f"{cap}-profile-{idx}", origin_group=f"{cap}-{idx}",
                                        split=split, connection_id=f"{cap}-conn-{idx}"))
        self.manifest, self.records = pd.DataFrame(manifests), pd.DataFrame(records)

    def tearDown(self):
        self.temp.cleanup()

    def assess(self):
        return assess_temporal_readiness(self.manifest, self.records, project_root=self.root)

    def test_complete_contract_passes(self):
        report = self.assess()
        self.assertTrue(report["ready"], report["errors"])

    def test_header_template_is_not_readiness(self):
        report = assess_temporal_readiness(pd.DataFrame(columns=MANIFEST_COLUMNS), None, project_root=self.root)
        self.assertFalse(report["ready"])

    def test_canonical_schema_is_blocked(self):
        self.records = self.records.rename(columns={"flow_start": "TimeStamp"})
        self.assertFalse(self.assess()["ready"])

    def test_minute_precision_and_unknown_provenance_are_blocked(self):
        for field, value in (("timestamp_precision", "minute"), ("timestamp_provenance", "unknown")):
            with self.subTest(field=field):
                saved = self.manifest[field].copy()
                self.manifest[field] = value
                self.assertFalse(self.assess()["ready"])
                self.manifest[field] = saved

    def test_minute_rounding_is_detected_despite_claimed_precision(self):
        self.records["flow_start"] = "2024-01-01T00:00:00Z"
        self.assertFalse(self.assess()["ready"])

    def test_future_byte_information_is_rejected(self):
        self.records.loc[0, "available_at"] = "2024-01-01T00:00:01Z"
        self.assertFalse(self.assess()["ready"])
        with self.assertRaisesRegex(ValueError, "Future-information"):
            prepare_temporal_windows(self.records, self.manifest, project_root=self.root)

    def test_naive_timestamps_are_rejected(self):
        self.records["flow_start"] = self.records["flow_start"].str.rstrip("Z")
        self.assertFalse(self.assess()["ready"])

    def test_augmentation_and_cross_split_profiles_are_blocked(self):
        self.manifest.loc[0, "augmentation_status"] = "augmented"
        self.assertFalse(self.assess()["ready"])
        self.manifest.loc[0, "augmentation_status"] = "original_only"
        self.records.loc[0, "profile_group"] = "shared"
        self.records.loc[self.records["split"].eq("test").idxmax(), "profile_group"] = "shared"
        self.assertFalse(self.assess()["ready"])

    def test_related_originals_and_identical_capture_files_cannot_cross_split(self):
        for key in ("independent_capture_id", "augmentation_origin_id", "capture_sha256"):
            with self.subTest(key=key):
                original = self.manifest[key].copy()
                self.manifest.loc[[0, 4], key] = "same" if key != "capture_sha256" else original.iloc[0]
                self.assertFalse(self.assess()["ready"])
                self.manifest[key] = original

    def test_duplicate_profiles_and_connection_exports_are_blocked(self):
        duplicate = self.records.iloc[[0]].copy()
        duplicate["flow_id"] = "new-id"
        self.records = pd.concat([self.records, duplicate], ignore_index=True)
        self.assertFalse(self.assess()["ready"])

    def test_hash_skip_and_missing_evidence_cannot_grant_readiness(self):
        report = assess_temporal_readiness(self.manifest, self.records, project_root=self.root, verify_capture_files=False)
        self.assertFalse(report["ready"])
        self.manifest.loc[0, "regime_evidence"] = "missing-file.txt"
        self.assertFalse(self.assess()["ready"])

    def test_boundary_membership_completion_causality_and_no_overlap(self):
        windows, report = prepare_temporal_windows(self.records, self.manifest, project_root=self.root)
        self.assertEqual(len(windows), 12)
        one = windows.loc[windows["capture_id"].eq("train-0")].sort_values("window_start")
        self.assertEqual(one["record_count"].tolist(), [1, 2])
        self.assertEqual(one["out_bytes_sum"].tolist(), [10.0, 1100.0])
        self.assertEqual(one["connection_count"].tolist(), [1, 2])
        self.assertEqual(report["source_records_used"], len(self.records))
        self.assertEqual(report["records_excluded_at_or_after_final_complete_boundary"], 0)

    def test_no_connection_ids_does_not_invent_connections(self):
        self.records = self.records.drop(columns="connection_id")
        windows, _ = prepare_temporal_windows(self.records, self.manifest, project_root=self.root)
        self.assertTrue(windows["connection_count"].isna().all())
        self.assertTrue(windows["connection_completion_rate"].isna().all())

    def test_model_allowlist_and_train_only_preprocessing(self):
        windows, _ = prepare_temporal_windows(self.records, self.manifest, project_root=self.root)
        values = select_window_model_inputs(windows)
        self.assertFalse(set(values) & {"binary_label", "family", "provider", "client_id", "capture_id", "split"})
        train = windows.loc[windows["split"].eq("train")].copy()
        train.loc[train.index[0], "out_bytes_sum"] = np.nan
        pipeline, features = fit_window_preprocessor(train, manifest=self.manifest, records=self.records, project_root=self.root)
        median = np.nanmedian(train["out_bytes_sum"])
        self.assertEqual(pipeline.named_steps["imputer"].statistics_[features.index("out_bytes_sum")], median)
        changed_test = windows.loc[windows["split"].eq("test")].copy()
        changed_test["out_bytes_sum"] = 1e12
        transformed = pipeline.transform(changed_test[features])
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(pipeline.named_steps["imputer"].statistics_[features.index("out_bytes_sum")], median)
        with self.assertRaisesRegex(ValueError, "TRAIN"):
            fit_window_preprocessor(windows, manifest=self.manifest, records=self.records, project_root=self.root)

    def test_nullable_bytes_and_scores_cannot_pass_gate(self):
        original=self.records.copy(deep=True)
        for name in ("out_bytes","in_bytes","anomaly_score"):
            self.records=original.copy(deep=True)
            if name=="anomaly_score":
                self.records[name]=pd.Series([.1]*len(self.records),dtype="Float64")
                self.manifest["prediction_evidence"]="evidence.txt"
            else:
                self.records[name]=self.records[name].astype("Float64")
            self.records.loc[0,name]=pd.NA
            self.assertFalse(self.assess()["ready"])
        self.records=original

    def test_checksum_case_cannot_hide_cross_split_capture(self):
        path=self.root/self.manifest.loc[0,"capture_path"]
        other=self.root/self.manifest.loc[4,"capture_path"]
        other.write_bytes(path.read_bytes())
        self.manifest.loc[4,"capture_sha256"]=self.manifest.loc[0,"capture_sha256"].upper()
        report=self.assess()
        self.assertFalse(report["ready"])
        self.assertTrue(any("capture_sha256 crosses splits" in error for error in report["errors"]))

    def test_evidence_outside_project_is_blocked(self):
        self.manifest.loc[0,"regime_evidence"]="../outside-evidence.txt"
        report=self.assess()
        self.assertFalse(report["ready"])
        self.assertTrue(any("outside selected project" in error for error in report["errors"]))

    def test_future_window_model_adapter_is_gated_and_train_only(self):
        from doh_detection.window_models import fit_window_detector,score_window_detector
        bundle,windows=fit_window_detector(self.records,self.manifest,project_root=self.root,n_estimators=5)
        self.assertEqual(bundle["train_windows"],2)
        self.assertEqual(bundle["benign_calibration_windows"],2)
        self.assertFalse(set(bundle["features"]) & {"binary_label","provider","family","capture_id","client_id"})
        scored=score_window_detector(windows,bundle)
        self.assertTrue(np.isfinite(scored.anomaly_score).all())
        self.manifest.loc[0,"augmentation_status"]="unverified"
        with self.assertRaisesRegex(ValueError,"blocked"):
            fit_window_detector(self.records,self.manifest,project_root=self.root,n_estimators=5)

    def test_training_preprocessor_also_requires_readiness(self):
        windows, _ = prepare_temporal_windows(self.records, self.manifest, project_root=self.root)
        self.manifest.loc[0, "review_status"] = "unverified"
        with self.assertRaisesRegex(ValueError, "blocked"):
            fit_window_preprocessor(windows.loc[windows["split"].eq("train")], manifest=self.manifest,
                                    records=self.records, project_root=self.root)


if __name__ == "__main__":
    unittest.main()
