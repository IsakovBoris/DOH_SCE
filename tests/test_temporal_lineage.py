"""Synthetic lineage fixtures, never observations from research captures."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doh_detection.temporal import MANIFEST_COLUMNS, assess_temporal_readiness, prepare_temporal_windows


class TemporalLineageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "evidence.json").write_text('{"fixture": "synthetic evidence only"}')
        manifests, records = [], []
        for split in ("train", "validation", "test"):
            for label in (0, 1):
                cap = f"{split}-{label}"
                path = self.root / f"{cap}.pcap"
                path.write_bytes(cap.encode())
                meta = {name: "evidence.json" for name in MANIFEST_COLUMNS}
                meta.update(capture_id=cap, client_id="host", source_dataset="unit-test",
                            provider="unit-provider", family="normal" if label == 0 else "tunnel",
                            binary_label=label, split=split, independent_capture_id=cap,
                            augmentation_origin_id=cap, augmentation_status="original_only",
                            comparison_group=split, capture_path=path.name,
                            capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            capture_start_utc="2024-01-01T00:00:00Z",
                            capture_end_utc="2024-01-01T00:02:00Z",
                            timestamp_precision="subsecond", timestamp_provenance="pcap_packet",
                            traffic_regime="benign" if label == 0 else "tunnel",
                            review_status="verified", reviewed_by="synthetic-fixture",
                            reviewed_at_utc="2024-01-02T00:00:00Z",
                            profile_group_semantics="verified_connection_origin_v1",
                            connection_origin_evidence="evidence.json",
                            timestamp_packet_tick_evidence="evidence.json")
                manifests.append(meta)
                for idx, second in enumerate(("01.125", "31.125")):
                    records.append(dict(flow_id=f"{cap}-{idx}", capture_id=cap, client_id="host",
                                        flow_start=f"2024-01-01T00:00:{second}Z",
                                        flow_end=f"2024-01-01T00:00:{second}Z",
                                        available_at=f"2024-01-01T00:00:{second}Z",
                                        out_bytes=10, in_bytes=5, profile_group=f"shared-statistics-{idx}",
                                        origin_group=f"original-{cap}-{idx}", split=split,
                                        connection_id=f"connection-{cap}-{idx}", is_censored=False,
                                        is_midstream=False, export_eligible=True, closure_reason="rst"))
        self.manifest, self.records = pd.DataFrame(manifests), pd.DataFrame(records)

    def tearDown(self):
        self.temp.cleanup()

    def assess(self):
        return assess_temporal_readiness(self.manifest, self.records, project_root=self.root)

    def test_independent_equal_statistics_across_splits_are_allowed(self):
        audit = self.assess()
        self.assertTrue(audit["ready"], audit["errors"])
        self.assertEqual(audit["profile_group_semantics"], "verified_connection_origin_v1")

    def test_distinct_connections_can_have_equal_temporal_byte_profiles(self):
        names = ["flow_start", "flow_end", "available_at", "out_bytes", "in_bytes"]
        self.records.loc[1, names] = self.records.loc[0, names].to_numpy()
        audit = self.assess()
        self.assertTrue(audit["ready"], audit["errors"])
        self.assertTrue(any("Equal temporal" in item for item in audit["warnings"]))
        windows, _ = prepare_temporal_windows(self.records, self.manifest, project_root=self.root)
        first = windows.loc[windows.capture_id.eq("train-0")].iloc[0]
        self.assertEqual(first.connection_count, 2)
        self.assertEqual(first.out_bytes_sum, 20)

    def test_same_origin_blocked_across_splits_and_within_split(self):
        original = self.records.origin_group.copy()
        for second in (1, 8):
            with self.subTest(second=second):
                self.records["origin_group"] = original.copy()
                self.records.loc[second, "origin_group"] = self.records.loc[0, "origin_group"]
                audit = self.assess()
                self.assertFalse(audit["ready"])
                self.assertTrue(any("repeated origin_group" in item for item in audit["errors"]))

    def test_duplicate_connection_and_missing_lineage_evidence_are_blocked(self):
        self.records.loc[1, "connection_id"] = self.records.loc[0, "connection_id"]
        self.assertFalse(self.assess()["ready"])
        self.records.loc[1, "connection_id"] = "different"
        self.manifest.loc[0, "connection_origin_evidence"] = "missing.json"
        self.assertFalse(self.assess()["ready"])
        self.manifest.loc[0, "connection_origin_evidence"] = "../outside.json"
        self.assertFalse(self.assess()["ready"])

    def test_same_capture_sha_alias_blocked_even_in_same_split(self):
        source = self.root / self.manifest.loc[0, "capture_path"]
        alias = self.root / self.manifest.loc[1, "capture_path"]
        alias.write_bytes(source.read_bytes())
        self.manifest.loc[1, "capture_sha256"] = self.manifest.loc[0, "capture_sha256"]
        audit = self.assess()
        self.assertFalse(audit["ready"])
        self.assertTrue(any("aliased" in item for item in audit["errors"]))

    def test_several_distinct_clients_in_one_physical_capture_are_allowed(self):
        old_cap = self.manifest.loc[1, "capture_id"]
        for name in ("capture_id", "capture_path", "capture_sha256", "independent_capture_id", "augmentation_origin_id"):
            self.manifest.loc[1, name] = self.manifest.loc[0, name]
        self.manifest.loc[1, "client_id"] = "other-host"
        mask = self.records.capture_id.eq(old_cap)
        self.records.loc[mask, "capture_id"] = self.manifest.loc[0, "capture_id"]
        self.records.loc[mask, "client_id"] = "other-host"
        self.assertTrue(self.assess()["ready"], self.assess()["errors"])

    def test_real_minute_periodicity_requires_packet_tick_evidence(self):
        positions = self.records.index[self.records.capture_id.eq("train-0")]
        for idx, minute in zip(positions, ("00", "01")):
            self.records.loc[idx, ["flow_start", "flow_end", "available_at"]] = f"2024-01-01T00:{minute}:00Z"
        audit = self.assess()
        self.assertTrue(audit["ready"], audit["errors"])
        self.assertTrue(any("Minute-aligned" in item for item in audit["warnings"]))
        self.manifest.loc[0, "timestamp_packet_tick_evidence"] = "missing.json"
        self.assertFalse(self.assess()["ready"])
        self.manifest.loc[0, "timestamp_packet_tick_evidence"] = "evidence.json"
        self.manifest.loc[0, "timestamp_provenance"] = "flow_export_exact"
        self.assertFalse(self.assess()["ready"])

    def test_legacy_mode_keeps_original_profile_and_rounding_guards(self):
        self.manifest = self.manifest.drop(columns=["profile_group_semantics", "connection_origin_evidence", "timestamp_packet_tick_evidence"])
        self.assertFalse(self.assess()["ready"])
        self.records["profile_group"] = self.records["origin_group"]
        self.assertTrue(self.assess()["ready"], self.assess()["errors"])
        self.records.loc[self.records.capture_id.eq("train-0"), "flow_start"] = "2024-01-01T00:00:00Z"
        self.assertFalse(self.assess()["ready"])

    def test_partial_new_mode_or_missing_connection_id_cannot_relax_guards(self):
        self.manifest.loc[0, "profile_group_semantics"] = "legacy"
        self.assertFalse(self.assess()["ready"])
        self.manifest.loc[0, "profile_group_semantics"] = "verified_connection_origin_v1"
        self.records = self.records.drop(columns="connection_id")
        self.assertFalse(self.assess()["ready"])

    def test_censored_midstream_ineligible_or_incomplete_closure_blocked(self):
        pristine = self.records.copy(deep=True)
        for name, value in (("is_censored", True), ("is_midstream", "true"),
                            ("export_eligible", False), ("is_censored", None),
                            ("closure_reason", "capture_end"), ("closure_reason", "single_fin"),
                            ("closure_reason", "active_limit"), ("closure_reason", "syn_reuse")):
            with self.subTest(name=name, value=value):
                self.records = pristine.copy(deep=True)
                self.records[name] = self.records[name].astype(object)
                self.records.loc[0, name] = value
                self.assertFalse(self.assess()["ready"])
        self.records = pristine
        self.assertTrue(self.assess()["ready"])

    def test_mixed_record_labels_and_families_cannot_bypass_manifest(self):
        labels = self.records.capture_id.map(self.manifest.set_index("capture_id").binary_label)
        self.records["binary_label"] = labels.astype(float)
        self.records["family"] = self.records.capture_id.map(self.manifest.set_index("capture_id").family)
        self.assertTrue(self.assess()["ready"], self.assess()["errors"])
        self.records.loc[0, "binary_label"] = 1
        self.assertFalse(self.assess()["ready"])
        self.records["binary_label"] = labels
        self.records.loc[0, "family"] = "unverified-mixture"
        self.assertFalse(self.assess()["ready"])


if __name__ == "__main__":
    unittest.main()
