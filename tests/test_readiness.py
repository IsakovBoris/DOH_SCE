"""Audits must detect evidence without inventing provenance or extracting inputs."""
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doh_detection.readiness import audit_archives, readiness_decision, sample_classic_pcap, scan_csv_stream, timestamp_precision


def pcap_bytes(fractions=(100, 200), endian="<", units=1000000):
    magic = {("<", 1000000): b"\xd4\xc3\xb2\xa1", (">", 1000000): b"\xa1\xb2\xc3\xd4", ("<", 1000000000): b"\x4d\x3c\xb2\xa1"}[(endian, units)]
    value = magic + struct.pack(endian + "HHIIII", 2, 4, 0, 0, 65535, 1)
    for fraction in fractions:
        value += struct.pack(endian + "IIII", 1700000000, fraction, 2, 2) + b"xx"
    return value


class ReadinessTests(unittest.TestCase):
    def test_timestamp_text_precision(self):
        self.assertEqual(timestamp_precision("2021-10-01 14:12"), "minutes")
        self.assertEqual(timestamp_precision("2021-10-01 14:12:00"), "seconds")
        self.assertEqual(timestamp_precision("2021-10-01T14:12:00.000123Z"), "fractional_seconds")
        self.assertEqual(timestamp_precision(""), "missing_or_unrecognized")

    def test_streaming_csv_counts_every_precision(self):
        result = scan_csv_stream(io.StringIO("TimeStamp,Label,SourceIP,DestinationIP\n2021-10-01 14:12,normal,a,b\n2021-10-01 14:12:03.4,tuns,a,b\n"))
        self.assertEqual(result["rows_scanned"], 2)
        self.assertEqual(result["timestamp_text_precision"], {"minutes": 1, "fractional_seconds": 1})
        self.assertEqual(result["labels"], {"normal": 1, "tuns": 1})

    def test_bounded_pcap_sample_uses_actual_packet_ticks(self):
        result = sample_classic_pcap(io.BytesIO(pcap_bytes()), max_packets=1)
        self.assertEqual(result["sample_packets"], 1)
        self.assertEqual(result["packet_timestamps_with_subsecond_component"], 1)
        self.assertEqual(result["sample_bytes_read"], 42)
        zero = sample_classic_pcap(io.BytesIO(pcap_bytes((0, 0))))
        self.assertEqual(zero["packet_timestamps_with_subsecond_component"], 0)

    def test_endian_and_nanosecond_formats(self):
        result = sample_classic_pcap(io.BytesIO(pcap_bytes((100, 200), endian=">")))
        self.assertAlmostEqual(result["minimum_positive_delta_seconds"], .0001)
        result = sample_classic_pcap(io.BytesIO(pcap_bytes((100, 200), units=1000000000)))
        self.assertAlmostEqual(result["minimum_positive_delta_seconds"], .0000001)

    def test_pcapng_and_truncation_explicit(self):
        self.assertEqual(sample_classic_pcap(io.BytesIO(b"x"))["status"], "truncated_header")
        self.assertEqual(sample_classic_pcap(io.BytesIO(b"\x0a\x0d\x0d\x0a" + b"x" * 20))["status"], "invalid_byte_order_magic")
        self.assertEqual(sample_classic_pcap(io.BytesIO(pcap_bytes()[:-1]))["status"], "truncated_packets")


    def test_pcapng_interface_resolution_and_actual_ticks(self):
        def block(kind, body):
            length = len(body) + 12
            return struct.pack("<II", kind, length) + body + struct.pack("<I", length)
        section = block(0x0a0d0d0a, struct.pack("<IHHq", 0x1a2b3c4d, 1, 0, -1))
        interface = block(1, struct.pack("<HHI", 1, 0, 65535) + struct.pack("<HH", 9, 1) + b"\x09\x00\x00\x00")
        ticks = 1700000000 * 1000000000 + 123456
        packet = block(6, struct.pack("<IIIII", 0, ticks >> 32, ticks & 0xffffffff, 0, 0))
        sampled = sample_classic_pcap(io.BytesIO(section + interface + packet))
        self.assertEqual(sampled["status"], "sampled_pcapng")
        self.assertEqual(sampled["sample_packets"], 1)
        self.assertEqual(sampled["interface_timestamp_units_per_second"], [1000000000])
        self.assertEqual(sampled["packet_timestamps_with_subsecond_component"], 1)

    def test_archive_read_only_and_no_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("README.txt", "augmented assuming 20 client PCs")
                archive.writestr("capture.pcap", pcap_bytes())
                archive.writestr("l2-total.csv", "TimeStamp,Label\n2021-10-01 14:12,normal\n")
                archive.writestr("l1-total.csv", "excluded")
            before = path.read_bytes()
            result = audit_archives(directory, pcap_packets=1)
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["source.zip"])
            self.assertEqual(result["archives"][0]["csvs"][0]["rows_scanned"], 1)
            self.assertEqual(result["archives"][0]["pcap_count"], 1)
            decision = readiness_decision(None, result)
            self.assertTrue(decision["packet_subsecond_precision_observed"])
            self.assertFalse(decision["ready_for_main_multiflow"])
            json.dumps(result, allow_nan=False)


class FrameAuditTests(unittest.TestCase):
    def test_missing_sessions_cannot_report_pass(self):
        import pandas as pd
        from doh_detection.readiness import audit_frame
        from doh_detection.schema import FEATURE_COLUMNS
        rows=[]
        for i,split in enumerate(("train","validation","test")):
            row={column:float(i+1) for column in FEATURE_COLUMNS}
            row.update(dataset="CIRA",family="normal",binary_label=0,TimeStamp="2021-10-01 14:12",SourceIP="client",DestinationIP="resolver",split=split)
            rows.append(row)
        result=audit_frame(pd.DataFrame(rows))
        self.assertIsNone(result["exact_and_session_split_checks_passed"])
        self.assertIn("incomplete_session_audit",result)

    def test_duplicate_and_session_crossings_detected(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas unavailable")
        from doh_detection.readiness import audit_frame
        from doh_detection.schema import FEATURE_COLUMNS
        rows = []
        for feature, session, split, source in [(1, "a", "train", "client1"), (1, "b", "test", "client2"), (2, "a", "validation", "client1")]:
            row = {column: float(feature) for column in FEATURE_COLUMNS}
            row.update(dataset="CIRA", family="normal", binary_label=0, TimeStamp="2021-10-01 14:12", SourceIP=source, DestinationIP="resolver", session_id=session, split=split)
            rows.append(row)
        result = audit_frame(pd.DataFrame(rows))
        self.assertFalse(result["exact_and_session_split_checks_passed"])
        self.assertEqual(result["checks"][0]["groups_crossing_split"], 1)
        self.assertEqual(result["checks"][1]["groups_crossing_split"], 1)
        self.assertEqual(result["checks"][2]["groups_crossing_split"], 1)
        self.assertFalse(result["capture_id_present"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
