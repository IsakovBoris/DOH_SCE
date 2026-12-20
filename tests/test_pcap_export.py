"""Explicitly synthetic byte-level fixtures; never a research multi-flow result."""
from __future__ import annotations
import io
import ipaddress
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doh_detection.pcap_export import (
    FEATURES, NANOSECOND, PROJECT_ROOT, CaptureFormatError, Packet,
    decode_tcp, export_pcaps, extract_connections, inspect_capture,
    iso_to_ns, iter_capture, ns_to_iso,
)

BASE = 1_600_000_000 * NANOSECOND
CLIENT = "192.0.2.10"
RESOLVER = "198.51.100.53"
CONFIG = {"capture_id": "synthetic_capture", "client_id": "synthetic_client",
    "client_ip": CLIENT, "resolvers": [{"ip": RESOLVER, "ports": [443]}], "split": "train"}


def tcp_ip(*, outgoing=True, flags=0x10, sequence=100, payload=b"", port=50000,
           client=CLIENT, resolver=RESOLVER, version=4, fragment=0):
    src, dst = (client, resolver) if outgoing else (resolver, client)
    sport, dport = (port, 443) if outgoing else (443, port)
    tcp = struct.pack("!HHIIBBHHH", sport, dport, sequence, 0, 0x50, flags, 65535, 0, 0) + payload
    if version == 4:
        ip = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20+len(tcp), 1, fragment, 64, 6, 0,
            ipaddress.ip_address(src).packed, ipaddress.ip_address(dst).packed)
    else:
        ip = struct.pack("!IHBB16s16s", 6 << 28, len(tcp), 6, 64,
            ipaddress.ip_address(src).packed, ipaddress.ip_address(dst).packed)
    return ip + tcp


def ethernet(ip, vlan=False):
    return b"\0" * 12 + (b"\x81\x00\0\x01\x08\x00" if vlan else (b"\x86\xdd" if ip[0] >> 4 == 6 else b"\x08\x00")) + ip


def capture(items, *, endian="<", tick=1, link=1):
    magic = {("<",1):b"\x4d\x3c\xb2\xa1", (">",1):b"\xa1\xb2\x3c\x4d",
        ("<",1000):b"\xd4\xc3\xb2\xa1", (">",1000):b"\xa1\xb2\xc3\xd4"}[(endian,tick)]
    result = magic + struct.pack(endian + "HHiIII", 2, 4, 0, 0, 65535, link)
    for ts, data in items:
        sec, ns = divmod(ts, NANOSECOND)
        result += struct.pack(endian+"IIII", sec, ns//tick, len(data), len(data)) + data
    return result


def pcapng(items, *, endian="<", resolution=9):
    def block(kind, body):
        length = len(body) + 12
        return struct.pack(endian+"II", kind, length) + body + struct.pack(endian+"I", length)
    result = block(0x0A0D0D0A, struct.pack(endian+"IHHq", 0x1A2B3C4D, 1, 0, -1))
    options = struct.pack(endian+"HH", 9, 1) + bytes([resolution]) + b"\0"*3 + b"\0"*4
    result += block(1, struct.pack(endian+"HHI", 1, 0, 65535) + options)
    for ts, data in items:
        ticks = ts if resolution == 9 else ts//1000
        body = struct.pack(endian+"IIIII", 0, ticks >> 32, ticks & 0xffffffff, len(data), len(data))
        result += block(6, body+data+b"\0"*((-len(data))%4))
    return result


def packet(ts=0, **kwargs):
    data = ethernet(tcp_ip(**kwargs))
    return Packet(BASE+ts, data, len(data), 1)


def extract(items, config=None, **kwargs):
    audit = {}
    rows, censored = extract_connections(iter(items), config or CONFIG, audit, capture_sha256="a"*64, **kwargs)
    return rows, censored, audit


class PcapParsingTests(unittest.TestCase):
    def test_classic_endianness_exact_nanoseconds(self):
        for endian in ("<", ">"):
            audit = {}; ns = BASE + 123456789
            packets = list(iter_capture(io.BytesIO(capture([(ns, ethernet(tcp_ip()))], endian=endian)), audit))
            self.assertEqual(packets[0].timestamp_ns, ns)
            self.assertTrue(audit["container_complete"])
            self.assertFalse(audit.get("strict_issues"))

    def test_classic_microseconds(self):
        audit = {}; ns = BASE + 123456000
        parsed = list(iter_capture(io.BytesIO(capture([(ns, ethernet(tcp_ip()))], tick=1000)), audit))
        self.assertEqual(parsed[0].timestamp_ns, ns)
        self.assertEqual(audit["timestamp_tick_ns"], 1000)

    def test_pcapng_nano_big_and_little_endian(self):
        for endian in ("<", ">"):
            audit = {}; ns = BASE + 987654321
            parsed = list(iter_capture(io.BytesIO(pcapng([(ns, ethernet(tcp_ip()))], endian=endian)), audit))
            self.assertEqual(parsed[0].timestamp_ns, ns)
            self.assertTrue(audit["container_complete"])
            self.assertEqual(audit["interface_timestamp_ticks"]["0:0"]["ticks_per_second"], 10**9)

    def test_pcapng_malformed_trailer_rejected(self):
        raw=bytearray(pcapng([(BASE,ethernet(tcp_ip()))]));raw[-1]^=1
        audit={}
        with self.assertRaises(CaptureFormatError):list(iter_capture(io.BytesIO(raw),audit))
        self.assertIn("invalid_pcapng_block_trailer",audit["strict_issues"])

    def test_capture_timestamp_outside_storage_range_rejected(self):
        # Packet timestamp outside int64 ns must never overflow into a false date.
        raw=bytearray(pcapng([(BASE,ethernet(tcp_ip()))]))
        # SHB 28 + IDB 32 + EPB header8 + interface4 -> timestamp words.
        raw[72:80]=struct.pack("<II",0xffffffff,0xffffffff)
        audit={}
        with self.assertRaises(CaptureFormatError):list(iter_capture(io.BytesIO(raw),audit))
        self.assertIn("timestamp_outside_int64_nanoseconds",audit["strict_issues"])

    def test_truncated_container_rejected(self):
        audit = {}
        with self.assertRaises(CaptureFormatError):
            list(iter_capture(io.BytesIO(capture([(BASE, ethernet(tcp_ip()))])[:-2]), audit))
        self.assertIn("truncated_container", audit["strict_issues"])

    def test_ipv4_fragment_rejected(self):
        audit = {}
        self.assertIsNone(decode_tcp(packet(fragment=0x2000), audit))
        self.assertIn("fragmented_ipv4", audit["strict_issues"])

    def test_ethernet_vlan_and_raw_and_linux_sll(self):
        ip = tcp_ip(payload=b"123")
        fixtures = [(ethernet(ip, vlan=True),1), (ip,101), (b"\0"*14+b"\x08\x00"+ip,113),
                    (b"\x08\x00"+b"\0"*18+ip,276)]
        for data, link in fixtures:
            decoded = decode_tcp(Packet(BASE, data, len(data), link), {})
            self.assertEqual(decoded.payload_length, 3)
            self.assertEqual(decoded.ip_length, 43)

    def test_ipv6_tcp(self):
        ip = tcp_ip(version=6, client="2001:db8::1", resolver="2001:db8::53")
        data = ethernet(ip)
        decoded = decode_tcp(Packet(BASE, data, len(data), 1), {})
        self.assertEqual(decoded.source_ip, "2001:db8::1")
        self.assertEqual(decoded.ip_length, 60)

    def test_unknown_linktype_and_bad_tcp_fail_closed(self):
        audit = {}
        self.assertIsNone(decode_tcp(Packet(BASE,b"x",1,999),audit))
        self.assertIn("unsupported_linktype",audit["strict_issues"])
        raw = bytearray(tcp_ip()); raw[32] = 0xf0
        audit={}
        self.assertIsNone(decode_tcp(Packet(BASE,bytes(raw),len(raw),101),audit))
        self.assertIn("malformed_tcp_header",audit["strict_issues"])

    def test_timestamp_iso_roundtrip_and_naive_rejection(self):
        ns=BASE+1
        self.assertEqual(iso_to_ns(ns_to_iso(ns)),ns)
        self.assertEqual(iso_to_ns("2020-09-13T14:26:40.000000001+02:00"),ns)
        with self.assertRaises(ValueError): iso_to_ns("2020-09-13T12:26:40")

    def test_reordered_timestamps_are_strict_issue(self):
        audit={}
        list(iter_capture(io.BytesIO(capture([(BASE+10,ethernet(tcp_ip())),(BASE,ethernet(tcp_ip()))])),audit))
        self.assertIn("nonmonotonic_packet_timestamp",audit["strict_issues"])


class ConnectionTests(unittest.TestCase):
    def test_syn_retransmission_one_connection_and_retrans_bytes(self):
        rows,censored,audit=extract([packet(0,flags=2),packet(1,flags=2),packet(2,outgoing=False,flags=4)])
        self.assertEqual(len(rows),1); self.assertFalse(censored)
        self.assertEqual(rows[0]["out_bytes"],80)
        self.assertEqual(rows[0]["in_bytes"],40)
        self.assertEqual(audit["syn_retransmissions"],1)
        self.assertEqual(rows[0]["available_at_ns"],BASE+2)
        self.assertEqual(len(FEATURES),16)
        self.assertTrue(all(name in rows[0] for name in FEATURES))

    def test_tuple_reuse_new_syn_generation(self):
        rows,censored,_=extract([packet(0,flags=2),packet(1,flags=4),packet(2,flags=2,sequence=200),packet(3,flags=4)])
        self.assertEqual(len(rows),2)
        self.assertNotEqual(rows[0]["connection_id"],rows[1]["connection_id"])
        self.assertEqual([row["connection_generation"] for row in rows],[0,1])

    def test_stale_timer_cannot_expire_reused_tuple_generation(self):
        rows,censored,_=extract([packet(0,flags=2),packet(2*NANOSECOND,flags=4),
            packet(10*NANOSECOND,flags=2,sequence=200),
            packet(61*NANOSECOND,resolver="203.0.113.1")],idle_timeout_ns=60*NANOSECOND)
        self.assertEqual(len(rows),1)
        self.assertEqual(censored[0]["closure_reason"],"capture_end")
        self.assertEqual(censored[0]["flow_start_ns"],BASE+10*NANOSECOND)

    def test_replacement_syn_censors_unclosed_old_connection(self):
        rows,censored,_=extract([packet(0,flags=2),packet(1,flags=2,sequence=200),packet(2,flags=4)])
        self.assertEqual(len(rows),1)
        self.assertEqual(censored[0]["closure_reason"],"syn_reuse")

    def test_eof_and_midstream_are_never_live_records(self):
        rows,censored,_=extract([packet(0,flags=2)])
        self.assertFalse(rows);self.assertEqual(censored[0]["closure_reason"],"capture_end")
        rows,censored,_=extract([packet(0,flags=16),packet(1,flags=4)])
        self.assertFalse(rows);self.assertTrue(censored[0]["is_midstream"])

    def test_both_fin_closes_at_second_fin_and_late_ack_midstream(self):
        rows,censored,_=extract([packet(0,flags=2),packet(1,outgoing=False,flags=18),
            packet(2,flags=17),packet(3,outgoing=False,flags=17),packet(4,flags=16)])
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["flow_end_ns"],BASE+3)
        self.assertEqual(rows[0]["tcp_out_packets"],2)
        self.assertEqual(rows[0]["closure_reason"],"both_fin")
        self.assertTrue(censored[0]["is_midstream"])

    def test_single_fin_is_censored_even_when_timeout_observed(self):
        rows,censored,_=extract([packet(0,flags=2),packet(1,flags=17),
            packet(100*NANOSECOND,resolver="203.0.113.1")],idle_timeout_ns=60*NANOSECOND)
        self.assertFalse(rows);self.assertEqual(censored[0]["closure_reason"],"single_fin")

    def test_timeout_available_only_after_observed_capture_clock(self):
        rows,censored,_=extract([packet(0,flags=2),packet(1*NANOSECOND,payload=b"a"),
            packet(100*NANOSECOND,resolver="203.0.113.1")],idle_timeout_ns=60*NANOSECOND)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["available_at_ns"],BASE+61*NANOSECOND)
        self.assertEqual(rows[0]["flow_end_ns"],BASE+NANOSECOND)
        rows,censored,_=extract([packet(0,flags=2),packet(NANOSECOND,payload=b"a")],idle_timeout_ns=60*NANOSECOND)
        self.assertFalse(rows)

    def test_reverse_bytes_are_relative_to_declared_client(self):
        rows,_,_=extract([packet(0,flags=2),packet(1,outgoing=False,payload=b"x"*100,flags=4)])
        self.assertEqual(rows[0]["out_bytes"],40)
        self.assertEqual(rows[0]["in_bytes"],140)
        self.assertAlmostEqual(rows[0]["tcp_out_byte_fraction"],40/180)

    def test_filtering_and_active_limit(self):
        rows,censored,audit=extract([packet(0,flags=2,resolver="203.0.113.1"),packet(1,flags=2),
            packet(2,flags=2,port=50001),packet(3,flags=4,port=50001)],max_active_connections=1)
        self.assertEqual(len(rows),1)
        self.assertEqual(audit["filtered_endpoint"],1)
        self.assertIn("active_connection_safety_limit",audit["strict_issues"])
        self.assertEqual(censored[0]["closure_reason"],"active_limit")

    def test_no_cross_interface_merge_and_require_selection(self):
        one=packet(0,flags=2);two=packet(1,flags=4)
        one=Packet(one.timestamp_ns,one.data,one.original_length,one.linktype,"0:0")
        two=Packet(two.timestamp_ns,two.data,two.original_length,two.linktype,"0:1")
        rows,censored,audit=extract([one,two])
        self.assertFalse(rows)
        self.assertIn("multiple_relevant_interfaces_need_selection",audit["strict_issues"])


class ExportIntegrationTests(unittest.TestCase):
    def setUp(self):
        temp_parent=PROJECT_ROOT/".runtime"/"tmp"
        temp_parent.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix="synthetic-pcap-",dir=temp_parent)
        self.path=Path(self.temp.name)
    def tearDown(self): self.temp.cleanup()

    def test_real_zip_stream_inspection_is_explicitly_diagnostic(self):
        path=self.path/"synthetic.zip"
        with zipfile.ZipFile(path,"w") as archive:
            archive.writestr("synthetic.pcap",pcapng([(BASE,ethernet(tcp_ip(flags=2))),(BASE+1,ethernet(tcp_ip(flags=4)))]))
        audit=inspect_capture(path,zip_member="synthetic.pcap",max_packets=1)
        self.assertEqual(audit["packets_read"],1)
        self.assertFalse(audit["ready"])
        self.assertFalse(audit["container_complete"])
        self.assertEqual(audit["container_format"],"pcapng")

    def test_export_unreviewed_preserves_original_and_creates_tables(self):
        import pandas as pd
        pcap=self.path/"synthetic.pcap"
        raw=capture([(BASE,ethernet(tcp_ip(flags=2))),(BASE+NANOSECOND,ethernet(tcp_ip(flags=4))),
            (BASE+120*NANOSECOND,ethernet(tcp_ip(resolver="203.0.113.1")))])
        pcap.write_bytes(raw)
        entry={**CONFIG,"path":str(pcap),"capture_start_utc":ns_to_iso(BASE),"capture_end_utc":ns_to_iso(BASE+120*NANOSECOND)}
        config=self.path/"synthetic.json";config.write_text(json.dumps({"idle_timeout_seconds":60.0,"captures":[entry]}))
        out=self.path/"export"
        audit=export_pcaps(config,out)
        self.assertEqual(audit["record_count"],1)
        self.assertEqual(audit["strict_status"],"blocked")
        self.assertFalse(audit["ready"])
        self.assertEqual(pcap.read_bytes(),raw)
        rows=pd.read_parquet(out/"records.parquet")
        self.assertEqual(int(rows.iloc[0]["flow_start_ns"]),BASE)
        manifest=pd.read_csv(out/"manifest.csv")
        self.assertEqual(manifest.iloc[0]["review_status"],"unreviewed")
        self.assertEqual(manifest.iloc[0]["profile_group_semantics"],"verified_connection_origin_v1")
        with self.assertRaises(FileExistsError):export_pcaps(config,out)

    def test_monitoring_bounds_never_derived_from_activity(self):
        pcap=self.path/"synthetic.pcap"
        pcap.write_bytes(capture([(BASE,ethernet(tcp_ip(flags=2))),(BASE+NANOSECOND,ethernet(tcp_ip(flags=4)))]))
        config=self.path/"synthetic.json";config.write_text(json.dumps({"captures":[{**CONFIG,"path":str(pcap)}]}))
        audit=export_pcaps(config,self.path/"export")
        self.assertIn("explicit_monitoring_interval_required",audit["captures"][0]["strict_issues"])

    def test_outputs_outside_project_or_sources_rejected(self):
        config=self.path/"synthetic.json";config.write_text(json.dumps({"captures":[{**CONFIG,"path":"missing.pcap"}]}))
        with self.assertRaises(ValueError):export_pcaps(config,PROJECT_ROOT/"sources"/"forbidden")
        with self.assertRaises(ValueError):export_pcaps(config,PROJECT_ROOT.parent/"forbidden")


if __name__ == "__main__":unittest.main()
