"""Causal connection export from reviewed PCAP sidecars; no labels are inferred.

The own16 fields below are NOT the article's NFStream16. Byte sizes are observed
IP total lengths, including headers, ACKs and retransmissions. Both-FIN closure
ends at the second FIN event; subsequent final ACKs are excluded consistently.
Packet parsing uses only the standard library; Parquet writing imports pandas.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import hashlib
import heapq
import ipaddress
import json
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO, Iterator
import zipfile

FEATURES = [
    "tcp_out_packets", "tcp_in_packets", "tcp_out_ip_bytes", "tcp_in_ip_bytes",
    "tcp_duration_seconds", "tcp_out_size_mean", "tcp_in_size_mean",
    "tcp_out_size_std", "tcp_in_size_std", "tcp_gap_mean_seconds",
    "tcp_gap_std_seconds", "tcp_gap_min_seconds", "tcp_gap_max_seconds",
    "tcp_out_byte_fraction", "tcp_out_packet_fraction", "tcp_payload_packet_fraction",
]
FLOW_FEATURES = FEATURES
SCHEMA_VERSION = "pcap_own16_v1"
NANOSECOND = 1_000_000_000
MAX_BLOCK_BYTES = 128 * 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class CaptureFormatError(ValueError):
    """Malformed, truncated or unsupported capture container."""


def _issue(audit: dict, code: str, message: str = "") -> None:
    issues = audit.setdefault("strict_issues", {})
    issues[code] = issues.get(code, 0) + 1
    if message and len(audit.setdefault("issue_examples", [])) < 12:
        audit["issue_examples"].append({"code": code, "message": message})


def _read(stream: BinaryIO, size: int, audit: dict, *, allow_eof: bool = False) -> bytes:
    data = stream.read(size)
    if allow_eof and not data:
        return data
    if len(data) != size:
        _issue(audit, "truncated_container", f"Expected {size}, read {len(data)} bytes")
        raise CaptureFormatError("Truncated capture container")
    return data


def _size(value: int, audit: dict, *, minimum: int = 0) -> None:
    if value < minimum or value > MAX_BLOCK_BYTES:
        _issue(audit, "invalid_container_length", str(value))
        raise CaptureFormatError("Capture block length outside supported bounds")


@dataclass(frozen=True)
class Packet:
    timestamp_ns: int
    data: bytes
    original_length: int
    linktype: int
    interface_id: str = "0:0"


def _packet(audit: dict, ts: int, data: bytes, original: int, link: int, iface: str) -> Packet:
    if not -(2**63) <= ts <= 2**63 - 1:
        _issue(audit, "timestamp_outside_int64_nanoseconds")
        raise CaptureFormatError("Timestamp outside supported int64 nanosecond range")
    audit["packets_read"] = audit.get("packets_read", 0) + 1
    audit["first_packet_ns"] = min(ts, audit.get("first_packet_ns", ts))
    audit["last_packet_ns"] = max(ts, audit.get("last_packet_ns", ts))
    last = audit.get("previous_packet_ns")
    if last is not None and ts < last:
        _issue(audit, "nonmonotonic_packet_timestamp", f"{ts} < {last}")
    audit["previous_packet_ns"] = ts
    if original < len(data):
        _issue(audit, "captured_exceeds_original")
    if original > len(data):
        _issue(audit, "snaplen_truncated_packet")
    interfaces = audit.setdefault("interfaces", {})
    interfaces[iface] = {"linktype": link}
    return Packet(ts, data, original, link, iface)


def iter_capture(stream: BinaryIO, audit: dict | None = None) -> Iterator[Packet]:
    """Stream classic PCAP / PCAPNG, preserving exact integer nanoseconds.

    Binary timestamp ticks that cannot be expressed exactly in nanoseconds are
    rejected; they are never rounded. Inspection may stop before EOF, in which
    case container_complete remains false and ZIP CRC is not fully verified.
    """
    if audit is None:
        audit = {}
    audit["container_complete"] = False
    magic = _read(stream, 4, audit)
    formats = {
        b"\xd4\xc3\xb2\xa1": ("<", 1000), b"\xa1\xb2\xc3\xd4": (">", 1000),
        b"\x4d\x3c\xb2\xa1": ("<", 1), b"\xa1\xb2\x3c\x4d": (">", 1),
    }
    if magic in formats:
        endian, tick = formats[magic]
        major, minor, zone, sig, snap, link = struct.unpack(endian + "HHiIII", _read(stream, 20, audit))
        if (major, minor) != (2, 4) or snap == 0:
            _issue(audit, "unsupported_pcap_header")
            raise CaptureFormatError("Only classic PCAP 2.4 with positive snaplen is supported")
        # PCAP linktype's upper bits encode FCS metadata, not another DLT.
        link &= 0xffff
        audit.update(container_format="pcap", timestamp_tick_ns=tick)
        while True:
            header = _read(stream, 16, audit, allow_eof=True)
            if not header:
                break
            sec, fraction, captured, original = struct.unpack(endian + "IIII", header)
            _size(captured, audit)
            if fraction >= NANOSECOND // tick or captured > snap:
                _issue(audit, "invalid_pcap_packet_header")
                raise CaptureFormatError("Invalid PCAP timestamp fraction or snaplen")
            yield _packet(audit, sec * NANOSECOND + fraction * tick, _read(stream, captured, audit), original, link, "0:0")
    elif magic == b"\x0a\x0d\x0d\x0a":
        audit["container_format"] = "pcapng"
        endian = "<"
        interfaces: list[tuple[int, int, int]] = []
        section = -1
        block_magic = magic
        while block_magic:
            length_bytes = _read(stream, 4, audit)
            if block_magic == b"\x0a\x0d\x0d\x0a":
                bom = _read(stream, 4, audit)
                if bom == b"\x4d\x3c\x2b\x1a":
                    endian = "<"
                elif bom == b"\x1a\x2b\x3c\x4d":
                    endian = ">"
                else:
                    _issue(audit, "invalid_pcapng_byte_order")
                    raise CaptureFormatError("Invalid PCAPNG byte-order magic")
                length = struct.unpack(endian + "I", length_bytes)[0]
                _size(length, audit, minimum=28)
                rest = _read(stream, length - 12, audit)
                body = bom + rest[:-4]
                trailer = rest[-4:]
                section += 1
                interfaces = []
                if struct.unpack(endian + "HH", body[4:8]) != (1, 0):
                    _issue(audit, "unsupported_pcapng_version")
                    raise CaptureFormatError("Only PCAPNG 1.0 is supported")
                block_type = 0x0A0D0D0A
            else:
                length = struct.unpack(endian + "I", length_bytes)[0]
                _size(length, audit, minimum=12)
                rest = _read(stream, length - 8, audit)
                body, trailer = rest[:-4], rest[-4:]
                block_type = struct.unpack(endian + "I", block_magic)[0]
            if length % 4 or struct.unpack(endian + "I", trailer)[0] != length:
                _issue(audit, "invalid_pcapng_block_trailer")
                raise CaptureFormatError("PCAPNG block length/trailer mismatch")
            if block_type == 1:
                if len(body) < 8:
                    _issue(audit, "short_interface_block")
                    raise CaptureFormatError("Short PCAPNG interface block")
                link, reserved, snaplen = struct.unpack(endian + "HHI", body[:8])
                resolution, offset = 1_000_000, 0
                pos = 8
                while pos + 4 <= len(body):
                    option, size = struct.unpack(endian + "HH", body[pos:pos+4]); pos += 4
                    if option == 0:
                        break
                    if pos + size > len(body):
                        _issue(audit, "malformed_pcapng_option")
                        raise CaptureFormatError("PCAPNG option exceeds block")
                    value = body[pos:pos+size]; pos += (size + 3) // 4 * 4
                    if option == 9:
                        if size != 1:
                            raise CaptureFormatError("Invalid if_tsresol")
                        power = value[0]
                        resolution = (2 ** (power & 127)) if power & 128 else (10 ** power)
                    elif option == 14:
                        if size != 8:
                            raise CaptureFormatError("Invalid if_tsoffset")
                        offset = struct.unpack(endian + "q", value)[0]
                interfaces.append((link, resolution, offset))
                audit.setdefault("interface_timestamp_ticks", {})[f"{section}:{len(interfaces)-1}"] = {"ticks_per_second": resolution, "offset_seconds": offset, "snaplen": snaplen}
            elif block_type in (2, 6):
                if len(body) < 20:
                    _issue(audit, "short_packet_block")
                    raise CaptureFormatError("Short PCAPNG packet block")
                if block_type == 6:
                    iface, high, low, captured, original = struct.unpack(endian + "IIIII", body[:20])
                else:
                    iface, drops, high, low, captured, original = struct.unpack(endian + "HHIIII", body[:20])
                if iface >= len(interfaces) or len(body) < 20 + ((captured + 3) // 4 * 4):
                    _issue(audit, "invalid_packet_block")
                    raise CaptureFormatError("Unknown PCAPNG interface or truncated packet")
                link, resolution, offset = interfaces[iface]
                timestamp, remainder = divmod(((high << 32) + low) * NANOSECOND, resolution)
                if remainder:
                    _issue(audit, "timestamp_not_exact_nanoseconds")
                    raise CaptureFormatError("Timestamp tick is not exactly representable in nanoseconds")
                yield _packet(audit, timestamp + offset * NANOSECOND, body[20:20+captured], original, link, f"{section}:{iface}")
            elif block_type == 3:
                _issue(audit, "packet_without_timestamp")
                raise CaptureFormatError("PCAPNG Simple Packet Block has no exact timestamp")
            block_magic = _read(stream, 4, audit, allow_eof=True)
    else:
        _issue(audit, "unsupported_capture_magic")
        raise CaptureFormatError("Expected classic PCAP or PCAPNG")
    audit["container_complete"] = True


@dataclass(frozen=True)
class TCPPacket:
    timestamp_ns: int
    source_ip: str
    destination_ip: str
    source_port: int
    destination_port: int
    sequence: int
    flags: int
    ip_length: int
    payload_length: int
    interface_id: str


def decode_tcp(packet: Packet, audit: dict) -> TCPPacket | None:
    """Decode observed IP/TCP headers; skip non-IP/non-TCP, reject fragments."""
    data, link = packet.data, packet.linktype
    def bad(code):
        _issue(audit, code)
        return None
    if link == 1:  # Ethernet, including stacked 802.1Q / 802.1ad VLANs.
        if len(data) < 14:
            return bad("short_ethernet")
        ether = int.from_bytes(data[12:14], "big"); offset = 14
        tags = 0
        while ether in (0x8100, 0x88A8, 0x9100):
            if offset + 4 > len(data) or tags >= 8:
                return bad("malformed_vlan")
            ether = int.from_bytes(data[offset+2:offset+4], "big"); offset += 4; tags += 1
        if ether not in (0x0800, 0x86DD):
            audit["filtered_non_ip"] = audit.get("filtered_non_ip", 0) + 1
            return None
        data = data[offset:]
    elif link == 113:  # Linux cooked v1.
        if len(data) < 16:
            return bad("short_linux_sll")
        if int.from_bytes(data[14:16], "big") not in (0x0800, 0x86DD):
            return None
        data = data[16:]
    elif link == 276:  # Linux cooked v2.
        if len(data) < 20:
            return bad("short_linux_sll2")
        if int.from_bytes(data[:2], "big") not in (0x0800, 0x86DD):
            return None
        data = data[20:]
    elif link not in (101, 228, 229):
        return bad("unsupported_linktype")
    if not data:
        return bad("short_ip")
    version = data[0] >> 4
    if version == 4:
        if len(data) < 20:
            return bad("short_ipv4")
        size = int.from_bytes(data[2:4], "big"); header = (data[0] & 15) * 4
        if header < 20 or size < header or size > len(data):
            return bad("truncated_or_malformed_ipv4")
        if int.from_bytes(data[6:8], "big") & 0x3FFF:
            return bad("fragmented_ipv4")
        protocol = data[9]
        source = str(ipaddress.ip_address(data[12:16])); target = str(ipaddress.ip_address(data[16:20]))
        tcp = data[header:size]
    elif version == 6:
        if len(data) < 40:
            return bad("short_ipv6")
        payload_size = int.from_bytes(data[4:6], "big"); size = 40 + payload_size
        if not payload_size or size > len(data):
            return bad("truncated_or_jumbo_ipv6")
        source = str(ipaddress.ip_address(data[8:24])); target = str(ipaddress.ip_address(data[24:40]))
        protocol = data[6]; offset = 40; extension_count = 0
        while protocol in (0, 43, 44, 51, 60):
            if protocol == 44:
                return bad("fragmented_ipv6")
            if offset + 2 > size or extension_count >= 16:
                return bad("malformed_ipv6_extension")
            length = (data[offset+1] + 2) * 4 if protocol == 51 else (data[offset+1] + 1) * 8
            if offset + length > size:
                return bad("truncated_ipv6_extension")
            protocol, offset = data[offset], offset + length; extension_count += 1
        tcp = data[offset:size]
    else:
        return bad("unsupported_ip_version")
    if protocol != 6:
        audit["filtered_non_tcp"] = audit.get("filtered_non_tcp", 0) + 1
        return None
    if len(tcp) < 20:
        return bad("short_tcp")
    header = (tcp[12] >> 4) * 4
    if header < 20 or header > len(tcp):
        return bad("malformed_tcp_header")
    sport, dport, sequence = struct.unpack("!HHI", tcp[:8])
    return TCPPacket(packet.timestamp_ns, source, target, sport, dport, sequence, tcp[13], size, len(tcp)-header, packet.interface_id)


def iso_to_ns(value: str) -> int:
    match = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)", str(value))
    if not match:
        raise ValueError("Timestamp requires ISO8601 seconds, <=9 fractional digits and explicit timezone")
    base, fraction, zone = match.groups()
    moment = datetime.fromisoformat(base + ("+00:00" if zone == "Z" else zone)).astimezone(timezone.utc)
    delta = moment - EPOCH
    return (delta.days * 86400 + delta.seconds) * NANOSECOND + int((fraction or "").ljust(9, "0"))


def ns_to_iso(value: int) -> str:
    seconds, ns = divmod(int(value), NANOSECOND)
    moment = EPOCH + timedelta(seconds=seconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%S") + f".{ns:09d}Z"


@dataclass
class _Moments:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean; self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    @property
    def std(self) -> float:
        return (max(0.0, self.m2) / self.count) ** .5 if self.count else 0.0


@dataclass
class _Connection:
    key: tuple
    ordinal: int
    start: int
    last: int
    initial_sequence: int | None
    midstream: bool
    out_bytes: int = 0
    in_bytes: int = 0
    payload_packets: int = 0
    out_sizes: _Moments = field(default_factory=_Moments)
    in_sizes: _Moments = field(default_factory=_Moments)
    gaps: _Moments = field(default_factory=_Moments)
    fin_directions: set = field(default_factory=set)
    version: int = 0

    def add(self, packet: TCPPacket, outgoing: bool) -> None:
        if self.out_sizes.count + self.in_sizes.count:
            self.gaps.add(max(0, packet.timestamp_ns - self.last) / NANOSECOND)
        self.last = packet.timestamp_ns
        self.version += 1
        if outgoing:
            self.out_bytes += packet.ip_length; self.out_sizes.add(packet.ip_length)
        else:
            self.in_bytes += packet.ip_length; self.in_sizes.add(packet.ip_length)
        self.payload_packets += int(packet.payload_length > 0)
        if packet.flags & 1:
            self.fin_directions.add(outgoing)


def extract_connections(packets: Iterator[Packet], config: dict, audit: dict, *, capture_sha256: str,
                        idle_timeout_ns: int = 60 * NANOSECOND, max_active_connections: int = 100_000) -> tuple[list[dict], list[dict]]:
    """Return eligible and censored records; EOF never completes an open flow."""
    client = str(ipaddress.ip_address(config["client_ip"]))
    endpoints = set()
    for resolver in config["resolvers"]:
        ip = str(ipaddress.ip_address(resolver["ip"]))
        for port in resolver.get("ports", [443]):
            if not 1 <= int(port) <= 65535:
                raise ValueError("Resolver port outside 1..65535")
            endpoints.add((ip, int(port)))
    if not endpoints or idle_timeout_ns <= 0 or max_active_connections <= 0:
        raise ValueError("Explicit resolvers, positive idle timeout and active-connection cap required")
    active: dict[tuple, _Connection] = {}
    ordinals: Counter = Counter()
    timers: list[tuple] = []
    records: list[dict] = []; censored: list[dict] = []
    relevant_interfaces: set[str] = set()
    observation_start = iso_to_ns(config["capture_start_utc"]) if config.get("capture_start_utc") else None
    observation_end = iso_to_ns(config["capture_end_utc"]) if config.get("capture_end_utc") else None

    def finish(connection: _Connection, reason: str, available: int, *, censor=False):
        key = connection.key
        identity = json.dumps([capture_sha256, *key, connection.ordinal], separators=(",", ":"))
        digest = hashlib.sha256(identity.encode()).hexdigest()
        eligible = not censor and not connection.midstream
        if observation_start is not None and observation_end is not None:
            if connection.start < observation_start or available > observation_end:
                eligible = False
                reason = "outside_observation"
        count = connection.out_sizes.count + connection.in_sizes.count
        total_bytes = connection.out_bytes + connection.in_bytes
        row = {
            "flow_id": "flow_" + digest, "connection_id": "tcp_" + digest,
            "capture_id": config["capture_id"], "client_id": config["client_id"],
            "flow_start": ns_to_iso(connection.start), "flow_end": ns_to_iso(connection.last),
            "available_at": ns_to_iso(available), "flow_start_ns": connection.start,
            "flow_end_ns": connection.last, "available_at_ns": available,
            "out_bytes": connection.out_bytes, "in_bytes": connection.in_bytes,
            "origin_group": "origin_" + digest, "profile_group": "origin_" + digest,
            "split": config.get("split", "unassigned"), "closure_reason": reason,
            "is_censored": not eligible, "is_midstream": connection.midstream,
            "export_eligible": eligible, "interface_id": key[0],
            "client_ip": client, "client_port": key[2], "resolver_ip": key[3], "resolver_port": key[4],
            "connection_generation": connection.ordinal,
            "tcp_out_packets": connection.out_sizes.count, "tcp_in_packets": connection.in_sizes.count,
            "tcp_out_ip_bytes": connection.out_bytes, "tcp_in_ip_bytes": connection.in_bytes,
            "tcp_duration_seconds": max(0, connection.last-connection.start)/NANOSECOND,
            "tcp_out_size_mean": connection.out_sizes.mean, "tcp_in_size_mean": connection.in_sizes.mean,
            "tcp_out_size_std": connection.out_sizes.std, "tcp_in_size_std": connection.in_sizes.std,
            "tcp_gap_mean_seconds": connection.gaps.mean, "tcp_gap_std_seconds": connection.gaps.std,
            "tcp_gap_min_seconds": connection.gaps.minimum or 0.0, "tcp_gap_max_seconds": connection.gaps.maximum or 0.0,
            "tcp_out_byte_fraction": connection.out_bytes / total_bytes if total_bytes else 0.0,
            "tcp_out_packet_fraction": connection.out_sizes.count/count if count else 0.0,
            "tcp_payload_packet_fraction": connection.payload_packets/count if count else 0.0,
        }
        (records if eligible else censored).append(row)
        closures = audit.setdefault("closure_counts", {})
        closures[reason] = closures.get(reason, 0) + 1

    def expire(now):
        while timers and timers[0][0] <= now:
            due, key, ordinal, version = heapq.heappop(timers)
            current = active.get(key)
            if current is None or current.ordinal != ordinal or current.version != version:
                continue
            # A half-closed connection is explicitly censored, not a full sample.
            finish(current, "single_fin" if current.fin_directions else "idle_timeout", due, censor=bool(current.fin_directions))
            del active[key]

    for packet in packets:
        expire(packet.timestamp_ns)
        tcp = decode_tcp(packet, audit)
        if tcp is None:
            continue
        if config.get("interface_id") is not None and tcp.interface_id != str(config["interface_id"]):
            audit["filtered_interface"] = audit.get("filtered_interface", 0) + 1
            continue
        outgoing = tcp.source_ip == client and (tcp.destination_ip, tcp.destination_port) in endpoints
        incoming = tcp.destination_ip == client and (tcp.source_ip, tcp.source_port) in endpoints
        if not outgoing and not incoming:
            audit["filtered_endpoint"] = audit.get("filtered_endpoint", 0) + 1
            continue
        relevant_interfaces.add(tcp.interface_id)
        client_port = tcp.source_port if outgoing else tcp.destination_port
        resolver_ip = tcp.destination_ip if outgoing else tcp.source_ip
        resolver_port = tcp.destination_port if outgoing else tcp.source_port
        key = (tcp.interface_id, client, client_port, resolver_ip, resolver_port, 6)
        syn = bool(tcp.flags & 2) and not bool(tcp.flags & 16) and outgoing
        current = active.get(key)
        if current is not None and syn and current.initial_sequence != tcp.sequence:
            finish(current, "syn_reuse", current.last, censor=True)
            del active[key]; current = None
        if current is None:
            if len(active) >= max_active_connections:
                oldest_key = min(active, key=lambda item: active[item].last)
                oldest = active.pop(oldest_key)
                finish(oldest, "active_limit", oldest.last, censor=True)
                _issue(audit, "active_connection_safety_limit")
            ordinal = ordinals[key]; ordinals[key] += 1
            current = _Connection(key, ordinal, tcp.timestamp_ns, tcp.timestamp_ns, tcp.sequence if syn else None, not syn)
            active[key] = current
        elif syn:
            audit["syn_retransmissions"] = audit.get("syn_retransmissions", 0) + 1
        current.add(tcp, outgoing)
        audit["selected_tcp_packets"] = audit.get("selected_tcp_packets", 0) + 1
        if tcp.flags & 4:
            finish(current, "rst", tcp.timestamp_ns); del active[key]
        elif len(current.fin_directions) == 2:
            finish(current, "both_fin", tcp.timestamp_ns); del active[key]
        else:
            heapq.heappush(timers, (current.last + idle_timeout_ns, key, current.ordinal, current.version))
        if len(timers) > 4 * len(active) + 1024:
            timers[:] = [(entry.last+idle_timeout_ns, key, entry.ordinal, entry.version) for key, entry in active.items()]
            heapq.heapify(timers)
    # Expirations have only occurred at actually observed packet timestamps.
    for connection in active.values():
        finish(connection, "single_fin" if connection.fin_directions else "capture_end", connection.last, censor=True)
    if len(relevant_interfaces) > 1 and config.get("interface_id") is None:
        _issue(audit, "multiple_relevant_interfaces_need_selection")
    audit["relevant_interfaces"] = sorted(relevant_interfaces)
    audit["eligible_records"] = len(records); audit["censored_records"] = len(censored)
    return records, censored


def _inside(path: str | Path, root: Path, *, output=False) -> Path:
    path = Path(path)
    resolved = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if not resolved.is_relative_to(root) or (output and resolved.is_relative_to(root / "sources")):
        raise ValueError("Files must remain inside selected project; outputs cannot enter sources/")
    return resolved


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_capture(path: str | Path, *, max_packets: int = 5000, zip_member: str | None = None,
                    project_root: str | Path | None = None) -> dict[str, Any]:
    """Bounded real-data inspection only; no identities, labels or readiness inference."""
    root = Path(project_root or PROJECT_ROOT).resolve()
    path = _inside(path, root)
    if not 1 <= max_packets <= 1_000_000:
        raise ValueError("Inspection max_packets must be between 1 and 1,000,000")
    audit: dict[str, Any] = {"scope": "bounded_packet_inspection_only", "ready": False,
        "path": str(path.relative_to(root)), "zip_member": zip_member, "max_packets": max_packets,
        "strict_issues": {}, "ip_endpoints": {}, "tcp_ports": {},
        "note": "No capture/client/label/monitoring interval is inferred; partial inspection is not an integrity or readiness certificate."}
    archive = None
    try:
        if zip_member:
            archive = zipfile.ZipFile(path)
            member = archive.getinfo(zip_member)
            audit["zip_member_metadata"] = {"file_size": member.file_size, "compress_size": member.compress_size, "crc32": f"{member.CRC:08x}"}
            stream = archive.open(member)
        else:
            stream = path.open("rb")
        with stream:
            for index, packet in enumerate(iter_capture(stream, audit), start=1):
                tcp = decode_tcp(packet, audit)
                if tcp:
                    for ip in (tcp.source_ip, tcp.destination_ip):
                        audit["ip_endpoints"][ip] = audit["ip_endpoints"].get(ip, 0) + 1
                    for port in (tcp.source_port, tcp.destination_port):
                        key = str(port); audit["tcp_ports"][key] = audit["tcp_ports"].get(key, 0) + 1
                if index >= max_packets:
                    audit["packet_limit_reached"] = True
                    break
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        audit["fatal_error"] = f"{type(exc).__name__}: {exc}"
        if not audit.get("strict_issues"):
            _issue(audit, "inspection_error", str(exc))
    finally:
        if archive:
            archive.close()
    audit["strict_status"] = "failed" if audit["strict_issues"] else "inspected_partial" if not audit.get("container_complete") else "inspected_complete"
    for field_name in ("first_packet_ns", "last_packet_ns"):
        if field_name in audit:
            audit[field_name.replace("_ns", "_utc")] = ns_to_iso(audit[field_name])
    audit.pop("previous_packet_ns", None)
    return audit


def export_pcaps(config_path: str | Path, output_dir: str | Path, *, project_root: str | Path | None = None) -> dict[str, Any]:
    """Export own16/temporal tables; evidence gaps and strict issues block readiness.

    Sidecar captures require explicit path, capture_id, client_id, client_ip and
    resolvers=[{ip,ports:[443]}]. Monitoring bounds are never derived from client
    activity. Legacy manifest review/evidence fields must be supplied separately.
    """
    import pandas as pd
    from .temporal import MANIFEST_COLUMNS, RECORD_COLUMNS
    root = Path(project_root or PROJECT_ROOT).resolve()
    config_path = _inside(config_path, root)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    captures = config.get("captures", [])
    if not isinstance(captures, list) or not captures:
        raise ValueError("Sidecar must contain a nonempty captures list")
    timeout = config.get("idle_timeout_seconds", 60)
    # Decimal parsing avoids floating-point timestamp/timeout rounding.
    from decimal import Decimal
    exact_timeout = Decimal(str(timeout)) * NANOSECOND
    if not exact_timeout.is_finite() or exact_timeout <= 0 or exact_timeout != exact_timeout.to_integral_value():
        raise ValueError("idle_timeout_seconds must be positive and exactly representable in nanoseconds")
    timeout_ns = int(exact_timeout)
    max_active = int(config.get("max_active_connections", 100_000))
    output = _inside(output_dir, root, output=True)
    output.mkdir(parents=True, exist_ok=False)
    audit_path = str((output / "audit.json").relative_to(root))
    all_rows: list[dict] = []; all_censored: list[dict] = []; manifests: list[dict] = []
    audit = {"schema_version": SCHEMA_VERSION, "ready": False, "scope": "flow_temporal_export_only",
        "config_path": str(config_path.relative_to(root)), "config_sha256": _sha256(config_path),
        "features": FEATURES, "idle_timeout_ns": timeout_ns, "captures": [], "errors": [],
        "semantics": {
            "bytes": "Observed IP total length incl headers, ACKs, retransmissions; not unique application bytes",
            "both_fin": "Record ends at second observed FIN; later final ACK excluded",
            "idle_timeout": "available_at=last_packet+timeout only when capture clock has reached deadline; never forced beyond EOF",
            "censoring": "EOF, single FIN, midstream, SYN replacement, safety cap excluded from research records",
            "identity": "capture SHA256 + interface + client/resolver 5-tuple + observed SYN generation; never feature hashes",
            "timestamps": "Exact integer nanoseconds; no floating point conversion",
            "monitoring": "Explicit sidecar interval bounded by global packet coverage, never inferred from client activity",
            "transport": "TCP to explicit resolver endpoints; no TLS decryption or request-count inference",
        }}
    hashes: dict[str, str] = {}
    for entry in captures:
        required = [name for name in ("path", "capture_id", "client_id", "client_ip", "resolvers") if not entry.get(name)]
        if required:
            audit["errors"].append(f"Capture missing explicit sidecar fields: {required}")
            continue
        detail: dict = {"capture_id": entry["capture_id"], "client_id": entry["client_id"], "strict_issues": {}}
        audit["captures"].append(detail)
        rows = []; censored = []
        try:
            path = _inside(entry["path"], root)
            digest = hashes.setdefault(str(path), _sha256(path)) if str(path) not in hashes else hashes[str(path)]
            detail.update(path=str(path.relative_to(root)), capture_sha256=digest)
            if entry.get("capture_sha256") and entry["capture_sha256"].lower() != digest:
                _issue(detail, "sidecar_capture_hash_mismatch")
            with path.open("rb") as stream:
                rows, censored = extract_connections(iter_capture(stream, detail), entry, detail,
                    capture_sha256=digest, idle_timeout_ns=timeout_ns, max_active_connections=max_active)
            if not entry.get("capture_start_utc") or not entry.get("capture_end_utc"):
                _issue(detail, "explicit_monitoring_interval_required")
            else:
                start = iso_to_ns(entry["capture_start_utc"]); end = iso_to_ns(entry["capture_end_utc"])
                if start >= end or start < detail.get("first_packet_ns", start+1) or end > detail.get("last_packet_ns", end-1):
                    _issue(detail, "monitoring_outside_global_packet_coverage")
        except (OSError, ValueError) as exc:
            detail["fatal_error"] = f"{type(exc).__name__}: {exc}"
            _issue(detail, "export_capture_error", str(exc))
        detail.pop("previous_packet_ns", None)
        all_rows.extend(rows); all_censored.extend(censored)
        manifest = {name: entry.get(name, "") for name in MANIFEST_COLUMNS}
        subsecond = detail.get("timestamp_tick_ns", NANOSECOND) < NANOSECOND or any(
            item.get("ticks_per_second", 1) > 1 for item in detail.get("interface_timestamp_ticks", {}).values())
        manifest.update(capture_path=detail.get("path", entry["path"]), capture_sha256=detail.get("capture_sha256", ""),
            timestamp_precision="subsecond" if subsecond else "second", timestamp_provenance="pcap_packet",
            timestamp_evidence=audit_path, profile_group_semantics="verified_connection_origin_v1",
            connection_origin_evidence=audit_path, timestamp_packet_tick_evidence=audit_path)
        for name in ("timestamp_evidence", "client_evidence", "independence_evidence", "augmentation_evidence", "label_evidence", "regime_evidence"):
            value = manifest.get(name, "")
            try:
                if not value or not _inside(value, root).is_file() and value != audit_path:
                    raise ValueError("Evidence file absent")
            except ValueError:
                audit["errors"].append(f"{entry['capture_id']}/{entry['client_id']}: missing {name}")
        if detail["strict_issues"] or not rows:
            manifest["review_status"] = "unreviewed"
            audit["errors"].append(f"{entry['capture_id']}/{entry['client_id']}: strict issues or no eligible records")
        if manifest.get("review_status") != "verified":
            manifest["review_status"] = "unreviewed"
            audit["errors"].append(f"{entry['capture_id']}/{entry['client_id']}: evidence requires review")
        manifests.append(manifest)
    record_columns = list(dict.fromkeys([*RECORD_COLUMNS, "connection_id", "flow_start_ns", "flow_end_ns", "available_at_ns", "closure_reason", "is_censored", "is_midstream", "export_eligible", "interface_id", "client_ip", "client_port", "resolver_ip", "resolver_port", "connection_generation", *FEATURES]))
    pd.DataFrame(all_rows, columns=record_columns).to_parquet(output / "records.parquet", index=False)
    pd.DataFrame(all_censored, columns=record_columns).to_parquet(output / "censored_records.parquet", index=False)
    pd.DataFrame(manifests, columns=[*MANIFEST_COLUMNS, "profile_group_semantics", "connection_origin_evidence", "timestamp_packet_tick_evidence"]).to_csv(output / "manifest.csv", index=False)
    audit.update(record_count=len(all_rows), censored_record_count=len(all_censored), strict_status="blocked" if audit["errors"] else "exported_pending_temporal_gate")
    # ready intentionally remains false: full comparison/readiness gate is separate.
    (output / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    return audit
