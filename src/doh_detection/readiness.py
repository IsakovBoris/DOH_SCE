"""Read-only provenance, leakage, and temporal-readiness audits.

Archive inspection is standard-library only and streams members without extracting
or changing reference files. Numerical dependencies are imported only for Parquet.
Evidence of packet precision does not establish capture independence or client
identity. A readiness gate remains closed until those facts are documented.
"""
from __future__ import annotations

import csv
import hashlib
import io
import ipaddress
import json
import re
import struct
import zipfile
from fractions import Fraction
from collections import Counter
from pathlib import Path
from typing import BinaryIO

from .schema import FEATURE_COLUMNS, KNOWN_FAMILIES, UNSEEN_FAMILIES


_TIME_RE = re.compile(r"(?:T|\s)\d{1,2}:\d{2}(?::(?P<seconds>\d{2})(?:[.,](?P<fraction>\d+))?)?")


def timestamp_precision(value: object) -> str:
    """Report the precision represented by text, not measurement accuracy."""
    match = _TIME_RE.search(str(value))
    if not match:
        return "missing_or_unrecognized"
    if match.group("fraction"):
        return "fractional_seconds"
    if match.group("seconds") is not None:
        return "seconds"
    return "minutes"


def sample_classic_pcap(stream: BinaryIO, max_packets: int = 256) -> dict:
    """Inspect packet timestamps and addresses in a bounded classic-PCAP sample.

    No flow inference, TLS request count, or client assignment is attempted.
    PCAPNG enhanced-packet blocks are sampled using interface timestamp units.
    """
    if max_packets <= 0:
        raise ValueError("max_packets must be positive")
    header = stream.read(24)
    if len(header) < 24:
        return {"status": "truncated_header", "sample_packets": 0}
    formats = {
        b"\xd4\xc3\xb2\xa1": ("<", 1000000),
        b"\xa1\xb2\xc3\xd4": (">", 1000000),
        b"\x4d\x3c\xb2\xa1": ("<", 1000000000),
        b"\xa1\xb2\x3c\x4d": (">", 1000000000),
    }
    if header[:4] == b"\x0a\x0d\x0d\x0a":
        return sample_pcapng(stream, prefix=header, max_packets=max_packets)
    if header[:4] not in formats:
        return {"status": "unrecognized_magic", "sample_packets": 0}
    endian, units = formats[header[:4]]
    _, _, _, _, snaplen, network = struct.unpack(endian + "HHIIII", header[4:])
    timestamps, addresses, tcp_syn_pairs = [], Counter(), Counter()
    truncated = False
    bytes_read = 24
    for _ in range(max_packets):
        packet_header = stream.read(16)
        if not packet_header:
            break
        if len(packet_header) != 16:
            truncated = True
            break
        seconds, fraction, included, original = struct.unpack(endian + "IIII", packet_header)
        if included > 16 * 1024 * 1024 or fraction >= units:
            return {"status": "invalid_packet_header", "sample_packets": len(timestamps)}
        data = stream.read(included)
        bytes_read += 16 + len(data)
        if len(data) != included:
            truncated = True
            break
        ticks = seconds * units + fraction
        timestamps.append(ticks)
        offset = 14 if network == 1 else (0 if network in (101, 228) else None)
        ethertype = int.from_bytes(data[12:14], "big") if network == 1 and len(data) >= 14 else None
        if network == 1 and ethertype in (0x8100, 0x88A8) and len(data) >= 18:
            ethertype, offset = int.from_bytes(data[16:18], "big"), 18
        ipv4 = offset is not None and len(data) >= offset + 20 and data[offset] >> 4 == 4
        if ipv4 and (network != 1 or ethertype == 0x0800):
            source = str(ipaddress.ip_address(data[offset + 12:offset + 16]))
            destination = str(ipaddress.ip_address(data[offset + 16:offset + 20]))
            addresses[source] += 1
            addresses[destination] += 1
            tcp = offset + (data[offset] & 15) * 4
            if data[offset + 9] == 6 and len(data) >= tcp + 14:
                flags = data[tcp + 13]
                if flags & 0x02 and not flags & 0x10:
                    tcp_syn_pairs[f"{source} -> {destination}"] += 1
    positive_deltas = [b - a for a, b in zip(timestamps, timestamps[1:]) if b > a]
    return {
        "status": "truncated_packets" if truncated else "sampled",
        "timestamp_units_per_second": units, "snaplen": snaplen, "linktype": network,
        "sample_packets": len(timestamps), "sample_bytes_read": bytes_read,
        "packet_timestamps_with_subsecond_component": sum(t % units != 0 for t in timestamps),
        "packet_timestamps_with_nonzero_seconds_in_minute": sum((t // units) % 60 != 0 for t in timestamps),
        "minimum_positive_delta_seconds": min(positive_deltas) / units if positive_deltas else None,
        "out_of_order_timestamps": sum(b < a for a, b in zip(timestamps, timestamps[1:])),
        "first_timestamp_ticks": timestamps[0] if timestamps else None,
        "last_sample_timestamp_ticks": timestamps[-1] if timestamps else None,
        "observed_ipv4_addresses": dict(addresses.most_common(20)),
        "observed_initial_tcp_syn_pairs": dict(tcp_syn_pairs.most_common(20)),
        "scope": "bounded packet sample; address roles and TLS request counts unverified",
    }



def sample_pcapng(stream: BinaryIO, *, prefix: bytes = b"", max_packets: int = 256,
                  max_blocks: int = 4096) -> dict:
    """Bounded PCAPNG sampling with per-interface timestamp resolution.

    Supports enhanced and obsolete packet blocks, multiple sections/interfaces,
    decimal/binary if_tsresol and if_tsoffset. Simple Packet Blocks lack timestamps
    and are counted separately. Does not infer independence from packet samples.
    """
    buffered = bytearray(prefix)
    bytes_read, block_count, no_timestamp = 0, 0, 0
    interfaces, all_units, times = [], set(), []
    endian, error = None, None

    def read(size):
        nonlocal bytes_read
        part = bytes(buffered[:size])
        del buffered[:size]
        remainder = stream.read(size - len(part)) if len(part) < size else b""
        bytes_read += len(part) + len(remainder)
        return part + remainder

    while len(times) < max_packets and block_count < max_blocks:
        header = read(12)
        if not header:
            break
        if len(header) != 12:
            error = "truncated_block_header"
            break
        is_section = header[:4] == b"\x0a\x0d\x0d\x0a"
        if is_section:
            bom = header[8:12]
            if bom == b"\x4d\x3c\x2b\x1a":
                endian = "<"
            elif bom == b"\x1a\x2b\x3c\x4d":
                endian = ">"
            else:
                error = "invalid_byte_order_magic"
                break
            interfaces = []
        if endian is None:
            error = "missing_section_header"
            break
        kind, length = struct.unpack(endian + "II", header[:8])
        if length < 12 or length % 4 or length > 16 * 1024 * 1024:
            error = "invalid_block_length"
            break
        tail = read(length - 12)
        if len(tail) != length - 12:
            error = "truncated_block"
            break
        block_count += 1
        block = header + tail
        if struct.unpack(endian + "I", block[-4:])[0] != length:
            error = "block_length_mismatch"
            break
        body = block[8:-4]
        if kind == 1:  # Interface Description Block.
            if len(body) < 8:
                error = "truncated_interface"
                break
            units, offset = 1000000, 0
            options, position = body[8:], 0
            while position + 4 <= len(options):
                code, option_length = struct.unpack(endian + "HH", options[position:position + 4])
                if not code:
                    break
                value = options[position + 4:position + 4 + option_length]
                if len(value) != option_length:
                    error = "truncated_interface_option"
                    break
                if code == 9 and option_length == 1:
                    resolution = value[0]
                    units = (2 ** (resolution & 127)) if resolution & 128 else 10 ** resolution
                if code == 14 and option_length == 8:
                    offset = struct.unpack(endian + "q", value)[0]
                position += 4 + ((option_length + 3) // 4) * 4
            interfaces.append({"units": units, "offset": offset, "linktype": struct.unpack(endian + "H", body[:2])[0]})
            all_units.add(units)
        elif kind in (6, 2):  # Enhanced Packet Block or obsolete Packet Block.
            if len(body) < 20:
                error = "truncated_packet_block"
                break
            if kind == 6:
                interface, high, low, captured, original = struct.unpack(endian + "IIIII", body[:20])
            else:
                interface, drops, high, low, captured, original = struct.unpack(endian + "HHIIII", body[:20])
            if interface >= len(interfaces) or len(body) < 20 + captured:
                error = "invalid_packet_interface_or_length"
                break
            settings = interfaces[interface]
            times.append(Fraction((high << 32) | low, settings["units"]) + settings["offset"])
        elif kind == 3:
            no_timestamp += 1
    positive = [b - a for a, b in zip(times, times[1:]) if b > a]
    return {
        "status": error or "sampled_pcapng", "format": "pcapng", "sample_packets": len(times),
        "sample_blocks": block_count, "sample_bytes_read": bytes_read,
        "interface_timestamp_units_per_second": sorted(all_units),
        "packet_timestamps_with_subsecond_component": sum(t.denominator != 1 for t in times),
        "packet_timestamps_with_nonzero_seconds_in_minute": sum(int(t) % 60 != 0 for t in times),
        "minimum_positive_delta_seconds": float(min(positive)) if positive else None,
        "out_of_order_timestamps": sum(b < a for a, b in zip(times, times[1:])),
        "first_timestamp_seconds": float(times[0]) if times else None,
        "last_sample_timestamp_seconds": float(times[-1]) if times else None,
        "simple_packet_blocks_without_timestamps": no_timestamp,
        "scope": "bounded PCAPNG packet sample; endpoints/client roles and TLS request counts unverified",
    }


def scan_csv_stream(stream, max_rows: int | None = None) -> dict:
    """Count labels and textual timestamp precision without materializing a CSV."""
    reader = csv.DictReader(stream)
    fields = reader.fieldnames or []
    precision, labels, sources, destinations = Counter(), Counter(), Counter(), Counter()
    rows, null_times = 0, 0
    for row in reader:
        if max_rows is not None and rows >= max_rows:
            break
        rows += 1
        stamp = row.get("TimeStamp", "")
        null_times += not bool(stamp)
        precision[timestamp_precision(stamp)] += 1
        labels[row.get("Label", row.get("family", "<absent>"))] += 1
        sources[row.get("SourceIP", "<absent>")] += 1
        destinations[row.get("DestinationIP", "<absent>")] += 1
    return {
        "rows_scanned": rows, "scope": "full_member" if max_rows is None else "bounded_sample",
        "columns": fields, "timestamp_text_precision": dict(precision),
        "missing_timestamps": null_times, "labels": dict(labels),
        "unique_source_ips": len(sources), "unique_destination_ips": len(destinations),
        "top_source_ips": dict(sources.most_common(30)),
        "top_destination_ips": dict(destinations.most_common(30)),
    }


def audit_archives(source_dir: str | Path, *, pcap_packets: int = 256,
                   pcap_files_per_archive: int = 12) -> dict:
    """Inventory ZIPs and scan relevant CSVs; never extract archive members.

    l1 tables are excluded because they are non-DoH classification inputs, not
    the canonical benign/malicious DoH task. All l2/l3 and original HKD CSVs are
    fully scanned, with packet samples evenly spread over sorted PCAP members.
    """
    if pcap_files_per_archive <= 0:
        raise ValueError("pcap_files_per_archive must be positive")
    archives = []
    for path in sorted(Path(source_dir).rglob("*.zip")):
        item = {"path": str(path.resolve()), "size_bytes": path.stat().st_size,
                "csvs": [], "pcap_samples": [], "readme_evidence": []}
        with zipfile.ZipFile(path) as archive:
            files = [entry for entry in archive.infolist() if not entry.is_dir()]
            pcaps = sorted([entry for entry in files if entry.filename.lower().endswith((".pcap", ".pcapng"))],
                           key=lambda entry: entry.filename)
            item["member_count"] = len(files)
            item["pcap_count"] = len(pcaps)
            item["pcap_uncompressed_bytes"] = sum(entry.file_size for entry in pcaps)
            item["pcap_members"] = [{"member": e.filename, "size_bytes": e.file_size,
                                      "crc32": f"{e.CRC:08x}"} for e in pcaps]
            item["skipped_l1_members"] = []
            for entry in files:
                lower = entry.filename.lower()
                if "readme" in Path(lower).name and entry.file_size < 100000:
                    content = archive.read(entry).decode("utf-8-sig", errors="replace")
                    evidence = [line.strip() for line in content.splitlines()
                                if any(word in line.lower() for word in
                                       ("augmentation", "augment", "normal doh", "excel", "pcap", "multiple", "client"))]
                    item["readme_evidence"].append({"member": entry.filename, "lines": evidence})
                if not lower.endswith(".csv"):
                    continue
                if Path(lower).name.startswith("l1"):
                    item["skipped_l1_members"].append(entry.filename)
                    continue
                with archive.open(entry) as binary:
                    with io.TextIOWrapper(binary, encoding="utf-8-sig", errors="replace", newline="") as stream:
                        scanned = scan_csv_stream(stream)
                item["csvs"].append({"member": entry.filename, "size_bytes": entry.file_size, **scanned})
            if pcaps:
                count = min(len(pcaps), pcap_files_per_archive)
                indices = {round(i * (len(pcaps) - 1) / max(1, count - 1)) for i in range(count)}
                # Always include every full 48h capture in addition to bounded segments.
                indices.update(i for i, e in enumerate(pcaps) if "/DoH-Pcaps-48h/" in e.filename)
                for index in sorted(indices):
                    entry = pcaps[index]
                    with archive.open(entry) as stream:
                        sampled = sample_classic_pcap(stream, pcap_packets)
                    item["pcap_samples"].append({"member": entry.filename, **sampled})
        archives.append(item)
    return {
        "archives": archives,
        "scope": "ZIP inventory, full relevant CSV scans, bounded classic-PCAP and PCAPNG packet samples",
        "cautions": [
            "Minute precision is inadequate for sub-minute flow start intervals; fractional packet timestamps alone do not validate extractor behaviour.",
            "Full 48h and segmented PCAPs may overlap. Never treat them as independent captures without overlap/packet-lineage verification.",
            "Archive member names are capture candidates; augmented CSV rows lack a verified mapping to original PCAP records.",
            "Observed IP addresses and TCP initiators do not establish client identity behind a DoH proxy or NAT.",
            "TLS-encrypted packet data cannot confirm one DoH request per TLS connection without generation logs, decryptable traces, or an authenticated dataset specification.",
        ],
    }


def _group_audit(frame, group_ids, name: str) -> dict:
    import pandas as pd
    work = pd.DataFrame({"group": group_ids.to_numpy()}, index=frame.index)
    sizes = work["group"].value_counts()
    result = {"criterion": name, "groups": int(len(sizes)),
              "repeated_groups": int(sizes.gt(1).sum()),
              "rows_in_repeated_groups": int(sizes.loc[sizes.gt(1)].sum()),
              "rows_repeating_group": int(len(frame) - len(sizes)),
              "max_group_rows": int(sizes.max()) if len(sizes) else 0}
    for column in ("split", "family", "dataset", "binary_label", "SourceIP"):
        if column not in frame:
            continue
        work[column] = frame[column].to_numpy()
        diversity = work.groupby("group", sort=False, dropna=False)[column].nunique(dropna=False)
        crossed = diversity.gt(1)
        result[f"groups_crossing_{column}"] = int(crossed.sum())
        result[f"rows_in_groups_crossing_{column}"] = int(sizes.reindex(crossed.index[crossed]).sum())
        if column == "split":
            result["crossing_split_examples"] = [
                {"group": str(group), "splits": sorted(work.loc[work.group.eq(group), "split"].astype(str).unique().tolist())}
                for group in crossed.index[crossed][:10]
            ]
    return result


def audit_frame(frame, *, name: str = "frame") -> dict:
    """Audit exact/session/connected groups and candidate augmentation profiles.

    Candidate augmentation groups are evidence of repeated measurements, not a
    claim that every feature duplicate is an augmentation copy. Near-duplicates
    cannot be validated without source-record lineage.
    """
    import numpy as np
    import pandas as pd
    from .split_data import feature_group_ids, leakage_group_ids

    required = set(FEATURE_COLUMNS + ["dataset", "family", "binary_label", "TimeStamp", "SourceIP", "DestinationIP"])
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing audit columns: {missing}")
    features = feature_group_ids(frame)
    result = {"name": name, "rows": int(len(frame)), "columns": frame.columns.tolist(),
              "feature_columns": FEATURE_COLUMNS,
              "counts": frame.groupby(["dataset", "family", "binary_label"], dropna=False).size().reset_index(name="rows").to_dict(orient="records"),
              "missing_numeric_cells": int(frame[FEATURE_COLUMNS].isna().sum().sum()),
              "nonfinite_numeric_cells": int(np.isinf(frame[FEATURE_COLUMNS].to_numpy(dtype=float)).sum()),
              "capture_id_present": "capture_id" in frame,
              "client_id_present": "client_id" in frame,
              "source_record_id_present": "source_record_id" in frame,
              "timestamp_text_precision": dict(Counter(map(timestamp_precision, frame["TimeStamp"]))),
              "checks": [_group_audit(frame, features, "all_model_feature_values")],
              "candidate_augmentation_profiles": []}
    if "session_id" in frame:
        sessions = pd.Series(pd.factorize(frame["session_id"], sort=False)[0], index=frame.index)
        result["checks"].append(_group_audit(frame, sessions, "session_id"))
        connected = leakage_group_ids(frame)
        result["checks"].append(_group_audit(frame, connected, "connected_session_and_feature_groups"))
    # Identical feature vector plus represented timestamp, ignoring endpoint IDs.
    profile_keys = pd.DataFrame({"dataset": frame.dataset, "family": frame.family,
                                 "timestamp": frame.TimeStamp.astype(str), "features": features})
    profile_ids = profile_keys.groupby(profile_keys.columns.tolist(), dropna=False, sort=False).ngroup()
    result["checks"].append(_group_audit(frame, profile_ids, "same_family_dataset_time_features_ignoring_endpoints"))
    for (dataset, family), subset in frame.groupby(["dataset", "family"], dropna=False, sort=True):
        ids = features.loc[subset.index]
        counts = ids.value_counts()
        result["candidate_augmentation_profiles"].append({
            "dataset": str(dataset), "family": str(family), "rows": int(len(subset)),
            "unique_exact_feature_vectors": int(ids.nunique()),
            "repetition_multiplicity_histogram": {str(k): int(v) for k, v in counts.value_counts().sort_index().items()},
            "unique_source_ips": int(subset.SourceIP.nunique()),
            "timestamp_text_precision": dict(Counter(map(timestamp_precision, subset.TimeStamp))),
        })
    # Same feature multiset per source can reveal entire repeated client profiles,
    # independent of absolute time shift and client IP; ordering is not asserted.
    client_profiles = []
    work = frame[["dataset", "family", "SourceIP"]].copy()
    work["feature_group"] = features.to_numpy()
    for (dataset, family, source), client in work.groupby(["dataset", "family", "SourceIP"], sort=True, dropna=False):
        signature = hashlib.sha256(json.dumps(sorted(Counter(client.feature_group).items())).encode()).hexdigest()
        client_profiles.append({"dataset": str(dataset), "family": str(family), "source_ip": str(source),
                                "rows": int(len(client)), "feature_multiset_sha256": signature})
    signatures = Counter((p["dataset"], p["family"], p["feature_multiset_sha256"]) for p in client_profiles)
    result["repeated_client_feature_profiles"] = [p for p in client_profiles if signatures[(p["dataset"], p["family"], p["feature_multiset_sha256"])] > 1]
    result["benign_provider_candidates"] = (
        frame.loc[frame.binary_label.eq(0)].groupby(["dataset", "DestinationIP"], dropna=False)
        .size().reset_index(name="rows").to_dict(orient="records")
    )
    result["benign_counts_by_dataset"] = {str(k): int(v) for k, v in frame.loc[frame.binary_label.eq(0), "dataset"].value_counts().items()}
    split_violations = sum(check.get("groups_crossing_split", 0) for check in result["checks"][:3])
    result["exact_and_session_split_checks_passed"] = split_violations == 0 if "split" in frame and "session_id" in frame else None
    if "split" in frame and "session_id" not in frame:
        result["incomplete_session_audit"] = "session_id absent; feature checks alone cannot pass a session audit"
    if "split" in frame:
        result["split_counts"] = frame.groupby(["split", "dataset", "family", "binary_label"], dropna=False).size().reset_index(name="rows").to_dict(orient="records")
        result["malicious_train_or_validation_rows"] = int((frame.binary_label.eq(1) & frame.split.isin(["train", "validation"])).sum())
        result["unseen_train_or_validation_rows"] = int((frame.family.isin(UNSEEN_FAMILIES) & frame.split.isin(["train", "validation"])).sum())
        result["known_families_present"] = sorted(set(frame.family) & set(KNOWN_FAMILIES))
    result["limitations"] = [
        "Exact grouping detects copied feature measurements; it cannot exclude modified or rounded augmentation copies without source lineage.",
        "session_id grouping uses endpoints and timeout, not independent capture boundaries. It does not establish a capture-disjoint holdout.",
        "SourceIP profiles are diagnostic; SourceIP is not a verified client_id.",
        "Previously inspected test sets are development evidence, not a new blinded final holdout.",
    ]
    return result


def readiness_decision(canonical: dict | None, archives: dict) -> dict:
    """Conservative evidence gate. Inventory cannot authorize a temporal study."""
    pcaps = [sample for archive in archives.get("archives", []) for sample in archive.get("pcap_samples", [])]
    packet_precision_found = any(sample.get("packet_timestamps_with_subsecond_component", 0) > 0 for sample in pcaps)
    benign_counts = canonical.get("benign_counts_by_dataset", {}) if canonical else {}
    return {
        "ready_for_main_multiflow": False,
        "packet_subsecond_precision_observed": packet_precision_found,
        "cross_provider_ready": False,
        "cross_dataset_ready": False,
        "dga_multiple_connections_confirmed": False,
        "canonical_benign_counts_by_dataset": benign_counts,
        "required_before_main_multiflow": [
            "A reviewed, evidence-linked provenance manifest mapping every chosen capture to dataset, scenario, label, client/proxy role, and original source.",
            "Comparable independent benign and malicious temporal captures; independent benign HKD traffic is not established by combined CIRA/HKD tables.",
            "Choose original full captures OR segments and verify overlap and augmentation lineage; do not count artificial clients as independent observations.",
            "Re-extract precise flow start/end times from selected PCAPs with documented extractor version and capture-local identifiers.",
            "Confirm DGA Multiple Connections mode using generation settings/logs or equivalent source evidence; DGA family name alone is insufficient.",
            "Capture-/scenario-disjoint development and final evaluation with documented time-window labeling, decision-time availability, and no overlapping windows across splits.",
        ],
        "required_for_cross_provider": [
            "Verified resolver-to-provider mapping with collection dates; destination IP alone is insufficient.",
            "Independent benign captures from held-out providers with comparable client/application scenarios, enough independent units, and untouched threshold calibration.",
        ],
        "required_for_cross_dataset": [
            "Independent target-dataset benign traffic, matching feature definitions/extractor, and a documented target-domain test protocol.",
            "Report current CIRA-trained/HKD-malicious evaluation as combined unseen-family/domain-shift evidence; it cannot estimate target-domain benign FPR.",
        ],
    }


def render_audit_markdown(report: dict) -> str:
    """Human-readable audit, retaining detailed measurements in JSON."""
    lines = ["# Data provenance and experiment readiness audit", "",
             "All input data and prior outputs were read only. Detailed evidence is in `data_audit.json`.", "",
             "## Readiness decision", "",
             "**Main multi-flow experiment: NOT READY.** Inventory alone does not establish comparable independent sequences.", ""]
    for key in ("ready_for_main_multiflow", "packet_subsecond_precision_observed", "cross_provider_ready", "cross_dataset_ready", "dga_multiple_connections_confirmed"):
        lines.append(f"- `{key}`: `{report['readiness'][key]}`")
    lines.extend(["", "## Canonical and split evidence", ""])
    for frame in report.get("frames", []):
        lines.extend([f"### {frame['name']}", "", f"Rows: {frame['rows']:,}; timestamp text precision: `{frame['timestamp_text_precision']}`.",
                      f"Benign counts by dataset: `{frame['benign_counts_by_dataset']}`.",
                      f"capture_id/client_id/source_record_id present: {frame['capture_id_present']}/{frame['client_id_present']}/{frame['source_record_id_present']}.", "",
                      "| Group criterion | Groups | Repeated rows beyond first | Groups crossing split |", "|---|---:|---:|---:|"])
        for check in frame["checks"]:
            lines.append(f"| {check['criterion']} | {check['groups']:,} | {check['rows_repeating_group']:,} | {check.get('groups_crossing_split', 'not a split table')} |")
        lines.extend(["", f"Repeated candidate client profiles: {len(frame['repeated_client_feature_profiles'])}.", ""])
        for group in frame["candidate_augmentation_profiles"]:
            lines.append(f"- {group['dataset']} / {group['family']}: {group['rows']:,} rows; {group['unique_exact_feature_vectors']:,} unique feature vectors; multiplicities `{group['repetition_multiplicity_histogram']}`; timestamp text precision `{group['timestamp_text_precision']}`.")
        lines.append("")
    lines.extend(["## Archive evidence", ""])
    for archive in report["archives"]["archives"]:
        lines.extend([f"### {Path(archive['path']).name}", "", f"PCAP members: {archive['pcap_count']}; relevant CSV scans: {len(archive['csvs'])}; packet samples: {len(archive['pcap_samples'])}.", ""])
        for evidence in archive["readme_evidence"]:
            lines.append(f"README member: `{evidence['member']}`")
            lines.extend([f"- {line}" for line in evidence["lines"]])
        groups = {}
        for member in archive["csvs"]:
            # Aggregate original per-segment CSVs to keep the report readable.
            key = ("original full-capture/combined CSVs (overlapping)" if "/DoH-CSVs-48h/" in member["member"] else
                   "original segmented CSVs" if "/DoH-CSVs/" in member["member"] else member["member"])
            item = groups.setdefault(key, {"members": 0, "rows": 0, "precision": Counter(), "labels": Counter()})
            item["members"] += 1
            item["rows"] += member["rows_scanned"]
            item["precision"].update(member["timestamp_text_precision"])
            item["labels"].update(member["labels"])
        for name, group in groups.items():
            lines.append(f"- `{name}`: {group['members']} member(s), {group['rows']:,} rows, timestamp precision `{dict(group['precision'])}`, labels `{dict(group['labels'])}`.")
        samples = archive["pcap_samples"]
        fractional = sum(item.get("packet_timestamps_with_subsecond_component", 0) for item in samples)
        sampled_packets = sum(item.get("sample_packets", 0) for item in samples)
        lines.extend([f"- Sampled {sampled_packets:,} packets; {fractional:,} have fractional-second timestamps. This verifies observed packet text/numeric resolution only.", ""])
    lines.extend(["## Required evidence and changes", ""])
    for category in ("required_before_main_multiflow", "required_for_cross_provider", "required_for_cross_dataset"):
        lines.append(f"### {category.replace('_', ' ')}")
        lines.append("")
        lines.extend([f"- {text}" for text in report["readiness"][category]])
        lines.append("")
    lines.extend(["## Scope and limitations", ""])
    lines.extend(f"- {text}" for text in report["archives"]["cautions"])
    if report.get("errors"):
        lines.extend(["", "## Incomplete checks", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    return "\n".join(lines) + "\n"
