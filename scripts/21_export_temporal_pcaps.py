#!/usr/bin/env python3
"""Inspect capture packets or export reviewed original capture/client sidecars."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doh_detection.pcap_export import export_pcaps, inspect_capture
from doh_detection.research_io import checked_output, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Bounded packet inspection only; never readiness")
    inspect.add_argument("--capture", required=True)
    inspect.add_argument("--zip-member", help="Exact ZIP member to inspect in place without extraction")
    inspect.add_argument("--max-packets", type=int, default=5000)
    inspect.add_argument("--output-dir", required=True)
    export = commands.add_parser("export", help="Export own16 features and temporal records from sidecar")
    export.add_argument("--config", required=True)
    export.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        output = checked_output(args.output_dir, create=True)
        audit = inspect_capture(args.capture, max_packets=args.max_packets, zip_member=args.zip_member)
        write_json(output / "inspection.json", audit)
        print(json.dumps({"scope": audit["scope"], "ready": False, "strict_status": audit["strict_status"],
            "packets_read": audit.get("packets_read", 0), "output": str(output)}, ensure_ascii=False))
        return 2 if audit["strict_status"] == "failed" else 0
    audit = export_pcaps(args.config, args.output_dir)
    print(json.dumps({"scope": audit["scope"], "ready": False, "strict_status": audit["strict_status"],
        "record_count": audit["record_count"], "censored_record_count": audit["censored_record_count"],
        "output": str(Path(args.output_dir).resolve())}, ensure_ascii=False))
    return 2 if audit["strict_status"] == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
