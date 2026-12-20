#!/usr/bin/env python3
"""Audit leakage, source provenance and temporal readiness without modifying inputs."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from doh_detection.readiness import audit_archives, audit_frame, readiness_decision, render_audit_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PROJECT_ROOT / "data/processed/canonical_flows.parquet")
    parser.add_argument("--split", type=Path, action="append", help="Repeat for split Parquets; default audits both existing baseline split tables")
    parser.add_argument("--source-dir", type=Path, default=PROJECT_ROOT / "sources")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory, never an existing output directory")
    parser.add_argument("--archive-only", action="store_true", help="Standard-library source audit, no pandas/NumPy required")
    parser.add_argument("--pcap-packets", type=int, default=256)
    parser.add_argument("--pcap-files-per-archive", type=int, default=12)
    args = parser.parse_args()
    root = PROJECT_ROOT.resolve()
    output = args.output_dir.resolve()
    if not output.is_relative_to(root) or output.is_relative_to((root / "sources").resolve()):
        raise ValueError("Outputs must be inside the project and outside read-only sources")
    if output.exists():
        raise FileExistsError(f"Refusing to reuse existing output directory: {output}")
    for name, value in (("--input", args.input), ("--source-dir", args.source_dir)):
        if not value.resolve().is_relative_to(root):
            raise ValueError(f"{name} must be inside this project")
    splits = args.split if args.split is not None else [root / "data/splits/anomaly_detection_splits.parquet", root / "data/splits/supervised_baseline_splits.parquet"]
    if any(not path.resolve().is_relative_to(root) for path in splits):
        raise ValueError("All split inputs must be inside this project")
    archives = audit_archives(args.source_dir, pcap_packets=args.pcap_packets, pcap_files_per_archive=args.pcap_files_per_archive)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "archives": archives, "frames": [], "errors": [],
              "inputs": {"canonical": str(args.input.resolve()), "splits": [str(p.resolve()) for p in splits], "sources": str(args.source_dir.resolve())}}
    if not args.archive_only:
        import pandas as pd
        paths = [("canonical", args.input), *((path.stem, path) for path in splits)]
        canonical_frame = None
        for name, path in paths:
            if not path.is_file():
                report["errors"].append(f"Missing input, not audited: {path}")
                continue
            print(f"Auditing {name}: {path}", flush=True)
            frame = pd.read_parquet(path)
            local_report = audit_frame(frame, name=name)
            if name == "canonical":
                canonical_frame = frame
            elif canonical_frame is not None:
                columns = list(canonical_frame)
                equal = all(column in frame for column in columns) and frame[columns].reset_index(drop=True).equals(canonical_frame.reset_index(drop=True))
                local_report["canonical_row_values_and_order_preserved"] = bool(equal)
                if not equal:
                    report["errors"].append(f"Split {name} does not preserve canonical row values/order")
            if local_report.get("exact_and_session_split_checks_passed") is False:
                report["errors"].append(f"Split {name} contains crossing feature/session groups")
            report["frames"].append(local_report)
    canonical = next((frame for frame in report["frames"] if frame["name"] == "canonical"), None)
    report["readiness"] = readiness_decision(canonical, archives)
    output.mkdir(parents=True, exist_ok=False)
    (output / "data_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output / "data_audit.md").write_text(render_audit_markdown(report), encoding="utf-8")
    (output / "readiness_gate.json").write_text(json.dumps(report["readiness"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved audit: {output}")
    print("Main multi-flow readiness: NOT READY; see required provenance evidence")
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
