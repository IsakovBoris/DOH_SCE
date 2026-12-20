#!/usr/bin/env python3
"""Inspect temporal readiness; optionally prepare windows after every gate passes.

Default mode only writes an audit report. This script never trains a detector.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from doh_detection.temporal import (
    BEHAVIOR_FEATURES, SCORE_FEATURES, assess_temporal_readiness, prepare_temporal_windows,
)


def load_table(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("Only CSV and Parquet inputs are supported")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "configs" / "temporal_manifest.example.csv")
    parser.add_argument("--records", type=Path, help="Verified exact temporal records; canonical table is insufficient")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory only; existing paths are never overwritten")
    parser.add_argument("--window-seconds", type=float, default=30)
    parser.add_argument("--short-flow-seconds", type=float, default=1)
    parser.add_argument("--skip-capture-hash", action="store_true", help="Inspection only; always leaves readiness blocked")
    parser.add_argument("--prepare", action="store_true", help="Prepare features if ready; does not run multi-flow experiment")
    args = parser.parse_args()
    if not args.output_dir.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        parser.error("--output-dir must be inside the selected project folder")
    for source_path in (args.manifest, args.records):
        if source_path is not None and not source_path.resolve().is_relative_to(PROJECT_ROOT.resolve()):
            parser.error("All inputs must be inside the selected project folder")
    if args.output_dir.exists():
        parser.error("--output-dir already exists; use a new directory to preserve results")
    if (PROJECT_ROOT / "sources").resolve() in [args.output_dir.resolve(), *args.output_dir.resolve().parents]:
        parser.error("Outputs under sources/ are forbidden")
    manifest = load_table(args.manifest)
    records = load_table(args.records)
    report = assess_temporal_readiness(manifest, records, project_root=PROJECT_ROOT, verify_capture_files=not args.skip_capture_hash)
    def checksum(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    report["manifest_sha256"] = checksum(args.manifest)
    report["records_sha256"] = checksum(args.records) if args.records else None
    report.update(mode="prepare" if args.prepare else "inspect_only", manifest=str(args.manifest), records=str(args.records) if args.records else None)
    # Create once, only after reading inputs and validating requested destination.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.prepare and not report["ready"]:
        (args.output_dir / "readiness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        raise SystemExit(2)
    if args.prepare:
        windows, window_audit = prepare_temporal_windows(records, manifest, project_root=PROJECT_ROOT,
                                                  window_seconds=args.window_seconds, short_flow_seconds=args.short_flow_seconds)
        report.update(window_audit)
        windows.to_parquet(args.output_dir / "windows.parquet", index=False)
        schema = {"behavior_features": BEHAVIOR_FEATURES, "score_features": SCORE_FEATURES,
                  "exclude_from_model": [name for name in windows if name not in BEHAVIOR_FEATURES + SCORE_FEATURES],
                  "training": "not executed; fit preprocessing/model on train only after documented readiness review"}
        (args.output_dir / "window_schema.json").write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "readiness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
