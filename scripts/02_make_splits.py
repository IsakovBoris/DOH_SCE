#!/usr/bin/env python3
"""Create reproducible grouped splits for anomaly and supervised experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from doh_detection.clean_data import validate_canonical
from doh_detection.load_data import load_canonical
from doh_detection.schema import UNSEEN_FAMILIES
from doh_detection.sessionize import assign_session_ids
from doh_detection.split_data import (
    make_anomaly_splits,
    make_supervised_splits,
    split_summary,
)


def write_experiment(frame: pd.DataFrame, output_dir: Path, name: str, summary: dict) -> None:
    parquet_path = output_dir / f"{name}.parquet"
    frame.to_parquet(parquet_path, index=False, compression="zstd")
    report_path = output_dir / f"{name}.summary.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n{name}: {len(frame):,} flows")
    print(frame.groupby(["split", "attack_status", "family"], sort=True).size().to_string())
    print(f"Saved: {parquet_path}")
    print(f"Summary: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    input_path = args.input or PROJECT_ROOT / config["dataset"]
    output_dir = args.output_dir or PROJECT_ROOT / config["output_dir"]
    source_dir = (PROJECT_ROOT / "sources").resolve()
    if output_dir.resolve().is_relative_to(source_dir):
        raise ValueError("Split outputs must not be written inside the read-only sources directory")
    from doh_detection.research_io import checked_output
    checked_output(output_dir)
    for name in ("anomaly_detection_splits", "supervised_baseline_splits"):
        for suffix in (".parquet", ".summary.json"):
            if (output_dir / (name + suffix)).exists():
                raise FileExistsError("Existing split outputs are protected; use a new --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    ratios = config["ratios"]
    seed = int(config["seed"])
    unseen = tuple(config["supervised_baseline"]["unseen_families_test_only"])
    if config.get("group_on") != "session_and_model_features":
        raise ValueError("Splits require session_and_model_features grouping")
    if config["anomaly_detection"].get("train_and_validation") != "benign_only":
        raise ValueError("Anomaly detection splits require benign-only train and validation")
    if config["anomaly_detection"].get("malicious_flows") != "test_only":
        raise ValueError("Anomaly detection splits reserve all malicious flows for test")
    if config["supervised_baseline"].get("random_split_statuses") != ["benign", "known"]:
        raise ValueError("Supervised train/validation/test groups must be benign or known attacks")
    if set(unseen) != set(UNSEEN_FAMILIES):
        raise ValueError("Config unseen_families_test_only does not match the canonical schema")

    canonical = load_canonical(input_path)
    validate_canonical(canonical)
    timeout = int(config["sessionize"]["idle_timeout_seconds"])
    if config["sessionize"].get("bidirectional") is not True:
        raise ValueError("Session grouping must be bidirectional")
    sessionized = assign_session_ids(canonical, idle_timeout_seconds=timeout)
    anomaly = make_anomaly_splits(sessionized, ratios=ratios, seed=seed)
    supervised = make_supervised_splits(
        sessionized, ratios=ratios, seed=seed, unseen_families=unseen
    )
    write_experiment(
        anomaly,
        output_dir,
        "anomaly_detection_splits",
        {"experiment": "anomaly_detection", "seed": seed, "ratios": ratios,
         "policy": "benign-only train/validation; every malicious feature group in test",
         "group_columns": "bidirectional session_id plus all 29 model features",
         "sessionization": {"idle_timeout_seconds": timeout, "bidirectional": True},
         **split_summary(anomaly)},
    )
    write_experiment(
        supervised,
        output_dir,
        "supervised_baseline_splits",
        {"experiment": "supervised_baseline", "seed": seed, "ratios": ratios,
         "policy": "benign and known families grouped-random split; unseen families test-only",
         "unseen_families_test_only": list(unseen),
         "group_columns": "bidirectional session_id plus all 29 model features",
         "sessionization": {"idle_timeout_seconds": timeout, "bidirectional": True},
         **split_summary(supervised)},
    )


if __name__ == "__main__":
    main()
