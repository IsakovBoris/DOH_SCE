#!/usr/bin/env python3
"""Create a rate-aware challenge split without changing the baseline split.

One benign leakage group with extreme flow rates is moved from the existing
test partition into ``rate_validation``. The ordinary validation remains an
independent threshold-calibration set; the other extreme-rate group remains in
test. All rows in a session/feature connected component stay together.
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

from doh_detection.clean_data import validate_canonical
from doh_detection.split_data import leakage_group_ids


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(input_path: Path, output_dir: Path, threshold: float, max_duration: float) -> tuple[Path, Path]:
    from doh_detection.research_io import checked_output
    checked_output(output_dir)
    if any((output_dir / name).exists() for name in ("anomaly_detection_splits.parquet", "anomaly_detection_splits.summary.json")):
        raise FileExistsError("Existing rate split is protected; use a new --output-dir")
    frame = pd.read_parquet(input_path)
    required = {"split", "session_id", "binary_label", "Duration", "FlowSentRate", "FlowReceivedRate"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input split is missing required columns: {missing}")
    if set(frame["split"].unique()) != {"train", "validation", "test"}:
        raise ValueError("Input must contain train, validation, and test rows")

    validate_canonical(frame.drop(columns=["session_id", "split"]))
    groups = leakage_group_ids(frame)
    rate_mask = (
        frame["binary_label"].eq(0)
        & frame["Duration"].lt(max_duration)
        & (frame["FlowSentRate"].gt(threshold) | frame["FlowReceivedRate"].gt(threshold))
    )
    high = frame.loc[rate_mask, ["split", "binary_label"]].copy()
    high["group"] = groups.loc[high.index]
    group_rows = (
        high.groupby("group", sort=False)
        .size()
        .rename("high_rate_flows")
        .to_frame()
        .join(frame.assign(_group=groups.to_numpy()).groupby("_group", sort=False).size().rename("group_rows"))
        .join(frame.assign(_group=groups.to_numpy()).groupby("_group", sort=False)["split"].first().rename("original_split"))
    )

    candidates = group_rows.loc[group_rows["original_split"].eq("test")]
    if len(candidates) < 2:
        raise ValueError("Need at least two high-rate benign groups in test to create development validation")
    selected_group = int(candidates.sort_values(["high_rate_flows", "group_rows"], ascending=False).index[0])
    selected_rows = groups.eq(selected_group)
    if not frame.loc[selected_rows, "binary_label"].eq(0).all():
        raise ValueError("Selected high-rate leakage group contains malicious rows")
    if not frame.loc[selected_rows, "split"].eq("test").all():
        raise ValueError("Selected leakage group is not wholly in the original test split")

    result = frame.copy()
    result.loc[selected_rows, "split"] = "rate_validation"
    result["rate_challenge"] = rate_mask.to_numpy(dtype=bool)
    after_groups = pd.DataFrame({"group": groups, "split": result["split"]})
    if after_groups.groupby("group")["split"].nunique().gt(1).any():
        raise AssertionError("A session/feature leakage group crossed splits")
    if not result.loc[result["split"].isin(["train", "validation", "rate_validation"]), "binary_label"].eq(0).all():
        raise AssertionError("Anomaly train and validation partitions must contain benign rows only")
    if not result.loc[result["binary_label"].eq(1), "split"].eq("test").all():
        raise AssertionError("All malicious flows must remain in test")

    validation_high = result["split"].eq("rate_validation") & rate_mask
    test_high = result["split"].eq("test") & rate_mask
    if not validation_high.any() or not test_high.any():
        raise AssertionError("Expected high-rate benign rows in both validation and test")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "anomaly_detection_splits.parquet"
    summary_path = output_dir / "anomaly_detection_splits.summary.json"
    result.to_parquet(output_path, index=False, compression="zstd")
    selected = group_rows.loc[selected_group].to_dict()
    summary = {
        "experiment": "rate_feature_development",
        "source_split": str(input_path),
        "source_split_sha256": sha256(input_path),
        "rows": int(len(result)),
        "rows_by_split": result["split"].value_counts().sort_index().astype(int).to_dict(),
        "high_rate_definition": {
            "either_rate_above": threshold,
            "duration_below_seconds": max_duration,
            "benign_only": True,
        },
        "rate_challenge_column": "rate_challenge",
        "moved_group": {
            "group_id": selected_group,
            "original_split": "test",
            "new_split": "rate_validation",
            "group_rows": int(selected["group_rows"]),
            "target_high_rate_rows": int(selected["high_rate_flows"]),
        },
        "high_rate_benign_rows_by_split": {
            split: int((result["split"].eq(split) & rate_mask).sum())
            for split in ("train", "validation", "rate_validation", "test")
        },
        "validation_roles": {
            "validation": "threshold calibration and early stopping",
            "rate_validation": "benign high-rate challenge evaluation only",
        },
        "high_rate_groups_remaining_in_test": int(candidates.shape[0] - 1),
        "leakage_groups_crossing_splits": 0,
        "malicious_rows_in_train_or_validation": 0,
        "methodology_note": (
            "This is a development split derived from a previously inspected test split. "
            "Use it to compare preprocessing candidates, not as an untouched final evaluation. "
            "A fresh independent holdout is required for a blind final result."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved split: {output_path}")
    print(f"Saved summary: {summary_path}")
    return output_path, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "anomaly_detection_splits.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "rate_experiment",
    )
    parser.add_argument("--rate-threshold", type=float, default=1_000_000.0)
    parser.add_argument("--duration-below", type=float, default=0.001)
    args = parser.parse_args()
    prepare(args.input, args.output_dir, args.rate_threshold, args.duration_below)


if __name__ == "__main__":
    main()
