#!/usr/bin/env python3
"""Evaluate a saved model on test flows and write metrics/predictions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from doh_detection.evaluate import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True,
                        choices=["autoencoder", "isolation_forest", "random_forest"])
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--split-file", type=Path)
    parser.add_argument(
        "--split", default="test", choices=["train", "validation", "rate_validation", "test"]
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    args = parser.parse_args()
    artifact = args.artifact or PROJECT_ROOT / "results" / "models" / f"{args.model}.joblib"
    evaluate_model(artifact, split_path=args.split_file, output_dir=args.output_dir, split_name=args.split)


if __name__ == "__main__":
    main()
