#!/usr/bin/env python3
"""Train an anomaly detector or the supervised baseline."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from doh_detection.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["all", "autoencoder", "isolation_forest", "random_forest"],
        default="all",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--split-dir", type=Path, default=PROJECT_ROOT / "data" / "splits")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "models")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else config["seed"])
    models = (
        ["autoencoder", "isolation_forest", "random_forest"]
        if args.model == "all"
        else [args.model]
    )
    for model_name in models:
        split_name = (
            "supervised_baseline_splits.parquet"
            if model_name == "random_forest"
            else "anomaly_detection_splits.parquet"
        )
        artifact = train_model(
            model_name,
            split_path=args.split_dir / split_name,
            output_dir=args.output_dir,
            config=config,
            seed=seed,
        )
        print(f"Trained {model_name}; saved {artifact}")


if __name__ == "__main__":
    main()
