"""Evaluate a saved model on its untouched test split."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .metrics import per_family_metrics
from .preprocess import transform_bundle
from .research_io import checked_output, sha256
from .schema import ANNOTATION_COLUMNS, FEATURE_COLUMNS, METADATA_COLUMNS, SPLIT_COLUMN


def evaluate_model(
    artifact_path: str | Path,
    *,
    split_path: str | Path | None = None,
    output_dir: str | Path = "results",
    split_name: str = "test",
) -> dict:
    artifact_path = Path(artifact_path)
    bundle = joblib.load(artifact_path)
    if bundle.get("format_version") not in {1, 2}:
        raise ValueError("Unsupported model artifact format")
    if bundle.get("feature_columns") != FEATURE_COLUMNS:
        raise ValueError("Model artifact feature schema does not match this project")
    data_path = Path(split_path or bundle["split_file"])
    frame = pd.read_parquet(data_path)
    if SPLIT_COLUMN not in frame or split_name not in set(frame[SPLIT_COLUMN]):
        raise ValueError(f"Split file has no rows for split={split_name!r}")
    evaluation = frame.loc[frame[SPLIT_COLUMN].eq(split_name)].copy().reset_index(drop=True)
    if evaluation.empty:
        raise ValueError("Evaluation split is empty")

    if bundle.get("split_sha256") and sha256(data_path) != bundle["split_sha256"]:
        raise ValueError("Split contents differ from the training provenance")
    output_dir = checked_output(output_dir)
    for sub, extension, suffix in [("predictions", "parquet", "predictions"), ("metrics", "json", "metrics"), ("plots", "png", "family_recall")]:
        target = output_dir / sub / f"{bundle['model_name']}_{split_name}_{suffix}.{extension}"
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite {target}")
    values = transform_bundle(evaluation, bundle)
    scores = bundle["model"].score_samples(values.to_numpy(dtype=np.float32))
    threshold_name = bundle["primary_threshold"]
    threshold = float(bundle["thresholds"][threshold_name])
    report = {
        "model": bundle["model_name"],
        "experiment": bundle["experiment"],
        "split": split_name,
        "split_file": str(data_path),
        "artifact": str(artifact_path),
        "threshold_name": threshold_name,
        "threshold_policy": bundle["threshold_policy"],
        "target_validation_fpr": bundle["target_validation_fpr"],
        "realized_validation_fpr": bundle["realized_validation_fpr"],
        "thresholds_calibrated_on_validation": bundle["thresholds"],
        "metrics": per_family_metrics(evaluation, scores, threshold),
        "sensitivity": {
            name: per_family_metrics(evaluation, scores, float(value))
            for name, value in bundle["thresholds"].items()
        },
        "test_counts_by_family": evaluation["family"].value_counts().sort_index().astype(int).to_dict(),
    }
    if split_name == "rate_validation" and "rate_challenge" in evaluation:
        challenge_mask = evaluation["rate_challenge"].to_numpy(dtype=bool)
        predicted = scores > threshold
        report["rate_challenge_metrics"] = {
            "definition": "benign Duration < 1 ms and either flow rate > 1,000,000",
            "high_rate": {
                "flows": int(challenge_mask.sum()),
                "false_alarms": int(predicted[challenge_mask].sum()),
                "false_positive_rate": float(predicted[challenge_mask].mean()) if challenge_mask.any() else None,
                "mean_anomaly_score": float(scores[challenge_mask].mean()) if challenge_mask.any() else None,
            },
            "other_rows_in_rate_validation": {
                "flows": int((~challenge_mask).sum()),
                "false_alarms": int(predicted[~challenge_mask].sum()),
                "false_positive_rate": float(predicted[~challenge_mask].mean()) if (~challenge_mask).any() else None,
                "mean_anomaly_score": float(scores[~challenge_mask].mean()) if (~challenge_mask).any() else None,
            },
        }

    output_dir = Path(output_dir)
    predictions_dir = output_dir / "predictions"
    metrics_dir = output_dir / "metrics"
    plots_dir = output_dir / "plots"
    for directory in (predictions_dir, metrics_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    prediction_columns = [
        column for column in METADATA_COLUMNS + ANNOTATION_COLUMNS + [SPLIT_COLUMN, "session_id", "canonical_row_id", "rate_challenge"]
        if column in evaluation
    ]
    predictions = evaluation[prediction_columns].copy()
    predictions["anomaly_score"] = scores
    predictions["threshold"] = threshold
    predictions["predicted_binary_label"] = (scores > threshold).astype("uint8")
    prediction_path = predictions_dir / f"{bundle['model_name']}_{split_name}_predictions.parquet"
    predictions.to_parquet(prediction_path, index=False, compression="zstd")
    report["predictions_file"] = str(prediction_path)

    metrics_path = metrics_dir / f"{bundle['model_name']}_{split_name}_metrics.json"
    report["metrics_file"] = str(metrics_path)
    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _plot_family_recall(report, plots_dir / f"{bundle['model_name']}_{split_name}_family_recall.png")
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))
    print(f"Predictions: {prediction_path}")
    print(f"Metrics: {metrics_path}")
    return report


def _plot_family_recall(report: dict, path: Path) -> None:
    rows = [
        (family, value["recall"])
        for family, value in report["metrics"]["by_family"].items()
        if value.get("recall") is not None
    ]
    if not rows:
        return
    names, recalls = zip(*rows)
    figure, axis = plt.subplots(figsize=(max(8, len(names) * 0.8), 5))
    axis.bar(names, recalls, color="#386cb0")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Recall")
    axis.set_title(f"{report['model']} per-family recall ({report['split']})")
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
