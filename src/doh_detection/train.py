"""Train models using the experiment-specific, precomputed split files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .models.autoencoder import AutoencoderDetector
from .models.isolation_forest import IsolationForestDetector
from .models.random_forest import RandomForestDetector
from .preprocess import FlowPreprocessor
from .research_io import checked_output, sha256, environment, code_manifest
from .schema import FEATURE_COLUMNS, LABEL_COLUMN, SPLIT_COLUMN
from .metrics import percentile_thresholds, threshold_at_max_fpr


def balanced_random_forest_rows(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Downsample train only: equal benign/malicious and near-equal known families."""
    benign = frame.loc[frame[LABEL_COLUMN].eq(0)]
    malicious = frame.loc[frame[LABEL_COLUMN].eq(1)]
    families = sorted(malicious["family"].unique().tolist())
    if not families or not set(families).issubset({"dns2tcp", "dnscat2", "iodine"}):
        raise ValueError(f"RF train must contain only known CIRA families: {families}")
    if benign.empty:
        raise ValueError("RF needs benign training rows")
    target = min(len(benign), len(malicious), len(families) * min(int((malicious["family"] == f).sum()) for f in families))
    base, remainder = divmod(target, len(families))
    rng = np.random.default_rng(seed)
    sampled_attacks = []
    for index, family in enumerate(families):
        family_rows = malicious.loc[malicious["family"].eq(family)]
        count = base + (index < remainder)
        if count > len(family_rows):
            raise ValueError(f"Not enough {family} rows to balance RF training data")
        sampled_attacks.append(family_rows.sample(n=count, random_state=int(rng.integers(0, 2**31))))
    sampled_benign = benign.sample(n=target, random_state=int(rng.integers(0, 2**31)))
    return pd.concat([sampled_benign, *sampled_attacks]).sample(
        frac=1, random_state=int(rng.integers(0, 2**31))
    )


def prepare_random_forest_training(
    frame: pd.DataFrame, seed: int, sampling: str = "balanced_downsample",
) -> tuple[pd.DataFrame, np.ndarray | None, dict[str, Any]]:
    """Choose original known-CIRA training rows and explicit family weights.

    The legacy strategy calls balanced_random_forest_rows unchanged. weighted_all
    retains input order and every training row; each class has half the total
    weight and each present attack family has the same total weight. Weights
    have mean one. No validation/test/foreign or synthetic rows are introduced.
    """
    if sampling not in {"balanced_downsample", "weighted_all"}:
        raise ValueError("RF sampling must be balanced_downsample or weighted_all")
    required = {LABEL_COLUMN, "family"}
    if sampling == "weighted_all":
        required.add("dataset")
    missing = sorted(required - set(frame))
    if missing:
        raise ValueError(f"RF training missing columns: {missing}")
    if frame.empty or not frame[LABEL_COLUMN].isin([0, 1]).all() or frame["family"].isna().any():
        raise ValueError("RF training requires nonempty rows with valid binary labels and families")
    if "dataset" in frame and (frame["dataset"].isna().any() or not frame["dataset"].eq("CIRA").all()):
        raise ValueError("RF training may contain only known CIRA rows")
    if "split" in frame and (frame["split"].isna().any() or not frame["split"].eq("train").all()):
        raise ValueError("RF training preparation accepts TRAIN rows exclusively")
    known = {"dns2tcp", "dnscat2", "iodine"}
    if not frame["family"].isin(known | {"normal"}).all():
        raise ValueError("RF training contains an unseen or invalid family")
    families = sorted(frame.loc[frame[LABEL_COLUMN].eq(1), "family"].unique().tolist())
    if not families or not set(families).issubset(known):
        raise ValueError(f"RF training may contain only known CIRA attacks: {families}")
    benign = frame[LABEL_COLUMN].eq(0)
    if not benign.any() or not frame.loc[benign, "family"].eq("normal").all():
        raise ValueError("RF benign training rows must be labelled normal")
    expected = np.where(frame["family"].eq("normal"), 0, 1)
    if not np.array_equal(frame[LABEL_COLUMN].to_numpy(), expected):
        raise ValueError("RF family and binary_label disagree")
    if "attack_status" in frame:
        status = np.where(benign, "benign", "known")
        if not np.array_equal(frame["attack_status"].astype(str).to_numpy(), status):
            raise ValueError("RF train must exclude unseen or inconsistent attack_status")
    if sampling == "balanced_downsample":
        chosen = balanced_random_forest_rows(frame, seed)
        weights = None
    else:
        chosen = frame.copy()
        weights = np.empty(len(chosen), dtype=np.float64)
        class_total = len(chosen) / 2.0
        normal = chosen[LABEL_COLUMN].eq(0).to_numpy()
        weights[normal] = class_total / int(normal.sum())
        for family in families:
            mask = chosen["family"].eq(family).to_numpy()
            weights[mask] = class_total / (len(families) * int(mask.sum()))
    effective = np.ones(len(chosen), dtype=np.float64) if weights is None else weights
    metadata = {
        "sampling": sampling, "input_rows": int(len(frame)), "selected_rows": int(len(chosen)),
        "retained_fraction": float(len(chosen) / len(frame)),
        "input_class_counts": {str(k): int(v) for k, v in frame[LABEL_COLUMN].value_counts().sort_index().items()},
        "input_family_counts": {str(k): int(v) for k, v in frame["family"].value_counts().sort_index().items()},
        "selected_class_counts": {str(k): int(v) for k, v in chosen[LABEL_COLUMN].value_counts().sort_index().items()},
        "selected_family_counts": {str(k): int(v) for k, v in chosen["family"].value_counts().sort_index().items()},
        "sample_weight_used": weights is not None, "mean_weight": float(effective.mean()),
        "weight_totals_by_class": {str(label): float(effective[chosen[LABEL_COLUMN].eq(label).to_numpy()].sum()) for label in (0, 1)},
        "weight_totals_by_family": {str(family): float(effective[chosen["family"].eq(family).to_numpy()].sum()) for family in sorted(chosen["family"].unique())},
        "weighting": "equal total classes and equal total present attack families; mean one" if weights is not None else "uniform implicit unit weights; legacy downsampling",
        "row_policy": "original observed training rows only; no augmentation",
    }
    return chosen, weights, metadata


def _load_split(path: str | Path, expected_experiment: str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    if SPLIT_COLUMN not in frame:
        raise ValueError(f"Split file has no {SPLIT_COLUMN}: {path}")
    if not frame[SPLIT_COLUMN].isin(["train", "validation", "rate_validation", "test"]).all():
        raise ValueError("Split file contains unsupported split labels")
    if expected_experiment == "anomaly_detection":
        if not frame.loc[frame[SPLIT_COLUMN].ne("test"), LABEL_COLUMN].eq(0).all():
            raise ValueError("Anomaly detector may train and validate on benign flows only")
    elif expected_experiment == "supervised_baseline":
        if not frame.loc[frame["attack_status"].eq("unseen"), SPLIT_COLUMN].eq("test").all():
            raise ValueError("Unseen attacks must remain test-only")
    from .protocols import audit_split_dataframe
    audit_split_dataframe(frame, mode="anomaly" if expected_experiment == "anomaly_detection" else "supervised", require_all_splits=False)
    return frame


def _train_autoencoder(
    train_values: np.ndarray,
    validation_values: np.ndarray,
    config: dict,
    seed: int,
) -> tuple[AutoencoderDetector, dict]:
    candidates = [int(value) for value in config.get("embedding_dims", [4, 8, 12])]
    results = []
    for index, embedding_dim in enumerate(candidates):
        detector = AutoencoderDetector(
            embedding_dim=embedding_dim,
            max_epochs=int(config.get("max_epochs", 200)),
            patience=int(config.get("patience", 20)),
            min_delta=float(config.get("min_delta", 1e-5)),
            batch_size=int(config.get("batch_size", 256)),
            learning_rate=float(config.get("learning_rate", 1e-3)),
            alpha=float(config.get("alpha", 0.0001)),
            random_state=seed + index,
        ).fit(train_values, validation_values)
        results.append((detector.best_validation_mse_, detector, embedding_dim))
    best_loss, best_detector, best_dim = min(results, key=lambda item: item[0])
    return best_detector, {
        "candidate_embedding_dims": candidates,
        "selected_embedding_dim": best_dim,
        "validation_mse_by_embedding_dim": {
            str(dim): float(loss) for loss, _, dim in results
        },
        "selected_validation_mse": float(best_loss),
        "epochs_trained": best_detector.epochs_trained_,
        "best_epoch": best_detector.best_epoch_,
        "learning_rate": best_detector.learning_rate,
        "batch_size": best_detector.batch_size,
        "alpha": best_detector.alpha,
        "patience": best_detector.patience,
        "max_epochs": best_detector.max_epochs,
        "training_history": best_detector.training_history_,
    }


def train_model(
    model_name: str,
    *,
    split_path: str | Path,
    output_dir: str | Path,
    config: dict,
    seed: int = 42,
) -> Path:
    """Fit one model, calibrate it on benign validation rows, and save bundle."""
    model_specs = {
        "autoencoder": ("anomaly_detection", "anomaly_detection_splits.parquet"),
        "isolation_forest": ("anomaly_detection", "anomaly_detection_splits.parquet"),
        "random_forest": ("supervised_baseline", "supervised_baseline_splits.parquet"),
    }
    if model_name not in model_specs:
        raise ValueError(f"Unsupported model: {model_name}")
    experiment, expected_file = model_specs[model_name]
    if Path(split_path).name != expected_file:
        raise ValueError(f"{model_name} expects {expected_file}")

    output_dir = checked_output(output_dir)
    artifact_path = output_dir / f"{model_name}.joblib"
    if artifact_path.exists():
        raise FileExistsError(f"Refusing to overwrite saved model: {artifact_path}")
    frame = _load_split(split_path, experiment)
    train = frame.loc[frame[SPLIT_COLUMN].eq("train")].copy()
    validation = frame.loc[frame[SPLIT_COLUMN].eq("validation")].copy()
    model_settings = config.get("models", config)
    rf_sample_weight, rf_training_preparation = None, None
    if model_name in {"autoencoder", "isolation_forest"}:
        train = train.loc[train[LABEL_COLUMN].eq(0)].copy()
        validation = validation.loc[validation[LABEL_COLUMN].eq(0)].copy()
    elif model_name == "random_forest":
        train, rf_sample_weight, rf_training_preparation = prepare_random_forest_training(
            train, seed, sampling=model_settings.get("random_forest", {}).get("sampling", "balanced_downsample"),
        )

    if train.empty or validation.empty:
        raise ValueError("Training and validation splits must both be non-empty")
    calibration = validation
    if "validation_role" in validation:
        if not validation["validation_role"].isin(["selection", "calibration"]).all():
            raise ValueError("Every validation row must have selection or calibration role")
        selection = validation.loc[validation["validation_role"].eq("selection")]
        calibration = validation.loc[validation["validation_role"].eq("calibration")]
        if selection.empty or calibration.empty:
            raise ValueError("Disjoint validation selection/calibration subsets must be nonempty")
        from .split_data import leakage_group_ids
        role_groups = leakage_group_ids(validation)
        if validation.assign(_g=role_groups.to_numpy()).groupby("_g")["validation_role"].nunique().gt(1).any():
            raise ValueError("A leakage group crosses validation roles")
        validation = selection
    variant = config.get("preprocessing", {}).get("variant", "baseline")
    preprocessor = FlowPreprocessor(variant, scale=model_name == "autoencoder").fit(train)
    # A feature ablation or float32 conversion may collapse previously distinct
    # original vectors. Refuse hidden model-input equality across partitions.
    audit_values = preprocessor.transform(frame).to_numpy(dtype=np.float32)
    audit_vectors = pd.DataFrame(audit_values)
    audit_keys = audit_vectors.groupby(list(audit_vectors), sort=False, dropna=False).ngroup()
    partition = frame[SPLIT_COLUMN].astype(str).reset_index(drop=True)
    if "validation_role" in frame:
        roles = frame["validation_role"].astype(str).reset_index(drop=True)
        partition = partition.where(partition.ne("validation"), "validation_" + roles)
    crossed = pd.DataFrame({"vector": audit_keys, "partition": partition}).groupby("vector")["partition"].nunique().gt(1)
    if crossed.any():
        raise ValueError(f"{int(crossed.sum())} transformed float32 vectors cross partitions; prepare representation-aware groups before fitting")
    representation_audit = {"dtype": "float32", "distinct_input_vectors": int(audit_keys.nunique()),
                            "cross_partition_input_vectors": 0, "validation_roles_checked": "validation_role" in frame}
    train_values = preprocessor.transform(train).to_numpy(dtype=np.float32)
    validation_values = preprocessor.transform(validation).to_numpy(dtype=np.float32)

    model_config: dict[str, Any]
    model_settings = config.get("models", config)
    if model_name == "autoencoder":
        model, model_config = _train_autoencoder(
            train_values, validation_values, model_settings.get("autoencoder", {}), seed
        )
        score = model.score_samples(validation_values)
    elif model_name == "isolation_forest":
        model = IsolationForestDetector(
            n_estimators=int(model_settings.get("isolation_forest", {}).get("n_estimators", 300)),
            max_samples=model_settings.get("isolation_forest", {}).get("max_samples", "auto"),
            random_state=seed,
            n_jobs=int(model_settings.get("isolation_forest", {}).get("n_jobs", 1)),
        ).fit(train_values)
        score = model.score_samples(validation_values)
        model_config = model_settings.get("isolation_forest", {})
    else:
        model = RandomForestDetector(
            n_estimators=int(model_settings.get("random_forest", {}).get("n_estimators", 400)),
            min_samples_leaf=int(model_settings.get("random_forest", {}).get("min_samples_leaf", 1)),
            max_depth=model_settings.get("random_forest", {}).get("max_depth"),
            max_features=model_settings.get("random_forest", {}).get("max_features", "sqrt"),
            random_state=seed,
            n_jobs=int(model_settings.get("random_forest", {}).get("n_jobs", 1)),
        ).fit(train_values, train[LABEL_COLUMN].to_numpy(dtype=np.uint8), sample_weight=rf_sample_weight)
        score = model.score_samples(validation_values)
        model_config = {
            **model_settings.get("random_forest", {}),
            "sampling": rf_training_preparation["sampling"],
            "training_rows": int(len(train)),
            "balanced_training_rows": int(len(train)) if rf_sample_weight is None else None,
            "balanced_class_counts": train[LABEL_COLUMN].value_counts().to_dict() if rf_sample_weight is None else None,
            "family_counts": train["family"].value_counts().to_dict(),
            "training_preparation": rf_training_preparation,
        }

    calibration_values = preprocessor.transform(calibration).to_numpy(dtype=np.float32)
    calibration_scores = model.score_samples(calibration_values)
    benign_validation_scores = calibration_scores[calibration[LABEL_COLUMN].eq(0).to_numpy()]
    threshold_config = model_settings.get("threshold", {})
    thresholds = percentile_thresholds(
        benign_validation_scores,
        tuple(float(value) for value in threshold_config.get(
            "sensitivity_percentiles", [95, 97.5, 99, 99.5]
        )),
    )
    thresholds["fpr_1_percent"] = threshold_at_max_fpr(
        benign_validation_scores,
        float(threshold_config.get("target_validation_fpr", 0.01)),
    )
    realized_validation_fpr = float(
        np.mean(benign_validation_scores > thresholds["fpr_1_percent"])
    )
    bundle = {
        "format_version": 2,
        "model_name": model_name,
        "experiment": experiment,
        "feature_columns": FEATURE_COLUMNS,
        "model": model,
        "preprocessor": preprocessor,
        "representation_columns": preprocessor.feature_columns_,
        "preprocessing_variant": variant,
        "representation_audit": representation_audit,
        "thresholds": thresholds,
        "primary_threshold": "fpr_1_percent",
        "threshold_policy": "calibrated on benign validation scores at a maximum 1% validation FPR",
        "target_validation_fpr": float(threshold_config.get("target_validation_fpr", 0.01)),
        "realized_validation_fpr": realized_validation_fpr,
        "seed": seed,
        "train_rows_used": int(len(train)),
        "validation_rows_used": int(len(validation)),
        "calibration_rows_used": int(len(calibration)),
        "calibration_benign_rows": int(len(benign_validation_scores)),
        "validation_roles_disjoint": "validation_role" in frame,
        "environment": environment(),
        "code_sha256": code_manifest(),
        "config": config,
        "split_sha256": sha256(split_path),
        "model_config": model_config,
        "split_file": str(Path(split_path)),
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / f"{model_name}.joblib"
    joblib.dump(bundle, artifact_path, compress=3)
    return artifact_path
