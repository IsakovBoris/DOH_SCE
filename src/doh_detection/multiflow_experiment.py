"""Capture-disjoint temporal comparison; synthetic checks are never research results.

The extractor uses its own documented 16 features, not the unavailable original
NFStream feature definitions. Pure-capture labels do not establish attack onset.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .models.paper_autoencoder import TensorflowAutoencoder
from .temporal import BEHAVIOR_FEATURES, MANIFEST_COLUMNS, assess_temporal_readiness, prepare_temporal_windows

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = dict(primary_window_seconds=30, window_seconds=[10, 30, 60],
                target_false_alerts_per_client_hour=1.0, seed=42,
                bootstrap_repetitions=500, min_test_captures_per_class=2,
                flow_epochs=30, isolation_forest_trees=300)


def _validate_config(config):
    result = dict(config)
    widths = result["window_seconds"]
    if not isinstance(widths, list) or not widths:
        raise ValueError("window_seconds must be a nonempty list")
    for key in ("primary_window_seconds", "seed", "bootstrap_repetitions", "min_test_captures_per_class", "flow_epochs", "isolation_forest_trees"):
        value = result[key]
        if isinstance(value, bool) or not np.isfinite(value) or int(value) != value:
            raise ValueError(f"{key} must be a finite integer")
        result[key] = int(value)
    for value in widths:
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0 or int(value) != value:
            raise ValueError("Window widths must be positive integer seconds")
    if len(set(widths)) != len(widths): raise ValueError("Window widths must be unique")
    result["window_seconds"] = [int(value) for value in widths]
    if result["primary_window_seconds"] not in widths: raise ValueError("Primary width must be declared")
    if result["bootstrap_repetitions"] < 0 or result["seed"] < 0:
        raise ValueError("Bootstrap repetitions and seed must be nonnegative")
    if result["min_test_captures_per_class"] < 2:
        raise ValueError("At least two independent test captures per class are required for formal results")
    if min(result["flow_epochs"], result["isolation_forest_trees"]) < 1:
        raise ValueError("Epoch and tree counts must be positive")
    budget = float(result["target_false_alerts_per_client_hour"])
    if not np.isfinite(budget) or budget < 0: raise ValueError("Alert budget must be nonnegative and finite")
    result["target_false_alerts_per_client_hour"] = budget
    return result


def _provenance(root, paths):
    files = {}
    for key, path in paths.items():
        if path is not None and Path(path).is_file():
            value = Path(path).resolve()
            files[key] = dict(path=str(value.relative_to(root)) if value.is_relative_to(root) else str(value), sha256=_digest(value))
        else: files[key] = None
    versions = {}
    for name in ("numpy", "pandas", "pyarrow", "scikit-learn", "joblib", "tensorflow", "tensorflow-macos", "keras"):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    return dict(files=files, environment=dict(python=sys.version, executable=sys.executable, machine=platform.machine(), packages=versions))


def _json(path, value):
    def convert(item):
        if isinstance(item, dict): return {str(k): convert(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)): return [convert(v) for v in item]
        if isinstance(item, np.generic): return convert(item.item())
        if isinstance(item, float) and not np.isfinite(item): return None
        if isinstance(item, Path): return str(item)
        return item
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(convert(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""): digest.update(block)
    return digest.hexdigest()


def threshold_at_alert_budget(scores, exposure_hours, budget_per_client_hour=1.0):
    """Strict > threshold, complete tie groups, observed benign calibration only."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Nonempty finite calibration scores required")
    hours, budget = float(exposure_hours), float(budget_per_client_hour)
    if not np.isfinite([hours, budget]).all() or hours <= 0 or budget < 0:
        raise ValueError("Positive exposure and nonnegative finite alert budget required")
    allowed = int(math.floor(hours * budget + 1e-12))
    unique = np.unique(values)
    if allowed >= len(values):
        threshold = float(np.nextafter(unique[0], -np.inf))
        if not np.isfinite(threshold): threshold = float(unique[0])
    else:
        # At most allowed values can be strictly above this order statistic.
        threshold = float(np.sort(values)[len(values) - allowed - 1])
    count = int(np.count_nonzero(values > threshold))
    return dict(threshold=threshold, calibration_alerts=count,
                calibration_decisions=int(len(values)), benign_client_hours=hours,
                target_false_alerts_per_client_hour=budget,
                observed_false_alerts_per_client_hour=count / hours,
                one_alert_per_client_hour_granularity=1.0 / hours,
                threshold_rule="strict score > threshold; ties excluded together",
                limitation="Observed calibration control is not a population or test guarantee")


def comparison_exposure(manifest, window_seconds=(10, 30, 60)):
    """Identical monitoring horizon for all methods and all declared widths."""
    widths = [int(v) for v in window_seconds]
    if not widths or any(v <= 0 or v != raw for v, raw in zip(widths, window_seconds)):
        raise ValueError("Window widths must be positive integer seconds")
    quantum = math.lcm(*widths)
    result = manifest.copy()
    result["analysis_start"] = pd.to_datetime(result["capture_start_utc"], utc=True, format="mixed")
    finish = pd.to_datetime(result["capture_end_utc"], utc=True, format="mixed")
    duration = (finish - result["analysis_start"]).dt.total_seconds()
    usable = np.floor(duration / quantum) * quantum
    if (usable <= 0).any():
        raise ValueError(f"Every capture/client needs at least {quantum} seconds of monitoring")
    result["analysis_end"] = result["analysis_start"] + pd.to_timedelta(usable, unit="s")
    result["monitoring_hours"] = usable / 3600.0
    result["excluded_trailing_seconds"] = duration - usable
    result["common_horizon_quantum_seconds"] = quantum
    return result


def aggregate_frozen_scores(windows):
    """No learned stack: empty windows are in exposure, never score alarms."""
    out = windows.copy()
    active = out["record_count"].gt(0)
    for name in ("score_max", "score_mean", "alert_fraction"):
        out[name] = pd.to_numeric(out[name], errors="coerce")
        out.loc[~active, name] = np.nan
        if not np.isfinite(out.loc[active, name].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite active-window {name}")
    return out


def _point(table):
    benign = table["binary_label"].eq(0)
    attack = table["binary_label"].eq(1)
    hours = float(table.loc[benign, "monitoring_hours"].sum())
    alerts = int(table.loc[benign, "alerts"].sum())
    nattack = int(attack.sum())
    detections = int(table.loc[attack, "detected"].sum())
    attack_decisions = int(table.loc[attack, "decisions"].sum())
    benign_decisions = int(table.loc[benign, "decisions"].sum())
    return dict(benign_false_alerts=alerts, benign_client_hours=hours,
                false_alerts_per_client_hour=alerts / hours if hours else None,
                malicious_capture_clients=nattack, detected_capture_clients=detections,
                capture_client_detection_rate=detections / nattack if nattack else None,
                attack_decisions=attack_decisions, benign_decisions=benign_decisions,
                benign_decision_fpr=alerts / benign_decisions if benign_decisions else None,
                scenario_positive_decision_fraction=float(table.loc[attack, "alerts"].sum()) / attack_decisions if attack_decisions else None,
                median_first_alert_since_monitoring_start_seconds=(
                    float(table.loc[attack & table["detected"].eq(1), "first_alert_since_monitoring_start_seconds"].median())
                    if detections else None),
                episode_recall=None, attack_onset_detection_delay_seconds=None)


def _group_statistics(table, groups):
    """FA count, benign hours, detected attack captures, attack capture count."""
    out = np.zeros((len(groups), 4), dtype=float)
    lookup = {str(group): index for index, group in enumerate(groups)}
    for row in table.to_dict("records"):
        index = lookup[str(row["independent_capture_id"])]
        if int(row["binary_label"]) == 0:
            out[index, 0] += int(row["alerts"])
            out[index, 1] += float(row["monitoring_hours"])
        else:
            out[index, 2] += int(row["detected"])
            out[index, 3] += 1
    return out


def _bootstrap_ratios(statistics, draws):
    sums = statistics[draws].sum(axis=1)
    values = np.full((len(draws), 2), np.nan)
    for column, (numerator, denominator) in enumerate(((0, 1), (2, 3))):
        np.divide(sums[:, numerator], sums[:, denominator], out=values[:, column], where=sums[:, denominator] > 0)
    return values


def bootstrap_capture_metrics(table, *, repetitions=500, seed=42):
    """Ratio of totals; retain every client of a resampled independent capture."""
    point = _point(table)
    groups = table["independent_capture_id"].astype(str).unique()
    class_counts = {str(label): int(table.loc[table["binary_label"].eq(label), "independent_capture_id"].nunique()) for label in (0, 1)}
    result = dict(point=point, independent_captures=int(len(groups)), independent_captures_by_class=class_counts,
                  repetitions=int(repetitions), unit="independent_capture_id; all clients and observations together",
                  intervals={}, notes=[])
    if len(groups) < 2 or repetitions < 2:
        result["notes"].append("Insufficient independent captures/resamples; confidence intervals unavailable")
        return result
    if len(groups) < 20: result["notes"].append("Fewer than 20 independent captures; percentile coverage may be unstable")
    statistics = _group_statistics(table, groups)
    rng = np.random.default_rng(seed)
    samples = np.full((int(repetitions), 2), np.nan)
    batch = max(1, min(64, 1_000_000 // len(groups)))
    for start in range(0, int(repetitions), batch):
        count = min(batch, int(repetitions) - start)
        draws = rng.integers(0, len(groups), size=(count, len(groups)))
        samples[start:start + count] = _bootstrap_ratios(statistics, draws)
    for column, (name, label) in enumerate((("false_alerts_per_client_hour", 0), ("capture_client_detection_rate", 1))):
        values = samples[:, column]
        values = values[np.isfinite(values)]
        if class_counts[str(label)] < 2:
            result["notes"].append(f"{name}: fewer than two independent class-{label} captures; confidence interval unavailable")
            continue
        if len(values) >= 2:
            lower, upper = np.quantile(values, [.025, .975])
            result["intervals"][name] = dict(lower=float(lower), upper=float(upper), confidence=.95, valid_resamples=len(values))
            if lower == upper: result["notes"].append(f"{name}: degenerate empirical interval is not zero population uncertainty")
    return result


def paired_capture_bootstrap(table, *, reference="flow", repetitions=500, seed=42):
    """Shared capture draws preserve pairing between every method."""
    methods = sorted(set(table["method"]) - {reference})
    groups = table["independent_capture_id"].astype(str).unique()
    if reference not in set(table["method"]) or len(groups) < 2 or repetitions < 2:
        return dict(reference=reference, comparisons={}, note="Paired intervals unavailable")
    reference_table = table.loc[table["method"].eq(reference)]
    expected = set(zip(reference_table["capture_id"], reference_table["client_id"]))
    for method in methods:
        current = table.loc[table["method"].eq(method)]
        if set(zip(current["capture_id"], current["client_id"])) != expected:
            raise ValueError("Paired methods must cover identical capture/client observations")
    all_methods = [reference, *methods]
    statistics = {method: _group_statistics(table.loc[table["method"].eq(method)], groups) for method in all_methods}
    names = ("false_alerts_per_client_hour", "capture_client_detection_rate")
    samples = {method: np.full((int(repetitions), 2), np.nan) for method in methods}
    rng = np.random.default_rng(seed)
    batch = max(1, min(64, 1_000_000 // len(groups)))
    for start in range(0, int(repetitions), batch):
        count = min(batch, int(repetitions) - start)
        draws = rng.integers(0, len(groups), size=(count, len(groups)))
        baseline = _bootstrap_ratios(statistics[reference], draws)
        for method in methods:
            samples[method][start:start + count] = _bootstrap_ratios(statistics[method], draws) - baseline
    baseline = _point(reference_table)
    class_counts = {label: int(reference_table.loc[reference_table["binary_label"].eq(label), "independent_capture_id"].nunique()) for label in (0, 1)}
    comparisons = {}
    for method in methods:
        point = _point(table.loc[table["method"].eq(method)])
        comparisons[method] = {}
        for column, name in enumerate(names):
            values = samples[method][:, column]
            values = values[np.isfinite(values)]
            interval = np.quantile(values, [.025, .975]).tolist() if len(values) >= 2 and class_counts[column] >= 2 else None
            comparisons[method][name] = dict(difference=(point[name] - baseline[name]) if point[name] is not None and baseline[name] is not None else None,
                                            percentile_95_interval=interval, valid_resamples=len(values))
    return dict(reference=reference, comparisons=comparisons,
                unit="identical independent-capture draws for all methods", conditional_on="one frozen fitted model per method")


def _capture_table(exposure, scored, *, method, time_column, eligible=None):
    rows = []
    scores = scored if eligible is None else scored.loc[eligible]
    for meta in exposure.to_dict("records"):
        subset = scores.loc[scores["capture_id"].eq(meta["capture_id"]) & scores["client_id"].eq(meta["client_id"])]
        alarms = subset.loc[subset["is_alert"].astype(bool)]
        first = (pd.to_datetime(alarms[time_column], utc=True, format="mixed").min() - meta["analysis_start"]).total_seconds() if len(alarms) else None
        rows.append(dict(method=method, capture_id=meta["capture_id"], client_id=meta["client_id"],
                         independent_capture_id=meta["independent_capture_id"], family=meta["family"],
                         binary_label=int(meta["binary_label"]), split=meta["split"],
                         monitoring_hours=float(meta["monitoring_hours"]), decisions=len(subset), alerts=len(alarms),
                         detected=int(bool(len(alarms))), first_alert_since_monitoring_start_seconds=float(first) if first is not None else np.nan,
                         attack_onset_detection_delay_seconds=None, episode_recall=None))
    return pd.DataFrame(rows)


def _scoped_path(path, root):
    value = Path(path).resolve()
    if not value.is_relative_to(root) or value.is_relative_to(root / "sources"):
        raise ValueError("Paths must be within selected project and outside sources/")
    return value


def _load_table(path):
    return pd.read_parquet(path) if Path(path).suffix.lower() == ".parquet" else pd.read_csv(path)


def synthetic_fixture(root, features):
    """Clearly labelled unit fixtures, not PCAP or empirical provenance."""
    evidence = root / "SYNTHETIC_ONLY.txt"
    evidence.write_text("SYNTHETIC SELF-CHECK ONLY. Deterministic generated observations, not research data.\n", encoding="utf-8")
    rng = np.random.default_rng(42)
    manifests, records = [], []
    for split in ("train", "validation", "test"):
        for label in (0, 1):
            for replica in range(2):
                cap = f"synthetic-{split}-{label}-{replica}"
                capture = root / (cap + ".fixture")
                capture.write_text(cap + " SYNTHETIC NOT PCAP\n", encoding="utf-8")
                meta = {name: str(evidence.relative_to(root)) for name in MANIFEST_COLUMNS}
                meta.update(capture_id=cap, client_id="synthetic-client", source_dataset="SYNTHETIC_NOT_RESEARCH",
                            provider="synthetic-provider", family="normal" if label == 0 else "synthetic-tunnel",
                            binary_label=label, split=split, independent_capture_id=cap, augmentation_origin_id=cap,
                            augmentation_status="original_only", comparison_group="synthetic-comparison",
                            capture_path=capture.name, capture_sha256=_digest(capture),
                            capture_start_utc="2024-01-01T00:00:00Z", capture_end_utc="2024-01-01T00:03:00Z",
                            timestamp_precision="subsecond", timestamp_provenance="flow_export_exact",
                            traffic_regime="benign" if label == 0 else "tunnel", review_status="verified",
                            reviewed_by="synthetic-unit-fixture-only", reviewed_at_utc="2024-01-02T00:00:00Z")
                manifests.append(meta)
                for idx in range(15 if label == 0 else 45):
                    beginning = pd.Timestamp("2024-01-01T00:00:00Z") + pd.Timedelta(seconds=idx * (10 if label == 0 else 3) + 1.125)
                    end = beginning + pd.Timedelta(seconds=.2)
                    values = rng.lognormal(mean=1 + 2 * label, sigma=.3, size=len(features))
                    row = dict(flow_id=f"{cap}-{idx}", capture_id=cap, client_id="synthetic-client",
                               flow_start=beginning.isoformat(), flow_end=end.isoformat(), available_at=end.isoformat(),
                               out_bytes=float(values[0]), in_bytes=float(values[1]),
                               profile_group=f"{cap}-profile-{idx}", origin_group=f"{cap}-origin-{idx}",
                               split=split, connection_id=f"{cap}-connection-{idx}")
                    row.update(zip(features, values.tolist()))
                    records.append(row)
    return pd.DataFrame(manifests), pd.DataFrame(records)


def run_comparison(*, output_dir, config_path=None, manifest_path=None, records_path=None,
                   allow_pilot=False, synthetic_self_check=False, project_root=None):
    root = Path(project_root or PROJECT_ROOT).resolve()
    output = _scoped_path(output_dir, root)
    output.mkdir(parents=True, exist_ok=False)
    cfg = dict(DEFAULTS)
    if config_path is not None:
        config_path = _scoped_path(config_path, root)
        cfg.update(json.loads(config_path.read_text(encoding="utf-8")))
    cfg = _validate_config(cfg)
    widths = list(cfg["window_seconds"])
    if int(cfg["primary_window_seconds"]) not in widths:
        raise ValueError("Primary width must be one of the declared widths")
    from .pcap_export import FEATURES
    features = list(FEATURES)
    if len(features) != 16: raise ValueError("Own extractor must provide exactly 16 frozen features")
    if synthetic_self_check:
        if manifest_path is not None or records_path is not None:
            raise ValueError("Synthetic self-check cannot accept real data")
        fixture = output / "synthetic_fixture"
        fixture.mkdir()
        manifest, records = synthetic_fixture(fixture, features)
        # Evidence paths are relative to the real selected project.
        for name in ["capture_path", "timestamp_evidence", "client_evidence", "independence_evidence", "augmentation_evidence", "label_evidence", "regime_evidence"]:
            manifest[name] = manifest[name].map(lambda value: str((fixture / value).relative_to(root)))
        manifest.to_csv(fixture / "manifest.csv", index=False)
        records.to_parquet(fixture / "records.parquet", index=False)
        cfg["flow_epochs"], cfg["isolation_forest_trees"] = 1, 10
        manifest_path, records_path = fixture / "manifest.csv", fixture / "records.parquet"
    else:
        manifest = _load_table(_scoped_path(manifest_path, root)) if manifest_path is not None and Path(manifest_path).is_file() else None
        records = _load_table(_scoped_path(records_path, root)) if records_path is not None and Path(records_path).is_file() else None
    provenance = _provenance(root, dict(manifest=manifest_path, records=records_path, config=config_path,
                                         comparison_module=Path(__file__),
                                         pcap_export=root / "src/doh_detection/pcap_export.py",
                                         temporal=root / "src/doh_detection/temporal.py",
                                         paper_autoencoder=root / "src/doh_detection/models/paper_autoencoder.py",
                                         runner=root / "scripts/22_compare_multiflow.py"))
    audit = assess_temporal_readiness(manifest, records, project_root=root)
    errors = list(audit["errors"])
    counts = {}
    if manifest is not None and records is not None and audit["ready"]:
        manifest = manifest.copy()
        manifest["binary_label"] = manifest["binary_label"].astype(int)
        records = records.copy()
        # Optional denormalized annotations must agree; manifest remains authority.
        for name in ("binary_label", "family", "independent_capture_id"):
            if name in records:
                joined = records[["capture_id", "client_id", name]].merge(
                    manifest[["capture_id", "client_id", name]], on=["capture_id", "client_id"],
                    suffixes=("_record", "_manifest"), validate="many_to_one")
                left, right = joined[name + "_record"], joined[name + "_manifest"]
                if name == "binary_label":
                    equal = pd.to_numeric(left, errors="coerce").eq(pd.to_numeric(right, errors="coerce"))
                else: equal = left.astype("string").eq(right.astype("string"))
                if not equal.fillna(False).all(): errors.append(f"Record {name} disagrees with manifest")
                records = records.drop(columns=name)
        if set(manifest["split"]) != {"train", "validation", "test"}:
            errors.append("Capture-disjoint train, validation and test are all required")
        for split in ("train", "validation", "test"):
            if manifest.loc[manifest["split"].eq(split) & manifest["binary_label"].eq(0)].empty:
                errors.append(f"Independent benign {split} captures required")
        if manifest.loc[manifest["split"].eq("test") & manifest["binary_label"].eq(1)].empty:
            errors.append("Independent malicious test captures required")
        counts = {str(label): int(manifest.loc[manifest["split"].eq("test") & manifest["binary_label"].eq(label), "independent_capture_id"].nunique()) for label in (0, 1)}
        scarce = any(count < int(cfg["min_test_captures_per_class"]) for count in counts.values())
        if scarce and not allow_pilot:
            errors.append("Insufficient independent test captures per class; collect data or explicitly run --allow-pilot")
        missing = sorted(set(features) - set(records))
        if missing: errors.append(f"Missing common extractor features: {missing}")
        if not missing:
            numeric = records[features].apply(pd.to_numeric, errors="coerce")
            if np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any(): errors.append("Infinite flow features are unsupported")
            if (records[features].notna() & numeric.isna()).any().any():
                errors.append("Non-numeric non-missing flow feature values are unsupported")
        try:
            exposure = comparison_exposure(manifest, widths)
            annotated = records.merge(exposure[["capture_id", "client_id", "binary_label", "analysis_start", "analysis_end"]],
                                      on=["capture_id", "client_id"], validate="many_to_one")
            arrivals = pd.to_datetime(annotated["available_at"], utc=True, format="mixed")
            observed = arrivals.ge(annotated["analysis_start"]) & arrivals.lt(annotated["analysis_end"])
            benign_train = observed & annotated["split"].eq("train") & annotated["binary_label"].eq(0)
            benign_cal = observed & annotated["split"].eq("validation") & annotated["binary_label"].eq(0)
            if not benign_train.any(): errors.append("No benign training flows inside common analysis horizon")
            if not benign_cal.any(): errors.append("No benign calibration flows inside common analysis horizon")
            if not missing:
                for name in features:
                    if pd.to_numeric(annotated.loc[benign_train, name], errors="coerce").isna().all():
                        errors.append(f"No observed benign training values inside common horizon for {name}")
        except ValueError as exc: errors.append(str(exc))
    else:
        scarce = True
    readiness = dict(audit, comparison_ready=not errors, comparison_errors=errors,
                     independent_test_captures_by_class=counts,
                     research_data=not synthetic_self_check,
                     scope="three-method capture-disjoint temporal comparison", provenance=provenance)
    _json(output / "readiness.json", readiness)
    status = "synthetic_self_check" if synthetic_self_check else ("pilot" if scarce else "formal_capture_comparison")
    if errors:
        summary = dict(status="blocked", fitting_performed=False, reasons=errors, research_data=not synthetic_self_check)
        _json(output / "summary.json", summary)
        return summary
    limitations = ["Own 16 extractor features; not the original NFStream16 mapping or a new article replication.",
                  "Pure capture/client labels only. Episode recall and attack-onset delay are unavailable.",
                  "Scenario-positive decision fraction is not attack-flow recall: capture labels do not prove that each flow is malicious.",
                  "Capture-client detection can be saturated and does not establish within-capture episode recall.",
                  "One fixed model seed; uncertainty is conditional on fitted models and identified captures.",
                  "Observed calibration budget does not guarantee test/population false-alert control.",
                  "Completion events and completed-flow bytes, not true connection-start/request rates.",
                  "No comparison uses test to select its window width, model, features or threshold."]
    plan = dict(config=cfg, status=status, feature_columns=features, feature_space="own_pcap16_v1",
                flow_architecture=[16, 62, 9, 62, 16], flow_training="benign train only; MinMax/imputer fit train only; last epoch; training-only monitoring",
                aggregation="frozen max, mean and fraction; no learned score stack",
                alert_semantics="one alert per flow/window, no cooldown or retrospective merging",
                primary_window_seconds=cfg["primary_window_seconds"], sensitivity_widths=[v for v in widths if v != cfg["primary_window_seconds"]],
                common_horizon="largest complete multiple of LCM(widths); empty windows retained",
                extraction_status="synthetic not research" if synthetic_self_check else "reviewed gated records",
                limitations=limitations, provenance=provenance)
    _json(output / "frozen_plan.json", plan)
    exposure.to_csv(output / "monitoring_exposure.csv", index=False)
    refs = exposure[["capture_id", "client_id", "analysis_start", "analysis_end", "binary_label", "family", "independent_capture_id"]]
    complete = records.merge(refs, on=["capture_id", "client_id"], validate="many_to_one")
    arrivals = pd.to_datetime(complete["available_at"], utc=True, format="mixed")
    eligible_flow = arrivals.ge(complete["analysis_start"]) & arrivals.lt(complete["analysis_end"])
    complete = complete.loc[eligible_flow].copy()
    train = complete.loc[complete["split"].eq("train") & complete["binary_label"].eq(0)]
    cal = complete.loc[complete["split"].eq("validation") & complete["binary_label"].eq(0)]
    if train.empty or cal.empty: raise ValueError("No benign train/calibration flows inside common analysis horizon")
    processor = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", MinMaxScaler(clip=False))])
    xtrain = processor.fit_transform(train[features])
    model = TensorflowAutoencoder(hidden_layers=(62, 9, 62), batch_normalization=True,
                                  activation="relu", output_activation="linear", learning_rate=.001,
                                  batch_size=32, max_epochs=int(cfg["flow_epochs"]), seed=int(cfg["seed"]), checkpoint="last")
    model.fit(xtrain, xtrain)
    model.save(output / "flow_autoencoder")
    joblib.dump(processor, output / "flow_preprocessor.joblib")
    scored = records.copy()
    scored["anomaly_score"] = model.score_samples(processor.transform(scored[features]))
    flow_cal_scores = model.score_samples(processor.transform(cal[features]))
    cal_hours = float(exposure.loc[exposure["split"].eq("validation") & exposure["binary_label"].eq(0), "monitoring_hours"].sum())
    budget = float(cfg["target_false_alerts_per_client_hour"])
    flow_calibration = threshold_at_alert_budget(flow_cal_scores, cal_hours, budget)
    scored["is_alert"] = (scored["anomaly_score"] > flow_calibration["threshold"]).astype("uint8")
    scored.to_parquet(output / "flow_scores.parquet", index=False)
    prediction_path = output / "prediction_protocol.json"
    _json(prediction_path, dict(fitting_capture_ids=sorted(train["capture_id"].unique()),
                                calibration_capture_ids=sorted(cal["capture_id"].unique()),
                                test_used_for_fitting=False, calibration=flow_calibration,
                                training_monitoring="training data itself; fixed last epoch; no validation-driven stopping", status=status))
    manifest = manifest.copy()
    manifest["prediction_evidence"] = str(prediction_path.relative_to(root))
    current = scored.merge(refs, on=["capture_id", "client_id"], validate="many_to_one")
    time = pd.to_datetime(current["available_at"], utc=True, format="mixed")
    current = current.loc[time.ge(current["analysis_start"]) & time.lt(current["analysis_end"])].copy()
    current["decision_time"] = pd.to_datetime(current["available_at"], utc=True, format="mixed")
    current["method"] = "flow"
    event_frames = [current.loc[current["is_alert"].astype(bool), ["flow_id", "capture_id", "client_id", "method", "decision_time", "anomaly_score"]]]
    capture_tables = [_capture_table(exposure, current, method="flow", time_column="available_at")]
    calibrations = {"flow": flow_calibration}
    window_audits = {}
    for width in widths:
        windows, waudit = prepare_temporal_windows(scored, manifest, project_root=root, window_seconds=width)
        windows = windows.merge(exposure[["capture_id", "client_id", "analysis_end"]], on=["capture_id", "client_id"], validate="many_to_one")
        windows = windows.loc[pd.to_datetime(windows["decision_time"], utc=True, format="mixed").le(windows["analysis_end"])].copy()
        windows = aggregate_frozen_scores(windows)
        window_audits[str(width)] = waudit
        wcal = windows["split"].eq("validation") & windows["binary_label"].astype(int).eq(0)
        active = windows["record_count"].gt(0)
        for score_name in ("score_max", "score_mean", "alert_fraction"):
            method = f"aggregate_{score_name}_{width}s"
            calibration = threshold_at_alert_budget(windows.loc[wcal & active, score_name], cal_hours, budget)
            values = windows.copy()
            values["anomaly_score"] = values[score_name]
            values["is_alert"] = (active & values[score_name].gt(calibration["threshold"])).astype("uint8")
            values["method"] = method
            calibrations[method] = calibration
            capture_tables.append(_capture_table(exposure, values, method=method, time_column="decision_time"))
            event_frames.append(values.loc[values["is_alert"].astype(bool), ["capture_id", "client_id", "method", "decision_time", "anomaly_score"]])
            windows[method + "_is_alert"] = values["is_alert"]
        wtrain = windows["split"].eq("train") & windows["binary_label"].astype(int).eq(0)
        names = [name for name in BEHAVIOR_FEATURES if name in windows and pd.to_numeric(windows.loc[wtrain, name], errors="coerce").notna().any()]
        wprocessor = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler())])
        x = wprocessor.fit_transform(windows.loc[wtrain, names])
        forest = IsolationForest(n_estimators=int(cfg["isolation_forest_trees"]), random_state=int(cfg["seed"]), n_jobs=1).fit(x)
        values = windows.copy()
        values["anomaly_score"] = -forest.score_samples(wprocessor.transform(values[names]))
        method = f"behavior_if_{width}s"
        calibration = threshold_at_alert_budget(values.loc[wcal, "anomaly_score"], cal_hours, budget)
        values["is_alert"] = values["anomaly_score"].gt(calibration["threshold"]).astype("uint8")
        values["method"] = method
        calibrations[method] = calibration
        joblib.dump(dict(model=forest, preprocessor=wprocessor, features=names, calibration=calibration,
                         window_seconds=width, feature_selection_scope="benign training only"), output / f"behavior_if_{width}s.joblib")
        capture_tables.append(_capture_table(exposure, values, method=method, time_column="decision_time"))
        event_frames.append(values.loc[values["is_alert"].astype(bool), ["capture_id", "client_id", "method", "decision_time", "anomaly_score"]])
        windows["behavior_if_anomaly_score"] = values["anomaly_score"]
        windows["behavior_if_is_alert"] = values["is_alert"]
        windows.to_parquet(output / f"windows_{width}s.parquet", index=False)
    tables = pd.concat(capture_tables, ignore_index=True)
    tables.to_csv(output / "per_capture_metrics.csv", index=False)
    pd.concat(event_frames, ignore_index=True).to_parquet(output / "alert_events.parquet", index=False)
    _json(output / "calibration.json", calibrations)
    _json(output / "window_audits.json", window_audits)
    test = tables.loc[tables["split"].eq("test")]
    kwargs = dict(repetitions=int(cfg["bootstrap_repetitions"]), seed=int(cfg["seed"]))
    metrics = {}
    for method, subset in test.groupby("method"):
        report = bootstrap_capture_metrics(subset, **kwargs)
        report["by_attack_family"] = {family: bootstrap_capture_metrics(subset.loc[subset["binary_label"].eq(0) | subset["family"].eq(family)], **kwargs)
                                      for family in sorted(subset.loc[subset["binary_label"].eq(1), "family"].unique())}
        report["decision_unit"] = "flow" if method == "flow" else "window"
        metrics[method] = report
    summary = dict(status=status, research_data=not synthetic_self_check, fitting_performed=True,
                   primary_window_seconds=cfg["primary_window_seconds"], metrics=metrics,
                   independent_test_captures_by_class=counts, limitations=limitations,
                   excluded_flow_records_outside_common_horizon=int(len(records) - len(complete)))
    _json(output / "paired_bootstrap.json", paired_capture_bootstrap(test, **kwargs))
    _json(output / "summary.json", summary)
    return summary
