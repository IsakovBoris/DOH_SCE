"""Fail-closed preparation of causal, non-overlapping temporal windows.

This module does not train/evaluate a multi-flow detector. Canonical flow tables
alone deliberately do not satisfy the capture and timing contract.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

MANIFEST_COLUMNS = [
    "capture_id", "client_id", "source_dataset", "provider", "family",
    "binary_label", "split", "independent_capture_id", "augmentation_origin_id",
    "augmentation_status", "comparison_group", "capture_path", "capture_sha256",
    "capture_start_utc", "capture_end_utc", "timestamp_precision",
    "timestamp_provenance", "timestamp_evidence", "client_evidence",
    "independence_evidence", "augmentation_evidence", "label_evidence",
    "traffic_regime", "regime_evidence", "review_status", "reviewed_by",
    "reviewed_at_utc",
]
RECORD_COLUMNS = [
    "flow_id", "capture_id", "client_id", "flow_start", "flow_end", "available_at",
    "out_bytes", "in_bytes", "profile_group", "origin_group", "split",
]
BEHAVIOR_FEATURES = [
    "record_count", "record_completion_rate", "out_bytes_sum", "in_bytes_sum",
    "total_bytes_sum", "out_in_ratio", "in_bytes_zero", "mean_flow_duration",
    "short_flow_fraction", "connection_count", "connection_completion_rate",
    "intercompletion_mean", "intercompletion_cv",
]
SCORE_FEATURES = ["score_max", "score_mean", "score_count", "alert_count", "alert_fraction"]
_ALLOWED_SPLITS = {"train", "validation", "test"}
_PLACEHOLDERS = {"", "unknown", "unverified", "todo", "tbd", "nan", "none", "template", "example"}
_TZ = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _times(values: pd.Series, field: str, errors: list[str]) -> pd.Series:
    # Naive timestamps must never be silently interpreted as UTC.
    text = values.astype("string")
    if not text.str.contains(_TZ, na=False).all():
        errors.append(f"{field}: every timestamp needs an explicit UTC offset or Z")
    parsed = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    if parsed.isna().any():
        errors.append(f"{field}: invalid timestamps")
    return parsed


def assess_temporal_readiness(
    manifest: pd.DataFrame | None,
    records: pd.DataFrame | None,
    *,
    project_root: Path | str,
    verify_capture_files: bool = True,
) -> dict[str, Any]:
    """Audit independent evidence and data; no caller-supplied ready flag exists.

    ``ready`` permits preparation only. It is not a scientific certification of
    the manual evidence or permission to run a final multi-flow experiment.
    Capture checksums verify identity, not the truth of recorded provenance.
    """
    errors: list[str] = []
    warnings: list[str] = []
    root = Path(project_root).resolve()
    def evidence_path(value):
        candidate = (root / str(value)).resolve()
        if not candidate.is_relative_to(root):
            errors.append(f"Evidence/capture path outside selected project: {value}")
            return None
        return candidate
    notes = [
        "Manual evidence must be reviewed against source material; machine checks cannot establish its truth.",
        "No model fitting or main multi-flow experiment is performed by this preparation module.",
        "Rates and intervals describe completed-record arrivals, not packet-level connection starts.",
    ]
    report: dict[str, Any] = {"ready": False, "scope": "window_preparation_only", "errors": errors, "warnings": warnings, "notes": notes}
    if manifest is None or manifest.empty:
        errors.append("A populated, reviewed capture/client manifest is required; the header-only template is not evidence")
        return report
    if records is None or records.empty:
        errors.append("Exact, independently extracted temporal records are required; canonical minute-resolution CSV is insufficient")
        return report
    missing_manifest = sorted(set(MANIFEST_COLUMNS) - set(manifest))
    missing_records = sorted(set(RECORD_COLUMNS) - set(records))
    if missing_manifest:
        errors.append(f"Manifest missing columns: {missing_manifest}")
    if missing_records:
        errors.append(f"Records missing columns: {missing_records}; no canonical-column inference is permitted")
    if errors:
        return report
    m = manifest.copy()
    m["capture_sha256"] = m["capture_sha256"].astype("string").str.strip().str.lower()
    r = records.copy()
    # New PCAP exporters can prove connection lineage separately from coarse
    # feature hashes. Equal measurements are not themselves replay evidence.
    lineage_semantics = "verified_connection_origin_v1"
    lineage_mode = False
    if "profile_group_semantics" in m:
        lineage_mode = m["profile_group_semantics"].eq(lineage_semantics).all()
        if not lineage_mode:
            errors.append("Manifest profile_group_semantics must uniformly equal verified_connection_origin_v1 when supplied")
    if lineage_mode:
        if "connection_id" not in r:
            errors.append("Verified connection-origin mode requires connection_id on every record")
        if "connection_origin_evidence" not in m:
            errors.append("Verified connection-origin mode requires connection_origin_evidence")
        else:
            for value in m["connection_origin_evidence"].unique():
                if pd.isna(value) or str(value).strip().lower() in _PLACEHOLDERS:
                    errors.append("connection_origin_evidence: missing or placeholder evidence")
                    continue
                candidate = evidence_path(value)
                if candidate is None or not candidate.is_file():
                    errors.append(f"Connection-origin evidence file missing: {value}")
        if r["origin_group"].duplicated().any():
            errors.append("Verified connection-origin mode forbids repeated origin_group: each original connection may appear once")
        for name in ("connection_id", "origin_group"):
            if name in r and (r[name].isna() | r[name].astype(str).str.strip().str.lower().isin(_PLACEHOLDERS)).any():
                errors.append(f"Verified connection-origin mode requires non-placeholder {name}")
    for name in MANIFEST_COLUMNS:
        bad = m[name].isna() | m[name].astype(str).str.strip().str.lower().isin(_PLACEHOLDERS)
        if bad.any():
            errors.append(f"Manifest {name}: missing or placeholder values")
    for name in ("flow_id", "capture_id", "client_id", "profile_group", "origin_group", "split"):
        if r[name].isna().any() or r[name].astype(str).str.strip().eq("").any():
            errors.append(f"Records {name}: missing identifiers")
    if m.duplicated(["capture_id", "client_id"]).any():
        errors.append("Manifest capture_id/client_id rows must be unique")
    if r["flow_id"].duplicated().any():
        errors.append("Duplicate flow_id: record identity must be globally unique")
    # One physical capture may contain several clients, but must not be aliased
    # as several captures and thereby multiply monitored exposure.
    if m.groupby("capture_sha256", dropna=False)["capture_id"].nunique().gt(1).any():
        errors.append("One capture_sha256 is aliased to different capture_id values")
    if m.groupby("capture_id", dropna=False)["capture_sha256"].nunique().gt(1).any():
        errors.append("One capture_id refers to different capture_sha256 values")
    for flag in ("is_censored", "is_midstream", "censored", "started_midstream"):
        if flag in r:
            normalized = r[flag].astype("string").str.strip().str.lower()
            if not normalized.isin(["false", "0"]).all():
                errors.append(f"Records {flag}: censored, midstream, missing or invalid flags cannot enter completed-flow windows")
    if "export_eligible" in r:
        eligible = r["export_eligible"].astype("string").str.strip().str.lower()
        if not eligible.isin(["true", "1"]).all():
            errors.append("Records export_eligible must be true for every completed-flow observation")
    if "closure_reason" in r:
        closure = r["closure_reason"].astype("string").str.strip().str.lower()
        censored_reasons = {"eof", "capture_end", "midstream", "single_fin", "active_timeout", "active_safety_cap", "active_limit", "syn_reuse"}
        if closure.isna().any() or closure.isin(censored_reasons | _PLACEHOLDERS).any():
            errors.append("Censored EOF/midstream/incomplete closure_reason cannot enter completed-flow windows")
    if not set(m["split"]).issubset(_ALLOWED_SPLITS) or not set(r["split"]).issubset(_ALLOWED_SPLITS):
        errors.append("Splits must be assigned before windows and be train, validation, or test")
    if not set(m["binary_label"]).issubset({0, 1, "0", "1"}):
        errors.append("Manifest binary_label must be 0 or 1")
    if not m["review_status"].eq("verified").all():
        errors.append("Every manifest row requires review_status=verified and reviewer/evidence fields")
    if not m["augmentation_status"].eq("original_only").all():
        errors.append("Only verified original_only capture sequences may be prepared; augmented/unknown rows are blocked")
    if not m["timestamp_precision"].isin(["second", "subsecond"]).all():
        errors.append("Minute/unknown timestamp precision is insufficient")
    if not m["timestamp_provenance"].isin(["pcap_packet", "flow_export_exact"]).all():
        errors.append("Timestamp provenance must be pcap_packet or flow_export_exact")
    regimes = {"benign", "tunnel", "dga_multiple_connections", "other_confirmed"}
    if not m["traffic_regime"].isin(regimes).all():
        errors.append("Traffic regime must be confirmed; DGA family names alone do not establish Multiple Connections")
    if ((m["binary_label"].astype(str).eq("0")) != m["traffic_regime"].eq("benign")).any():
        errors.append("Benign label and traffic_regime disagree")
    # Captures, repeated originals, and exported profiles are atomic units.
    for frame, columns, kind in [
        (m, ["capture_id", "independent_capture_id", "augmentation_origin_id", "capture_sha256"], "manifest"),
        (r, ["capture_id", "origin_group"] + ([] if lineage_mode else ["profile_group"]), "records"),
    ]:
        for key in columns:
            if frame.groupby(key, dropna=False)["split"].nunique().gt(1).any():
                errors.append(f"{kind}: {key} crosses splits")
    starts = _times(m["capture_start_utc"], "capture_start_utc", errors)
    ends = _times(m["capture_end_utc"], "capture_end_utc", errors)
    _times(m["reviewed_at_utc"], "reviewed_at_utc", errors)
    if (ends <= starts).any():
        errors.append("Capture monitoring interval must have positive duration")
    for name in ("flow_start", "flow_end", "available_at"):
        r[name] = _times(r[name], name, errors)
    if (r["flow_end"] < r["flow_start"]).any():
        errors.append("flow_end precedes flow_start")
    if (r["available_at"] < r["flow_end"]).any():
        errors.append("Future-information leak: available_at precedes completion flow_end")
    for name in ("out_bytes", "in_bytes"):
        values = pd.to_numeric(r[name], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float, na_value=np.nan)).all() or values.lt(0).any():
            errors.append(f"{name}: finite nonnegative observed bytes required")
    duplicates = ["capture_id", "client_id", "flow_start", "flow_end", "out_bytes", "in_bytes"]
    if r.duplicated(duplicates).any():
        if lineage_mode:
            warnings.append("Equal temporal byte profiles retained as distinct verified connection origins")
        else:
            errors.append("Duplicate temporal byte profiles found; resolve/reconstruct originals before windowing")
    for (capture_id, client_id), group in r.groupby(["capture_id", "client_id"], dropna=False):
        ts = group["flow_start"]
        if len(ts) >= 2 and (ts.dt.second.eq(0) & ts.dt.microsecond.eq(0) & ts.dt.nanosecond.eq(0)).all():
            meta = m.loc[m["capture_id"].eq(capture_id) & m["client_id"].eq(client_id)]
            tick_evidence_ok = lineage_mode and len(meta) == 1 and "timestamp_packet_tick_evidence" in meta
            if tick_evidence_ok:
                value = meta.iloc[0]["timestamp_packet_tick_evidence"]
                tick_evidence_ok = not pd.isna(value) and str(value).strip().lower() not in _PLACEHOLDERS
                candidate = evidence_path(value) if tick_evidence_ok else None
                tick_evidence_ok = candidate is not None and candidate.is_file() and meta.iloc[0]["timestamp_provenance"] == "pcap_packet"
            if tick_evidence_ok:
                warnings.append(f"Minute-aligned starts retained with reviewed packet-tick evidence: {capture_id}/{client_id}")
            else:
                errors.append("All starts in a capture/client align to minutes: unresolved rounding/provenance")
    if "connection_id" in r:
        if r["connection_id"].isna().any() or r["connection_id"].astype(str).str.strip().eq("").any():
            errors.append("Optional connection_id must be complete; ports or row counts cannot substitute")
        if r.duplicated(["capture_id", "client_id", "connection_id"]).any():
            errors.append("Multiple records per connection_id require verified reassembly before connection-level features")
    if "anomaly_score" in r:
        score_values = pd.to_numeric(r["anomaly_score"], errors="coerce")
        if score_values.isna().any() or not np.isfinite(score_values.to_numpy(dtype=float, na_value=np.nan)).all():
            errors.append("anomaly_score must be finite")
    if "anomaly_score" in r or "is_alert" in r:
        if "prediction_evidence" not in m or m["prediction_evidence"].isna().any():
            errors.append("Scored records require manifest prediction_evidence for train-only fitting and validation-only thresholds")
        else:
            for value in m["prediction_evidence"]:
                if (evidence_path(value) is None or not evidence_path(value).is_file()):
                    errors.append(f"Prediction evidence file missing: {value}")
    if "is_alert" in r and not set(r["is_alert"]).issubset({0, 1, False, True}):
        errors.append("is_alert must contain binary predictions from a frozen validation-calibrated threshold")
    # Evidence must resolve to actual files; prose in a CSV is not independent evidence.
    for name in ("timestamp_evidence", "client_evidence", "independence_evidence", "augmentation_evidence", "label_evidence", "regime_evidence"):
        for value in m[name].unique():
            if (evidence_path(value) is None or not evidence_path(value).is_file()):
                errors.append(f"Evidence file missing for {name}: {value}")
    if not verify_capture_files:
        errors.append("Capture identity verification disabled; inspection can never mark preparation ready")
    else:
        verified: dict[str, str] = {}
        for row in m.itertuples(index=False):
            path = evidence_path(row.capture_path)
            if path is None:
                continue
            expected = str(row.capture_sha256).lower()
            if not re.fullmatch(r"[a-f0-9]{64}", expected):
                errors.append(f"Invalid capture_sha256 for {row.capture_id}")
                continue
            if not path.is_file():
                errors.append(f"Capture/export missing: {row.capture_path}")
                continue
            try:
                digest = verified.setdefault(str(path), _sha256(path)) if str(path) not in verified else verified[str(path)]
                if digest != expected:
                    errors.append(f"Capture checksum mismatch: {row.capture_id}")
            except OSError as exc:
                errors.append(f"Cannot verify capture {row.capture_id}: {exc}")
    # Joining only after duplicate manifest rejection avoids a many-to-many join.
    if not m.duplicated(["capture_id", "client_id"]).any():
        refs = m[["capture_id", "client_id", "split", "capture_start_utc", "capture_end_utc", "binary_label", "family"]].copy()
        refs["capture_start_utc"] = starts
        refs["capture_end_utc"] = ends
        merged = r.merge(refs, on=["capture_id", "client_id"], how="left", suffixes=("", "_manifest"), validate="many_to_one")
        if merged["split_manifest"].isna().any():
            errors.append("Records include capture/client absent from manifest")
        if merged["split"].ne(merged["split_manifest"]).any():
            errors.append("Record split disagrees with preassigned manifest split")
        # The current contract has one label/family per capture/client. Mixed
        # temporal episodes need their own interval contract, not majority labels.
        for label_field in ("binary_label", "family"):
            if label_field in r:
                if label_field == "binary_label":
                    actual = pd.to_numeric(merged[label_field], errors="coerce")
                    expected = pd.to_numeric(merged[label_field + "_manifest"], errors="coerce")
                else:
                    actual = merged[label_field].astype("string")
                    expected = merged[label_field + "_manifest"].astype("string")
                if actual.isna().any() or actual.ne(expected).fillna(True).any():
                    errors.append(f"Mixed or inconsistent record {label_field}: must match homogeneous capture/client manifest")
        if ((merged["flow_start"] < merged["capture_start_utc"]) | (merged["available_at"] > merged["capture_end_utc"])).any():
            errors.append("Flow observations fall outside verified client monitoring interval")
        present = set(zip(r["capture_id"], r["client_id"]))
        if set(zip(m["capture_id"], m["client_id"])) - present:
            errors.append("Manifest includes capture/client with no temporal records")
    for group, subset in m.groupby("comparison_group", dropna=False):
        if set(subset["binary_label"].astype(str)) != {"0", "1"}:
            errors.append(f"comparison_group {group}: comparable benign and malicious recordings are required")
        if subset["source_dataset"].nunique() != 1 or subset["provider"].nunique() != 1:
            errors.append(f"comparison_group {group}: dataset and provider must match (avoid environment confounding)")
    report.update(
        ready=not errors,
        manifest_rows=int(len(m)), record_rows=int(len(r)),
        captures=int(m["capture_id"].nunique()),
        rows_by_split={str(k): int(v) for k, v in r["split"].value_counts().items()},
        confirmed_regimes=sorted(m["traffic_regime"].astype(str).unique()),
        connection_ids_available="connection_id" in r,
        profile_group_semantics=lineage_semantics if lineage_mode else "legacy_strict_profile",
    )
    return report


def prepare_temporal_windows(
    records: pd.DataFrame,
    manifest: pd.DataFrame,
    *,
    project_root: Path | str,
    window_seconds: float = 30.0,
    short_flow_seconds: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prepare only complete tumbling windows after rerunning the full gate.

    Membership is [window_start, decision_time) using available_at, which must
    be >= flow_end. No byte totals from unfinished flows enter a decision.
    No source row enters two windows. Incomplete trailing windows are omitted.
    """
    if not np.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be positive and finite")
    if not np.isfinite(short_flow_seconds) or short_flow_seconds < 0:
        raise ValueError("short_flow_seconds must be nonnegative and finite")
    audit = assess_temporal_readiness(manifest, records, project_root=project_root)
    if not audit["ready"]:
        raise ValueError("Temporal preparation blocked: " + "; ".join(audit["errors"]))
    r = records.copy()
    for name in ("flow_start", "flow_end", "available_at"):
        r[name] = pd.to_datetime(r[name], format="mixed", utc=True)
    r["out_bytes"] = pd.to_numeric(r["out_bytes"])
    r["in_bytes"] = pd.to_numeric(r["in_bytes"])
    if "anomaly_score" in r:
        r["anomaly_score"] = pd.to_numeric(r["anomaly_score"])
    rows: list[dict[str, Any]] = []
    used_flow_ids: set[str] = set()
    step = pd.Timedelta(seconds=window_seconds)
    for meta in manifest.to_dict("records"):
        start = pd.Timestamp(meta["capture_start_utc"])
        finish = pd.Timestamp(meta["capture_end_utc"])
        client = r.loc[r["capture_id"].eq(meta["capture_id"]) & r["client_id"].eq(meta["client_id"])].sort_values("available_at", kind="stable")
        window_start = start
        while window_start + step <= finish:
            decision = window_start + step
            part = client.loc[client["available_at"].ge(window_start) & client["available_at"].lt(decision)]
            ids = set(part["flow_id"].astype(str))
            if ids & used_flow_ids:
                raise AssertionError("Overlapping source records across windows")
            used_flow_ids.update(ids)
            n = len(part)
            out_sum, in_sum = float(part["out_bytes"].sum()), float(part["in_bytes"].sum())
            duration = (part["flow_end"] - part["flow_start"]).dt.total_seconds()
            row = {key: meta[key] for key in ("capture_id", "client_id", "source_dataset", "provider", "family", "binary_label", "split", "independent_capture_id", "comparison_group")}
            row.update(
                window_start=window_start, decision_time=decision, observed_seconds=window_seconds,
                record_count=n, record_completion_rate=n / window_seconds,
                out_bytes_sum=out_sum, in_bytes_sum=in_sum, total_bytes_sum=out_sum + in_sum,
                out_in_ratio=out_sum / in_sum if in_sum else np.nan,
                in_bytes_zero=int(in_sum == 0),
                mean_flow_duration=float(duration.mean()) if n else 0.0,
                short_flow_fraction=float(duration.le(short_flow_seconds).mean()) if n else 0.0,
                connection_count=np.nan, connection_completion_rate=np.nan,
                intercompletion_mean=np.nan, intercompletion_cv=np.nan,
            )
            if "connection_id" in r:
                # Distinct connection IDs, using first completion arrival in this window.
                arrivals = part.drop_duplicates("connection_id")["available_at"]
                gaps = arrivals.diff().dt.total_seconds().dropna()
                row["connection_count"] = int(part["connection_id"].nunique())
                row["connection_completion_rate"] = row["connection_count"] / window_seconds
                if len(gaps):
                    row["intercompletion_mean"] = float(gaps.mean())
                    row["intercompletion_cv"] = float(gaps.std(ddof=0) / gaps.mean()) if gaps.mean() > 0 else np.nan
            if "anomaly_score" in part:
                row.update(score_max=float(part["anomaly_score"].max()) if n else np.nan,
                           score_mean=float(part["anomaly_score"].mean()) if n else np.nan,
                           score_count=int(n))
            if "is_alert" in part:
                row.update(alert_count=int(part["is_alert"].sum()), alert_fraction=float(part["is_alert"].mean()) if n else 0.0)
            rows.append(row)
            window_start = decision
    windows = pd.DataFrame(rows)
    if windows.empty:
        raise ValueError("No complete windows; monitoring spans are shorter than window_seconds")
    audit.update(window_seconds=float(window_seconds), short_flow_seconds=float(short_flow_seconds),
                 window_rows=int(len(windows)), source_records_used=len(used_flow_ids),
                 records_excluded_at_or_after_final_complete_boundary=int(len(r) - len(used_flow_ids)),
                 window_convention="[start, decision_time); completed-record available_at; tumbling only")
    return windows, audit


def select_window_model_inputs(windows: pd.DataFrame, *, kind: str = "behavior") -> pd.DataFrame:
    """Allowlist features; never includes labels, hosts, capture IDs or sources.

    Future estimators must fit imputation/scaling on TRAIN only. Constant/all-NA
    optional columns must likewise be chosen using train only, then frozen.
    """
    if kind not in {"behavior", "scores"}:
        raise ValueError("kind must be behavior or scores")
    features = BEHAVIOR_FEATURES if kind == "behavior" else SCORE_FEATURES
    selected = [name for name in features if name in windows]
    if not selected:
        raise ValueError(f"No {kind} feature columns are available")
    return windows[selected].copy()


def fit_window_preprocessor(
    train_windows: pd.DataFrame, *, manifest: pd.DataFrame, records: pd.DataFrame,
    project_root: Path | str, kind: str = "behavior",
):
    """Future-model adapter: gated TRAIN-only imputation and scaling, no model.

    Returns (fitted_pipeline, frozen_feature_names). Validation/test data never
    influence medians, scales or selection of usable optional features.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    audit = assess_temporal_readiness(manifest, records, project_root=project_root)
    if not audit["ready"]:
        raise ValueError("Training preparation blocked: " + "; ".join(audit["errors"]))
    if train_windows.empty or "split" not in train_windows or not train_windows["split"].eq("train").all():
        raise ValueError("Preprocessing fit requires nonempty TRAIN windows exclusively")
    allowed = set(zip(manifest.loc[manifest["split"].eq("train"), "capture_id"],
                      manifest.loc[manifest["split"].eq("train"), "client_id"]))
    if not {"capture_id", "client_id"}.issubset(train_windows) or not set(zip(train_windows["capture_id"], train_windows["client_id"])).issubset(allowed):
        raise ValueError("Training windows contain capture/client outside verified training manifest")
    values = select_window_model_inputs(train_windows, kind=kind)
    features = [name for name in values if values[name].notna().any()]
    if not features:
        raise ValueError("No usable training features")
    pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    pipeline.fit(values[features])
    return pipeline, features
