"""Validation helpers; cleaning and imputation are kept out of raw splits."""

import numpy as np
import pandas as pd

from .schema import (
    ANNOTATION_COLUMNS,
    EXPECTED_FAMILY_COUNTS,
    FEATURE_COLUMNS,
    FAMILY_COLUMN,
    LABEL_COLUMN,
    METADATA_COLUMNS,
    STATUS_COLUMN,
    validate_columns,
)


def flow_rate_diagnostics(
    frame: pd.DataFrame,
    *,
    high_rate_threshold: float = 1_000_000.0,
    relative_tolerance: float = 1e-3,
    absolute_tolerance: float = 1e-6,
) -> dict:
    """Check rate arithmetic and summarize unusually large rates.

    Rates are expected to be bytes divided by Duration when Duration > 0.
    A zero duration uses the observed source sentinel (-1) for both rates.
    Large rates are diagnostic only: short flows can legitimately produce them.
    """
    duration = pd.to_numeric(frame["Duration"], errors="raise").to_numpy(dtype=np.float64)
    sent_bytes = pd.to_numeric(frame["FlowBytesSent"], errors="raise").to_numpy(dtype=np.float64)
    sent_rate = pd.to_numeric(frame["FlowSentRate"], errors="raise").to_numpy(dtype=np.float64)
    received_bytes = pd.to_numeric(frame["FlowBytesReceived"], errors="raise").to_numpy(dtype=np.float64)
    received_rate = pd.to_numeric(frame["FlowReceivedRate"], errors="raise").to_numpy(dtype=np.float64)

    values = np.column_stack((duration, sent_bytes, sent_rate, received_bytes, received_rate))
    if not np.isfinite(values).all():
        raise ValueError("Duration, byte counts, and flow rates must be finite")
    if (duration < 0).any() or (sent_bytes < 0).any() or (received_bytes < 0).any():
        raise ValueError("Duration and byte counts must be non-negative")

    zero_duration = duration == 0
    if not ((sent_rate[zero_duration] == -1) & (received_rate[zero_duration] == -1)).all():
        raise ValueError("Zero-duration flows must use -1 for both flow rates")
    positive_duration = duration > 0
    if (sent_rate[positive_duration] < 0).any() or (received_rate[positive_duration] < 0).any():
        raise ValueError("Positive-duration flows must have non-negative flow rates")

    result = {
        "formula": "rate = bytes / Duration for Duration > 0",
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
        "high_rate_threshold": high_rate_threshold,
        "zero_duration_sentinel_rows": int(zero_duration.sum()),
        "directions": {},
    }
    for name, byte_counts, rates in (
        ("sent", sent_bytes, sent_rate),
        ("received", received_bytes, received_rate),
    ):
        expected = byte_counts[positive_duration] / duration[positive_duration]
        actual = rates[positive_duration]
        matches = np.isclose(
            actual,
            expected,
            rtol=relative_tolerance,
            atol=absolute_tolerance,
        )
        relative_error = np.abs(actual - expected) / np.maximum(np.abs(expected), absolute_tolerance)
        direction_result = {
            "checked_positive_duration_rows": int(positive_duration.sum()),
            "formula_mismatches": int((~matches).sum()),
            "max_relative_error": float(relative_error.max(initial=0.0)),
            "above_high_rate_threshold": int((rates > high_rate_threshold).sum()),
            "above_threshold_and_duration_below_1ms": int(
                ((actual > high_rate_threshold) & (duration[positive_duration] < 0.001)).sum()
            ),
            "max_rate": float(rates.max(initial=0.0)),
        }
        if not matches.all():
            raise ValueError(
                f"{name} flow rates disagree with bytes / Duration for "
                f"{direction_result['formula_mismatches']} rows"
            )
        result["directions"][name] = direction_result
    return result


def validate_canonical(frame: pd.DataFrame, *, check_counts: bool = True) -> None:
    validate_columns(list(frame.columns))
    if frame[METADATA_COLUMNS + ANNOTATION_COLUMNS].isna().any().any():
        raise ValueError("Canonical metadata and annotation columns must not contain NaN")
    values = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError("Canonical features contain Inf")
    flow_rate_diagnostics(frame)
    if not frame[LABEL_COLUMN].isin([0, 1]).all():
        raise ValueError("binary_label must contain only 0 and 1")
    if not frame.loc[frame[FAMILY_COLUMN].eq("normal"), LABEL_COLUMN].eq(0).all():
        raise ValueError("normal family must have binary_label=0")
    if not frame.loc[frame[FAMILY_COLUMN].ne("normal"), LABEL_COLUMN].eq(1).all():
        raise ValueError("malicious families must have binary_label=1")
    if set(frame[STATUS_COLUMN].unique()) != {"benign", "known", "unseen"}:
        raise ValueError("Unexpected attack_status values")
    if check_counts:
        actual = frame["family"].value_counts().to_dict()
        if actual != EXPECTED_FAMILY_COUNTS:
            raise ValueError(f"Unexpected family counts: {actual}")
