"""Train-only preprocessing; legacy functions and explicit research variants."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .schema import FEATURE_COLUMNS

RATE_COLUMNS = ["FlowSentRate", "FlowReceivedRate"]
RELATIVE_COLUMNS = ["sent_byte_fraction", "out_in_byte_ratio", "received_zero", "duration_zero"]

class FlowPreprocessor:
    """Serializable representation without modifying the canonical table.

    baseline: original 29 values, including -1 sentinels.
    log_rates: nonnegative rates -> log1p; -1 -> missing + two indicators.
    drop_rates: 27 original columns, excluding only the two derived rates.
    relative: retain all 29 values and append four byte/duration features. Bytes
      must be finite and nonnegative. Both-zero byte fraction is zero; a ratio
      with zero received bytes is missing and uses the TRAIN-fitted median.
      No request count or temporal sequence is inferred.
    """
    def __init__(self, variant="baseline", *, scale=False):
        if variant not in {"baseline", "log_rates", "drop_rates", "relative"}:
            raise ValueError(f"Unsupported preprocessing variant: {variant}")
        self.variant = variant
        self.scale = scale

    def _represent(self, frame):
        data = frame[FEATURE_COLUMNS].astype(float).copy()
        if np.isinf(data.to_numpy()).any():
            raise ValueError("Infinite feature value")
        if self.variant == "relative":
            byte_values = data[["FlowBytesSent", "FlowBytesReceived"]].to_numpy(dtype=float)
            if not np.isfinite(byte_values).all() or (byte_values < 0).any():
                raise ValueError("Relative features require finite nonnegative observed byte counts")
            sent, received = byte_values[:, 0], byte_values[:, 1]
            # Scaling both nonnegative counts prevents overflow in sent+received.
            magnitude = np.maximum(sent, received)
            sent_scaled = np.divide(sent, magnitude, out=np.zeros_like(sent), where=magnitude > 0)
            received_scaled = np.divide(received, magnitude, out=np.zeros_like(received), where=magnitude > 0)
            fraction = np.divide(sent_scaled, sent_scaled + received_scaled,
                                 out=np.zeros_like(sent), where=magnitude > 0)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                ratio = np.divide(sent, received, out=np.full_like(sent, np.nan), where=received > 0)
            if np.isinf(ratio).any():
                raise ValueError("Observed byte ratio exceeds finite floating-point range")
            data["sent_byte_fraction"] = fraction
            data["out_in_byte_ratio"] = ratio
            data["received_zero"] = (received == 0).astype(float)
            data["duration_zero"] = data["Duration"].eq(0).astype(float).where(data["Duration"].notna())
            return data
        if self.variant == "drop_rates":
            return data.drop(columns=RATE_COLUMNS)
        if self.variant == "log_rates":
            for column in RATE_COLUMNS:
                undefined = data[column].eq(-1)
                if (data[column].lt(0) & ~undefined).any():
                    raise ValueError("Unexpected negative rate; only -1 sentinel is supported")
                if (undefined & frame["Duration"].ne(0)).any():
                    raise ValueError("Undefined-rate sentinel requires zero Duration")
                data[column + "_undefined"] = undefined.astype(float)
                data[column] = np.log1p(data[column].mask(undefined))
        return data

    def fit(self, frame):
        data = self._represent(frame)
        if data.empty or data.isna().all().any():
            raise ValueError("Training data is empty or contains an entirely missing feature")
        self.feature_columns_ = list(data)
        self.imputer_ = SimpleImputer(strategy="median")
        values = self.imputer_.fit_transform(data)
        self.scaler_ = StandardScaler().fit(values) if self.scale else None
        return self

    def transform(self, frame):
        data = self._represent(frame)
        if list(data) != self.feature_columns_:
            raise ValueError("Preprocessing schema mismatch")
        values = self.imputer_.transform(data)
        if self.scaler_ is not None:
            values = self.scaler_.transform(values)
        if not np.isfinite(values).all():
            raise ValueError("Preprocessing produced nonfinite values")
        return pd.DataFrame(values, columns=self.feature_columns_, index=frame.index)


def fit_preprocessor(training_frame, *, scale):
    """Legacy format-1 API: median imputation, optional train-only scaling."""
    imputer = SimpleImputer(strategy="median")
    values = imputer.fit_transform(training_frame[FEATURE_COLUMNS])
    scaler = StandardScaler().fit(values) if scale else None
    return imputer, scaler


def transform_features(frame, imputer, scaler):
    values = imputer.transform(frame[FEATURE_COLUMNS])
    if scaler is not None:
        values = scaler.transform(values)
    return pd.DataFrame(values, columns=FEATURE_COLUMNS, index=frame.index)


def transform_bundle(frame, bundle):
    if bundle.get("format_version") == 2:
        return bundle["preprocessor"].transform(frame)
    if bundle.get("format_version") == 1:
        return transform_features(frame, bundle["imputer"], bundle["scaler"])
    raise ValueError("Unsupported artifact format")
