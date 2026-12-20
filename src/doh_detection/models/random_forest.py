"""Supervised Random Forest baseline for benign versus malicious DoH flows."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier


class RandomForestDetector:
    def __init__(
        self,
        *,
        n_estimators: int = 400,
        max_features: str | int | float | None = "sqrt",
        min_samples_leaf: int = 1,
        max_depth: int | None = None,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.estimator = RandomForestClassifier(
            n_estimators=n_estimators,
            max_features=max_features,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            class_weight=None,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(
        self, train_x: np.ndarray, train_y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "RandomForestDetector":
        """Fit observed rows; optional weights never create synthetic examples.

        Zero-weight rows are allowed, but both classes need positive finite
        total weight. Feature preprocessing remains the caller's responsibility.
        """
        train_x, train_y = np.asarray(train_x), np.asarray(train_y)
        if train_x.ndim != 2 or not len(train_x) or not train_x.shape[1]:
            raise ValueError("Random Forest needs a non-empty 2D training array")
        if train_y.ndim != 1 or len(train_y) != len(train_x):
            raise ValueError("Random Forest needs one aligned label per training row")
        if not np.isin(train_y, [0, 1]).all() or set(np.unique(train_y)) != {0, 1}:
            raise ValueError("Random Forest training data must contain both binary labels")
        weights = None
        if sample_weight is not None:
            weights = np.asarray(sample_weight, dtype=float)
            if weights.ndim != 1 or len(weights) != len(train_y):
                raise ValueError("sample_weight must have one value per training row")
            if not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("sample_weight must be finite and nonnegative")
            total = weights.sum(dtype=np.float64)
            if not np.isfinite(total) or total <= 0:
                raise ValueError("sample_weight must have a positive finite total")
            if any(weights[train_y == label].sum(dtype=np.float64) <= 0 for label in (0, 1)):
                raise ValueError("sample_weight must give both classes positive mass")
        self.estimator.fit(train_x, train_y, sample_weight=weights)
        return self

    def score_samples(self, values: np.ndarray) -> np.ndarray:
        """Return malicious-class probability."""
        malicious_index = int(np.flatnonzero(self.estimator.classes_ == 1)[0])
        return self.estimator.predict_proba(values)[:, malicious_index]
