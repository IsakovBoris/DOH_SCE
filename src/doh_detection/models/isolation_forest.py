"""Isolation Forest anomaly detector for benign-only training."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    def __init__(
        self,
        *,
        n_estimators: int = 300,
        max_samples: str | int | float = "auto",
        max_features: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.estimator = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            max_features=max_features,
            contamination="auto",
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, train_x: np.ndarray) -> "IsolationForestDetector":
        if train_x.ndim != 2 or not len(train_x):
            raise ValueError("Isolation Forest needs a non-empty 2D training array")
        self.estimator.fit(train_x)
        return self

    def score_samples(self, values: np.ndarray) -> np.ndarray:
        """Return negated inlier score; larger means more anomalous."""
        return -self.estimator.score_samples(values)
